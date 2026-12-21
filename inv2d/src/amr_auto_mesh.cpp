// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Physics-driven automatic L0 coarse triangulation generator for AMR-MG/Opt (v4):
//   - Derives lateral/depth padding (>= 5 * delta_max), air-layer height (>= 3 * delta_max),
//     and graded local sizing directly from survey stations, frequency band, and rho_init.
//   - Preserves exact station vertices and optional conformal surface topography.
//   - Constructs a strictly conforming 2D Delaunay triangulation in [-1, 1]-normalized
//     coordinates with incremental adjacency jump-and-walk Bowyer-Watson, O(log N) quadtree
//     spacing queries, verified Sloan constrained edge recovery, topological air/earth
//     flood-fill classification, Ruppert quality refinement, and constrained smoothing.

#include "inv2d/amr_refine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace inv2d {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct Pt {
  double y = 0.0;
  double z = 0.0;
  bool locked = false;  // boundary or surface vertex (cannot move during smoothing)
};

struct Tri {
  int v[3] = {0, 0, 0};
  bool alive = true;
};

uint64_t edge_key(int u, int v) {
  const uint32_t a = static_cast<uint32_t>(std::min(u, v));
  const uint32_t b = static_cast<uint32_t>(std::max(u, v));
  return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

double orient2d(const Pt& a, const Pt& b, const Pt& c) {
  return (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y);
}

// Returns > 0 if d is strictly inside the circumcircle of CCW triangle (a, b, c).
double incircle_ccw(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {
  const double ady = a.y - d.y;
  const double adz = a.z - d.z;
  const double bdy = b.y - d.y;
  const double bdz = b.z - d.z;
  const double cdy = c.y - d.y;
  const double cdz = c.z - d.z;

  const double abdet = ady * bdz - bdy * adz;
  const double bcdet = bdy * cdz - cdy * bdz;
  const double cadet = cdy * adz - ady * cdz;
  const double alift = ady * ady + adz * adz;
  const double blift = bdy * bdy + bdz * bdz;
  const double clift = cdy * cdy + cdz * cdz;
  return alift * bcdet + blift * cadet + clift * abdet;
}

bool circumcenter(const Pt& a, const Pt& b, const Pt& c, double& cy, double& cz) {
  const double by = b.y - a.y;
  const double bz = b.z - a.z;
  const double cy0 = c.y - a.y;
  const double cz0 = c.z - a.z;
  const double d = 2.0 * (by * cz0 - bz * cy0);
  if (std::abs(d) < 1e-18) return false;
  const double b2 = by * by + bz * bz;
  const double c2 = cy0 * cy0 + cz0 * cz0;
  cy = a.y + (cz0 * b2 - bz * c2) / d;
  cz = a.z + (by * c2 - cy0 * b2) / d;
  return std::isfinite(cy) && std::isfinite(cz);
}

double tri_min_angle_deg(const Pt& a, const Pt& b, const Pt& c) {
  const double l0 = std::hypot(b.y - c.y, b.z - c.z);
  const double l1 = std::hypot(c.y - a.y, c.z - a.z);
  const double l2 = std::hypot(a.y - b.y, a.z - b.z);
  if (l0 <= 1e-15 || l1 <= 1e-15 || l2 <= 1e-15) return 0.0;
  auto ang = [](double x, double y, double z) {
    const double cs = std::max(-1.0, std::min(1.0, (x * x + y * y - z * z) / (2.0 * x * y)));
    return std::acos(cs) * (180.0 / kPi);
  };
  return std::min(ang(l1, l2, l0), std::min(ang(l2, l0, l1), ang(l0, l1, l2)));
}

// Lightweight 2D quadtree for O(log N) multi-scale point-clearance queries.
class PointQuadtree {
 public:
  PointQuadtree(double y0, double y1, double z0, double z1) {
    nodes_.push_back(Node{y0, y1, z0, z1, {-1, -1, -1, -1}, {}});
  }

  void insert(int idx, const std::vector<Pt>& pts) {
    insert_rec(0, idx, pts[static_cast<size_t>(idx)].y, pts[static_cast<size_t>(idx)].z, 0, pts);
  }

  bool has_point_within(double y, double z, double r, const std::vector<Pt>& pts) const {
    return query_rec(0, y, z, r * r, pts);
  }

 private:
  static constexpr size_t kLeafCap = 16;
  static constexpr int kMaxDepth = 12;

  struct Node {
    double y0 = 0.0, y1 = 0.0, z0 = 0.0, z1 = 0.0;
    int child[4] = {-1, -1, -1, -1};
    std::vector<int> ids;
  };
  std::vector<Node> nodes_;

  int quadrant(const Node& nd, double y, double z) const {
    const double ym = 0.5 * (nd.y0 + nd.y1);
    const double zm = 0.5 * (nd.z0 + nd.z1);
    return (y >= ym ? 1 : 0) | (z >= zm ? 2 : 0);
  }

  void subdivide(int nid, const std::vector<Pt>& pts) {
    const double y0 = nodes_[static_cast<size_t>(nid)].y0;
    const double y1 = nodes_[static_cast<size_t>(nid)].y1;
    const double z0 = nodes_[static_cast<size_t>(nid)].z0;
    const double z1 = nodes_[static_cast<size_t>(nid)].z1;
    const double ym = 0.5 * (y0 + y1);
    const double zm = 0.5 * (z0 + z1);
    const int base = static_cast<int>(nodes_.size());
    nodes_.push_back(Node{y0, ym, z0, zm, {-1, -1, -1, -1}, {}});
    nodes_.push_back(Node{ym, y1, z0, zm, {-1, -1, -1, -1}, {}});
    nodes_.push_back(Node{y0, ym, zm, z1, {-1, -1, -1, -1}, {}});
    nodes_.push_back(Node{ym, y1, zm, z1, {-1, -1, -1, -1}, {}});
    for (int q = 0; q < 4; ++q) nodes_[static_cast<size_t>(nid)].child[q] = base + q;
    std::vector<int> old_ids;
    old_ids.swap(nodes_[static_cast<size_t>(nid)].ids);
    for (int id : old_ids) {
      const Pt& pt = pts[static_cast<size_t>(id)];
      const int q = quadrant(nodes_[static_cast<size_t>(nid)], pt.y, pt.z);
      nodes_[static_cast<size_t>(base + q)].ids.push_back(id);
    }
  }

  void insert_rec(int nid, int idx, double y, double z, int depth, const std::vector<Pt>& pts) {
    if (nodes_[static_cast<size_t>(nid)].child[0] >= 0) {
      const int q = quadrant(nodes_[static_cast<size_t>(nid)], y, z);
      insert_rec(nodes_[static_cast<size_t>(nid)].child[q], idx, y, z, depth + 1, pts);
      return;
    }
    nodes_[static_cast<size_t>(nid)].ids.push_back(idx);
    if (nodes_[static_cast<size_t>(nid)].ids.size() > kLeafCap && depth < kMaxDepth) {
      subdivide(nid, pts);
    }
  }

  bool query_rec(int nid, double y, double z, double r2, const std::vector<Pt>& pts) const {
    const Node& nd = nodes_[static_cast<size_t>(nid)];
    const double dy = (y < nd.y0) ? (nd.y0 - y) : ((y > nd.y1) ? (y - nd.y1) : 0.0);
    const double dz = (z < nd.z0) ? (nd.z0 - z) : ((z > nd.z1) ? (z - nd.z1) : 0.0);
    if (dy * dy + dz * dz >= r2) return false;
    if (nd.child[0] >= 0) {
      for (int q = 0; q < 4; ++q) {
        if (query_rec(nd.child[q], y, z, r2, pts)) return true;
      }
      return false;
    }
    for (int id : nd.ids) {
      const double ddy = y - pts[static_cast<size_t>(id)].y;
      const double ddz = z - pts[static_cast<size_t>(id)].z;
      if (ddy * ddy + ddz * ddz < r2) return true;
    }
    return false;
  }
};

// Incremental O(1) edge-to-triangle adjacency map for fast cavity BFS and local edge flips.
class TriAdjacency {
 public:
  void reserve(size_t n_edges) { adj_.reserve(n_edges); }
  void clear() {
    adj_.clear();
    non_manifold_drops_ = 0;
  }
  size_t non_manifold_drops() const { return non_manifold_drops_; }

  void add_tri(int tid, const Tri& tr) {
    for (int k = 0; k < 3; ++k) {
      const uint64_t ek = edge_key(tr.v[k], tr.v[(k + 1) % 3]);
      auto it = adj_.find(ek);
      if (it == adj_.end()) {
        adj_.emplace(ek, std::array<int, 2>{tid, -1});
      } else if (it->second[0] < 0) {
        it->second[0] = tid;
      } else if (it->second[1] < 0) {
        it->second[1] = tid;
      } else {
        ++non_manifold_drops_;
      }
    }
  }

  void remove_tri(int tid, const Tri& tr) {
    for (int k = 0; k < 3; ++k) {
      const uint64_t ek = edge_key(tr.v[k], tr.v[(k + 1) % 3]);
      auto it = adj_.find(ek);
      if (it == adj_.end()) continue;
      if (it->second[0] == tid) it->second[0] = it->second[1], it->second[1] = -1;
      else if (it->second[1] == tid) it->second[1] = -1;
      if (it->second[0] < 0 && it->second[1] < 0) adj_.erase(it);
    }
  }

  int other_tri(uint64_t ek, int tid) const {
    auto it = adj_.find(ek);
    if (it == adj_.end()) return -1;
    if (it->second[0] == tid) return it->second[1];
    if (it->second[1] == tid) return it->second[0];
    return -1;
  }

  bool get_pair(uint64_t ek, int& t1, int& t2) const {
    auto it = adj_.find(ek);
    if (it == adj_.end() || it->second[0] < 0 || it->second[1] < 0) return false;
    t1 = it->second[0];
    t2 = it->second[1];
    return true;
  }

  bool has_edge(uint64_t ek) const { return adj_.find(ek) != adj_.end(); }

  const std::unordered_map<uint64_t, std::array<int, 2>>& map() const { return adj_; }

 private:
  std::unordered_map<uint64_t, std::array<int, 2>> adj_;
  size_t non_manifold_drops_ = 0;
};

// Smooth surface elevation z_surf(y): piecewise-linear between stations,
// smoothly cosine-tapered to z_ref (mean station elevation) outside [y_min, y_max]
// so global elevation offsets (e.g., high-altitude surveys) never create artificial cliffs.
double eval_surface_z(double y, const std::vector<std::pair<double, double>>& stations,
                      double taper_len, double z_ref) {
  if (stations.empty()) return z_ref;
  const double y_min = stations.front().first;
  const double y_max = stations.back().first;
  if (y <= y_min) {
    const double dz0 = stations.front().second - z_ref;
    if (std::abs(dz0) < 1e-12) return z_ref;
    const double d = y_min - y;
    if (d >= taper_len) return z_ref;
    return z_ref + dz0 * 0.5 * (1.0 + std::cos(kPi * d / taper_len));
  }
  if (y >= y_max) {
    const double dz1 = stations.back().second - z_ref;
    if (std::abs(dz1) < 1e-12) return z_ref;
    const double d = y - y_max;
    if (d >= taper_len) return z_ref;
    return z_ref + dz1 * 0.5 * (1.0 + std::cos(kPi * d / taper_len));
  }
  auto it = std::upper_bound(
      stations.begin(), stations.end(), y,
      [](double val, const std::pair<double, double>& p) { return val < p.first; });
  const size_t idx = static_cast<size_t>(it - stations.begin());
  if (idx == 0) return stations.front().second;
  if (idx >= stations.size()) return stations.back().second;
  const double y0 = stations[idx - 1].first;
  const double y1 = stations[idx].first;
  const double dy = y1 - y0;
  const double f = (dy > 1e-12) ? (y - y0) / dy : 0.0;
  return stations[idx - 1].second + f * (stations[idx].second - stations[idx - 1].second);
}

bool point_in_tri_ccw(const Pt& a, const Pt& b, const Pt& c, const Pt& p) {
  constexpr double kEps = -1e-14;
  return orient2d(a, b, p) >= kEps && orient2d(b, c, p) >= kEps && orient2d(c, a, p) >= kEps;
}

// Locates a live triangle containing `p` using jump-and-walk over `adj`, with linear fallback.
int locate_containing_tri(const Pt& p, const std::vector<Pt>& pts,
                          const std::vector<Tri>& tris, const TriAdjacency& adj, int hint_tri) {
  const size_t nt = tris.size();
  int cur = -1;
  if (hint_tri >= 0 && static_cast<size_t>(hint_tri) < nt && tris[static_cast<size_t>(hint_tri)].alive) {
    cur = hint_tri;
  }
  // Pick closest triangle among up to 32 deterministic stride samples to accelerate walk.
  double best_d2 = 1.0e300;
  if (cur >= 0) {
    const Tri& tr = tris[static_cast<size_t>(cur)];
    const double cy = (pts[tr.v[0]].y + pts[tr.v[1]].y + pts[tr.v[2]].y) / 3.0;
    const double cz = (pts[tr.v[0]].z + pts[tr.v[1]].z + pts[tr.v[2]].z) / 3.0;
    best_d2 = (cy - p.y) * (cy - p.y) + (cz - p.z) * (cz - p.z);
  }
  const size_t stride = std::max<size_t>(1, nt / 32);
  for (size_t t = 0; t < nt; t += stride) {
    if (!tris[t].alive) continue;
    const Tri& tr = tris[t];
    const double cy = (pts[tr.v[0]].y + pts[tr.v[1]].y + pts[tr.v[2]].y) / 3.0;
    const double cz = (pts[tr.v[0]].z + pts[tr.v[1]].z + pts[tr.v[2]].z) / 3.0;
    const double d2 = (cy - p.y) * (cy - p.y) + (cz - p.z) * (cz - p.z);
    if (d2 < best_d2) {
      best_d2 = d2;
      cur = static_cast<int>(t);
    }
  }
  // Directed walk toward p.
  for (int step = 0; cur >= 0 && step < 256; ++step) {
    const Tri& tr = tris[static_cast<size_t>(cur)];
    int worst_k = -1;
    double worst_o = -1e-14;
    for (int k = 0; k < 3; ++k) {
      const double o = orient2d(pts[static_cast<size_t>(tr.v[k])],
                                pts[static_cast<size_t>(tr.v[(k + 1) % 3])], p);
      if (o < worst_o) {
        worst_o = o;
        worst_k = k;
      }
    }
    if (worst_k < 0) return cur;
    const int nxt = adj.other_tri(edge_key(tr.v[worst_k], tr.v[(worst_k + 1) % 3]), cur);
    if (nxt < 0 || !tris[static_cast<size_t>(nxt)].alive) break;
    cur = nxt;
  }
  // Deterministic linear fallback if walk stalled on a near-degenerate edge.
  for (size_t t = 0; t < nt; ++t) {
    if (!tris[t].alive) continue;
    if (point_in_tri_ccw(pts[static_cast<size_t>(tris[t].v[0])],
                         pts[static_cast<size_t>(tris[t].v[1])],
                         pts[static_cast<size_t>(tris[t].v[2])], p)) {
      return static_cast<int>(t);
    }
  }
  return -1;
}

// Bowyer-Watson incremental Delaunay insertion of vertex `vid` using adjacency BFS cavity search.
// Never silently drops a vertex: falls back to 1-to-3 split of the containing triangle on
// numerical ties, and returns false only if `vid` lies outside the triangulation.
bool bw_insert_vertex(int vid, const std::vector<Pt>& pts, std::vector<Tri>& tris,
                      TriAdjacency& adj, int& hint_tri) {
  const Pt& p = pts[static_cast<size_t>(vid)];
  const int start_t = locate_containing_tri(p, pts, tris, adj, hint_tri);
  if (start_t < 0) return false;

  std::vector<int> bad;
  std::unordered_set<int> visited;
  std::vector<int> queue;
  queue.push_back(start_t);
  visited.insert(start_t);
  for (size_t head = 0; head < queue.size(); ++head) {
    const int tid = queue[head];
    const Tri& tr = tris[static_cast<size_t>(tid)];
    if (!tr.alive) continue;
    const bool in_circ = incircle_ccw(pts[static_cast<size_t>(tr.v[0])],
                                      pts[static_cast<size_t>(tr.v[1])],
                                      pts[static_cast<size_t>(tr.v[2])], p) > 0.0;
    if (in_circ || tid == start_t) {
      bad.push_back(tid);
      for (int k = 0; k < 3; ++k) {
        const int nb = adj.other_tri(edge_key(tr.v[k], tr.v[(k + 1) % 3]), tid);
        if (nb >= 0 && tris[static_cast<size_t>(nb)].alive && visited.insert(nb).second) {
          queue.push_back(nb);
        }
      }
    }
  }
  if (bad.empty()) {
    bad.push_back(start_t);
  }

  // Directed boundary edges of the polygonal cavity (edges appearing once in bad tris).
  std::unordered_map<uint64_t, int> edge_cnt;
  edge_cnt.reserve(bad.size() * 3);
  std::vector<std::pair<int, int>> directed_edges;
  directed_edges.reserve(bad.size() * 3);
  for (int tid : bad) {
    for (int k = 0; k < 3; ++k) {
      const int u = tris[static_cast<size_t>(tid)].v[k];
      const int v = tris[static_cast<size_t>(tid)].v[(k + 1) % 3];
      ++edge_cnt[edge_key(u, v)];
      directed_edges.emplace_back(u, v);
    }
  }
  // Pre-validate that every cavity boundary triangle is non-degenerate before mutating mesh.
  for (const auto& e : directed_edges) {
    if (edge_cnt[edge_key(e.first, e.second)] == 1) {
      const double o = orient2d(pts[static_cast<size_t>(e.first)],
                                pts[static_cast<size_t>(e.second)], p);
      if (!(std::abs(o) > 1e-18) || !std::isfinite(o)) {
        return false;
      }
    }
  }
  for (int tid : bad) {
    adj.remove_tri(tid, tris[static_cast<size_t>(tid)]);
    tris[static_cast<size_t>(tid)].alive = false;
  }
  for (const auto& e : directed_edges) {
    if (edge_cnt[edge_key(e.first, e.second)] == 1) {
      Tri nt;
      nt.v[0] = e.first;
      nt.v[1] = e.second;
      nt.v[2] = vid;
      if (orient2d(pts[static_cast<size_t>(nt.v[0])],
                   pts[static_cast<size_t>(nt.v[1])],
                   pts[static_cast<size_t>(nt.v[2])]) < 0.0) {
        std::swap(nt.v[0], nt.v[1]);
      }
      nt.alive = true;
      const int nid = static_cast<int>(tris.size());
      tris.push_back(nt);
      adj.add_tri(nid, nt);
      hint_tri = nid;
    }
  }
  return true;
}

// Segment-segment strict intersection test (excluding shared endpoints).
bool segments_properly_intersect(const Pt& a, const Pt& b, const Pt& c, const Pt& d) {
  const double o1 = orient2d(a, b, c);
  const double o2 = orient2d(a, b, d);
  const double o3 = orient2d(c, d, a);
  const double o4 = orient2d(c, d, b);
  return ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) &&
         ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0));
}

// Enforces a constrained edge (u, v) via Sloan diagonal flipping using incremental O(1)
// local adjacency updates. Returns true iff edge (u, v) is present on return.
bool enforce_constrained_edge(int u, int v, const std::vector<Pt>& pts,
                              std::vector<Tri>& tris, TriAdjacency& adj) {
  const uint64_t target_k = edge_key(u, v);
  if (adj.has_edge(target_k)) return true;

  // Collect all currently intersecting edges once in deterministic order.
  std::vector<uint64_t> crossing;
  for (const auto& kv : adj.map()) {
    if (kv.second[0] < 0 || kv.second[1] < 0) continue;
    const uint64_t ek = kv.first;
    const int e0 = static_cast<int>(ek >> 32);
    const int e1 = static_cast<int>(ek & 0xffffffffULL);
    if (e0 == u || e0 == v || e1 == u || e1 == v) continue;
    if (segments_properly_intersect(pts[static_cast<size_t>(u)], pts[static_cast<size_t>(v)],
                                    pts[static_cast<size_t>(e0)], pts[static_cast<size_t>(e1)])) {
      crossing.push_back(ek);
    }
  }
  std::sort(crossing.begin(), crossing.end());

  const int max_flips = std::max(64, static_cast<int>(crossing.size()) * 8);
  for (int step = 0; step < max_flips && !crossing.empty(); ++step) {
    if (adj.has_edge(target_k)) return true;
    bool flipped_any = false;
    for (size_t idx = 0; idx < crossing.size(); ++idx) {
      const uint64_t ek = crossing[idx];
      int t1 = -1, t2 = -1;
      if (!adj.get_pair(ek, t1, t2)) {
        crossing.erase(crossing.begin() + static_cast<std::ptrdiff_t>(idx));
        flipped_any = true;
        break;
      }
      const int e0 = static_cast<int>(ek >> 32);
      const int e1 = static_cast<int>(ek & 0xffffffffULL);
      int opp1 = -1, opp2 = -1;
      for (int k = 0; k < 3; ++k) {
        if (tris[static_cast<size_t>(t1)].v[k] != e0 && tris[static_cast<size_t>(t1)].v[k] != e1) {
          opp1 = tris[static_cast<size_t>(t1)].v[k];
        }
        if (tris[static_cast<size_t>(t2)].v[k] != e0 && tris[static_cast<size_t>(t2)].v[k] != e1) {
          opp2 = tris[static_cast<size_t>(t2)].v[k];
        }
      }
      if (opp1 < 0 || opp2 < 0 || opp1 == opp2) continue;
      // Check strict convexity of quad (e0, opp1, e1, opp2).
      const double a1 = orient2d(pts[static_cast<size_t>(opp1)], pts[static_cast<size_t>(opp2)],
                                 pts[static_cast<size_t>(e0)]);
      const double a2 = orient2d(pts[static_cast<size_t>(opp2)], pts[static_cast<size_t>(opp1)],
                                 pts[static_cast<size_t>(e1)]);
      if ((a1 > 1e-18 && a2 > 1e-18) || (a1 < -1e-18 && a2 < -1e-18)) {
        adj.remove_tri(t1, tris[static_cast<size_t>(t1)]);
        adj.remove_tri(t2, tris[static_cast<size_t>(t2)]);

        tris[static_cast<size_t>(t1)].v[0] = opp1;
        tris[static_cast<size_t>(t1)].v[1] = opp2;
        tris[static_cast<size_t>(t1)].v[2] = e0;
        if (orient2d(pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[0])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[1])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[2])]) < 0.0) {
          std::swap(tris[static_cast<size_t>(t1)].v[0], tris[static_cast<size_t>(t1)].v[1]);
        }
        tris[static_cast<size_t>(t2)].v[0] = opp2;
        tris[static_cast<size_t>(t2)].v[1] = opp1;
        tris[static_cast<size_t>(t2)].v[2] = e1;
        if (orient2d(pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[0])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[1])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[2])]) < 0.0) {
          std::swap(tris[static_cast<size_t>(t2)].v[0], tris[static_cast<size_t>(t2)].v[1]);
        }
        adj.add_tri(t1, tris[static_cast<size_t>(t1)]);
        adj.add_tri(t2, tris[static_cast<size_t>(t2)]);

        crossing.erase(crossing.begin() + static_cast<std::ptrdiff_t>(idx));
        const uint64_t new_ek = edge_key(opp1, opp2);
        if (new_ek != target_k && opp1 != u && opp1 != v && opp2 != u && opp2 != v &&
            segments_properly_intersect(pts[static_cast<size_t>(u)], pts[static_cast<size_t>(v)],
                                        pts[static_cast<size_t>(opp1)], pts[static_cast<size_t>(opp2)])) {
          crossing.push_back(new_ek);
        }
        flipped_any = true;
        break;
      }
    }
    if (!flipped_any) break;
  }
  return adj.has_edge(target_k);
}

// Delaunay edge-flip pass preserving all constrained edges using incremental adjacency.
void delaunay_flip_cleanup(const std::vector<Pt>& pts, std::vector<Tri>& tris,
                           TriAdjacency& adj,
                           const std::unordered_set<uint64_t>& constrained_edges) {
  for (int pass = 0; pass < 8; ++pass) {
    std::vector<uint64_t> sorted_keys;
    sorted_keys.reserve(adj.map().size());
    for (const auto& kv : adj.map()) sorted_keys.push_back(kv.first);
    std::sort(sorted_keys.begin(), sorted_keys.end());
    bool flipped = false;
    for (uint64_t ek : sorted_keys) {
      if (constrained_edges.count(ek)) continue;
      int t1 = -1, t2 = -1;
      if (!adj.get_pair(ek, t1, t2)) continue;
      if (!tris[static_cast<size_t>(t1)].alive || !tris[static_cast<size_t>(t2)].alive) continue;
      const int e0 = static_cast<int>(ek >> 32);
      const int e1 = static_cast<int>(ek & 0xffffffffULL);
      int opp1 = -1, opp2 = -1;
      for (int k = 0; k < 3; ++k) {
        if (tris[static_cast<size_t>(t1)].v[k] != e0 && tris[static_cast<size_t>(t1)].v[k] != e1) {
          opp1 = tris[static_cast<size_t>(t1)].v[k];
        }
        if (tris[static_cast<size_t>(t2)].v[k] != e0 && tris[static_cast<size_t>(t2)].v[k] != e1) {
          opp2 = tris[static_cast<size_t>(t2)].v[k];
        }
      }
      if (opp1 < 0 || opp2 < 0 || opp1 == opp2) continue;
      const double cur_min = std::min(
          tri_min_angle_deg(pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[0])],
                            pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[1])],
                            pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[2])]),
          tri_min_angle_deg(pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[0])],
                            pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[1])],
                            pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[2])]));
      const double a1 = orient2d(pts[static_cast<size_t>(opp1)], pts[static_cast<size_t>(opp2)],
                                 pts[static_cast<size_t>(e0)]);
      const double a2 = orient2d(pts[static_cast<size_t>(opp2)], pts[static_cast<size_t>(opp1)],
                                 pts[static_cast<size_t>(e1)]);
      if (!((a1 > 0.0 && a2 > 0.0) || (a1 < 0.0 && a2 < 0.0))) continue;
      const double new_min = std::min(
          tri_min_angle_deg(pts[static_cast<size_t>(opp1)], pts[static_cast<size_t>(opp2)],
                            pts[static_cast<size_t>(e0)]),
          tri_min_angle_deg(pts[static_cast<size_t>(opp2)], pts[static_cast<size_t>(opp1)],
                            pts[static_cast<size_t>(e1)]));
      if (new_min > cur_min + 0.05) {
        adj.remove_tri(t1, tris[static_cast<size_t>(t1)]);
        adj.remove_tri(t2, tris[static_cast<size_t>(t2)]);
        tris[static_cast<size_t>(t1)].v[0] = opp1;
        tris[static_cast<size_t>(t1)].v[1] = opp2;
        tris[static_cast<size_t>(t1)].v[2] = e0;
        if (orient2d(pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[0])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[1])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t1)].v[2])]) < 0.0) {
          std::swap(tris[static_cast<size_t>(t1)].v[0], tris[static_cast<size_t>(t1)].v[1]);
        }
        tris[static_cast<size_t>(t2)].v[0] = opp2;
        tris[static_cast<size_t>(t2)].v[1] = opp1;
        tris[static_cast<size_t>(t2)].v[2] = e1;
        if (orient2d(pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[0])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[1])],
                     pts[static_cast<size_t>(tris[static_cast<size_t>(t2)].v[2])]) < 0.0) {
          std::swap(tris[static_cast<size_t>(t2)].v[0], tris[static_cast<size_t>(t2)].v[1]);
        }
        adj.add_tri(t1, tris[static_cast<size_t>(t1)]);
        adj.add_tri(t2, tris[static_cast<size_t>(t2)]);
        flipped = true;
      }
    }
    if (!flipped) break;
  }
}

// Constrained Laplacian smoothing on unlocked interior vertices:
// accepts a move only if all incident triangles remain strictly CCW and
// the local worst angle strictly improves.
void smooth_interior_vertices(std::vector<Pt>& pts, const std::vector<Tri>& tris, int n_passes) {
  std::vector<std::vector<size_t>> v2t(pts.size());
  std::vector<std::vector<int>> v2n(pts.size());
  for (size_t t = 0; t < tris.size(); ++t) {
    if (!tris[t].alive) continue;
    for (int k = 0; k < 3; ++k) {
      const int u = tris[t].v[k];
      const int v = tris[t].v[(k + 1) % 3];
      const int w = tris[t].v[(k + 2) % 3];
      v2t[static_cast<size_t>(u)].push_back(t);
      v2n[static_cast<size_t>(u)].push_back(v);
      v2n[static_cast<size_t>(u)].push_back(w);
    }
  }
  for (size_t i = 0; i < pts.size(); ++i) {
    auto& nb = v2n[i];
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  for (int pass = 0; pass < n_passes; ++pass) {
    for (size_t i = 0; i < pts.size(); ++i) {
      if (pts[i].locked || v2n[i].empty() || v2t[i].empty()) continue;
      double sy = 0.0, sz = 0.0;
      for (int nb : v2n[i]) {
        sy += pts[static_cast<size_t>(nb)].y;
        sz += pts[static_cast<size_t>(nb)].z;
      }
      const double inv = 1.0 / static_cast<double>(v2n[i].size());
      const Pt old_p = pts[i];
      const Pt target{sy * inv, sz * inv, false};

      double old_min = 180.0;
      for (size_t t : v2t[i]) {
        old_min = std::min(old_min, tri_min_angle_deg(
            pts[static_cast<size_t>(tris[t].v[0])],
            pts[static_cast<size_t>(tris[t].v[1])],
            pts[static_cast<size_t>(tris[t].v[2])]));
      }
      for (double omega : {0.6, 0.3}) {
        pts[i].y = old_p.y + omega * (target.y - old_p.y);
        pts[i].z = old_p.z + omega * (target.z - old_p.z);
        bool ok = true;
        double new_min = 180.0;
        for (size_t t : v2t[i]) {
          const Pt& a = pts[static_cast<size_t>(tris[t].v[0])];
          const Pt& b = pts[static_cast<size_t>(tris[t].v[1])];
          const Pt& c = pts[static_cast<size_t>(tris[t].v[2])];
          if (orient2d(a, b, c) <= 0.0) {
            ok = false;
            break;
          }
          new_min = std::min(new_min, tri_min_angle_deg(a, b, c));
        }
        if (ok && new_min > old_min + 1e-4) {
          break;
        }
        pts[i] = old_p;
      }
    }
  }
}

std::vector<std::pair<double, double>> deduplicate_stations_median(
    const std::vector<std::pair<double, double>>& stations_in) {
  if (stations_in.size() < 2) {
    throw std::runtime_error("Auto-L0 mesh generator requires at least 2 stations");
  }
  for (const auto& s : stations_in) {
    if (!std::isfinite(s.first) || !std::isfinite(s.second)) {
      throw std::runtime_error("Auto-L0 mesh generator received non-finite station coordinates");
    }
  }
  std::vector<std::pair<double, double>> stations = stations_in;
  std::sort(stations.begin(), stations.end());
  // Deduplicate stations within 1e-3 m using median elevation per cluster.
  std::vector<std::pair<double, double>> uniq_sta;
  uniq_sta.reserve(stations.size());
  std::vector<double> cluster_zs;
  for (size_t i = 0; i < stations.size(); ) {
    size_t j = i + 1;
    while (j < stations.size() && std::abs(stations[j].first - stations[i].first) <= 1e-3) ++j;
    cluster_zs.clear();
    cluster_zs.reserve(j - i);
    for (size_t k = i; k < j; ++k) cluster_zs.push_back(stations[k].second);
    std::sort(cluster_zs.begin(), cluster_zs.end());
    uniq_sta.emplace_back(stations[i].first, cluster_zs[cluster_zs.size() / 2]);
    i = j;
  }
  if (uniq_sta.size() < 2) {
    throw std::runtime_error("Auto-L0 mesh generator requires at least 2 distinct station x-coordinates");
  }
  return uniq_sta;
}

struct ConstrainedSeg {
  int u = 0;
  int v = 0;
  bool is_surface = false;
};

struct SegBall {
  double my = 0.0, mz = 0.0, len = 0.0;
};

struct AutoL0SeedLayout {
  double y_L = 0.0, y_R = 0.0, z_top = 0.0, z_bot = 0.0;
  double pad = 0.0, air_h = 0.0, d_sta = 0.0;
  std::vector<Pt> pts;
  std::vector<int> surf_ids;
  std::vector<int> station_vert_ids;
  std::vector<int> top_wall;
  std::vector<int> bot_wall;
  std::vector<ConstrainedSeg> c_segs;
  std::vector<double> core_seg_lens;
  std::vector<double> surf_seg_ym, surf_seg_zm, surf_seg_len;
  std::vector<SegBall> seg_balls;
};

double eval_local_h(const AutoL0SeedLayout& lay, double y, double z) {
  double best = 1.0e30;
  for (size_t i = 0; i < lay.surf_seg_len.size(); ++i) {
    const double d = std::hypot(y - lay.surf_seg_ym[i], z - lay.surf_seg_zm[i]);
    best = std::min(best, lay.surf_seg_len[i] + 0.22 * d);
  }
  return best;
}

bool encroaches_any_seg(const std::vector<SegBall>& seg_balls, double y, double z, double factor) {
  for (const auto& sb : seg_balls) {
    const double rad = factor * sb.len;
    const double dy = y - sb.my;
    if (std::abs(dy) >= rad) continue;
    const double dz = z - sb.mz;
    if (std::abs(dz) >= rad) continue;
    if (dy * dy + dz * dz < rad * rad) return true;
  }
  return false;
}

AutoL0SeedLayout build_auto_l0_boundary_and_seeds(
    const std::vector<std::pair<double, double>>& stations,
    const std::vector<double>& freqs,
    double rho0) {
  double f_min = 1.0e-3;
  double f_max = 1.0;
  if (!freqs.empty()) {
    bool have_f = false;
    for (double f : freqs) {
      if (f > 0.0 && std::isfinite(f)) {
        if (!have_f) {
          f_min = f_max = f;
          have_f = true;
        } else {
          f_min = std::min(f_min, f);
          f_max = std::max(f_max, f);
        }
      }
    }
    if (!have_f) {
      throw std::runtime_error("Auto-L0 mesh generator received no finite positive frequencies");
    }
  }
  const double delta_max = 503.2921210448704 * std::sqrt(rho0 / f_min);
  const double delta_min = 503.2921210448704 * std::sqrt(rho0 / f_max);

  const double y_min = stations.front().first;
  const double y_max = stations.back().first;
  const double survey_len = std::max(100.0, y_max - y_min);
  std::vector<double> gaps;
  gaps.reserve(stations.size());
  double z_min_surf = stations.front().second;
  double z_max_surf = stations.front().second;
  double z_sum = 0.0;
  for (size_t i = 0; i < stations.size(); ++i) {
    z_min_surf = std::min(z_min_surf, stations[i].second);
    z_max_surf = std::max(z_max_surf, stations[i].second);
    z_sum += stations[i].second;
    if (i > 0) {
      const double g = stations[i].first - stations[i - 1].first;
      if (g > 1e-3) gaps.push_back(g);
    }
  }
  const double z_mean = z_sum / static_cast<double>(stations.size());
  const double z_relief = std::max(0.0, z_max_surf - z_min_surf);
  std::sort(gaps.begin(), gaps.end());

  AutoL0SeedLayout lay;
  lay.d_sta = gaps.empty() ? (survey_len / 10.0) : gaps[gaps.size() / 2];
  const double h_core = std::min(0.55 * lay.d_sta, std::max(0.08 * lay.d_sta, 2.2 * delta_min));
  const double taper_len = std::max(5.0 * z_relief, 3.0 * lay.d_sta);
  lay.pad = std::max(5.0 * delta_max, std::max(2.5 * survey_len, 40.0 * lay.d_sta));
  lay.air_h = std::max(3.0 * delta_max, std::max(1.8 * survey_len, 30.0 * lay.d_sta));
  lay.y_L = y_min - lay.pad;
  lay.y_R = y_max + lay.pad;
  lay.z_bot = z_max_surf + lay.pad;
  lay.z_top = z_min_surf - lay.air_h;

  // 1. Build graded 1D surface polyline from y_L to y_R preserving exact stations.
  struct SurfNode { double y = 0.0, z = 0.0; int station_idx = -1; };
  std::vector<SurfNode> surf;
  {
    std::vector<double> left_y;
    double cur = y_min;
    double step = std::max(0.8 * h_core, std::min(1.25 * h_core, gaps.empty() ? h_core : gaps.front()));
    while (cur - step > lay.y_L + 0.55 * step) {
      cur -= step;
      left_y.push_back(cur);
      step *= 1.36;
    }
    left_y.push_back(lay.y_L);
    std::reverse(left_y.begin(), left_y.end());
    for (double yv : left_y) {
      surf.push_back(SurfNode{yv, eval_surface_z(yv, stations, taper_len, z_mean), -1});
    }
  }
  for (size_t i = 0; i < stations.size(); ++i) {
    surf.push_back(SurfNode{stations[i].first, stations[i].second, static_cast<int>(i)});
    if (i + 1 < stations.size()) {
      const double g = stations[i + 1].first - stations[i].first;
      int n_sub = 1;
      if (g > 1.25 * h_core) {
        n_sub = std::min(16, std::max(2, static_cast<int>(std::ceil(g / h_core))));
      }
      const double seg_len = std::hypot(g, stations[i + 1].second - stations[i].second) /
                             static_cast<double>(n_sub);
      for (int k = 0; k < n_sub; ++k) lay.core_seg_lens.push_back(seg_len);
      for (int k = 1; k < n_sub; ++k) {
        const double f = static_cast<double>(k) / static_cast<double>(n_sub);
        const double yv = stations[i].first + f * g;
        const double zv = stations[i].second + f * (stations[i + 1].second - stations[i].second);
        surf.push_back(SurfNode{yv, zv, -1});
      }
    }
  }
  {
    double cur = y_max;
    double step = std::max(0.8 * h_core, std::min(1.25 * h_core, gaps.empty() ? h_core : gaps.back()));
    while (cur + step < lay.y_R - 0.55 * step) {
      cur += step;
      surf.push_back(SurfNode{cur, eval_surface_z(cur, stations, taper_len, z_mean), -1});
      step *= 1.36;
    }
    surf.push_back(SurfNode{lay.y_R, eval_surface_z(lay.y_R, stations, taper_len, z_mean), -1});
  }
  if (surf.size() < 2) {
    throw std::runtime_error("Auto-L0 mesh generator failed to construct surface polyline");
  }

  // 2. Assemble locked boundary & interface vertices.
  lay.surf_ids.reserve(surf.size());
  lay.station_vert_ids.assign(stations.size(), -1);
  for (const auto& sn : surf) {
    const int id = static_cast<int>(lay.pts.size());
    lay.pts.push_back(Pt{sn.y, sn.z, true});
    lay.surf_ids.push_back(id);
    if (sn.station_idx >= 0) lay.station_vert_ids[static_cast<size_t>(sn.station_idx)] = id;
  }

  const double h_left_end = std::max(1.0, std::hypot(surf[1].y - surf[0].y, surf[1].z - surf[0].z));
  const double h_right_end = std::max(1.0, std::hypot(surf.back().y - surf[surf.size() - 2].y,
                                                      surf.back().z - surf[surf.size() - 2].z));
  auto add_wall_chain = [&](double x_const, double z_start, double z_end, double h0,
                            int start_id, std::vector<int>& out_ids) {
    out_ids.clear();
    out_ids.push_back(start_id);
    const double dir = (z_end > z_start) ? 1.0 : -1.0;
    const double total = std::abs(z_end - z_start);
    double cur = 0.0;
    double step = std::min(std::max(0.75 * h0, total / 8.0), h0 * 1.15);
    while (cur + step < total - 0.55 * step) {
      cur += step;
      out_ids.push_back(static_cast<int>(lay.pts.size()));
      lay.pts.push_back(Pt{x_const, z_start + dir * cur, true});
      step *= 1.32;
    }
    out_ids.push_back(static_cast<int>(lay.pts.size()));
    lay.pts.push_back(Pt{x_const, z_end, true});
  };

  std::vector<int> left_down, right_down, left_up, right_up;
  add_wall_chain(lay.y_L, surf.front().z, lay.z_bot, h_left_end, lay.surf_ids.front(), left_down);
  add_wall_chain(lay.y_R, surf.back().z, lay.z_bot, h_right_end, lay.surf_ids.back(), right_down);
  add_wall_chain(lay.y_L, surf.front().z, lay.z_top, h_left_end, lay.surf_ids.front(), left_up);
  add_wall_chain(lay.y_R, surf.back().z, lay.z_top, h_right_end, lay.surf_ids.back(), right_up);

  auto add_horiz_wall = [&](double z_const, int id_L, int id_R, double h_corner,
                            std::vector<int>& out_ids) {
    out_ids.clear();
    out_ids.push_back(id_L);
    const double span = lay.y_R - lay.y_L;
    const int n_seg = std::max(4, static_cast<int>(std::round(span / std::max(1.0, h_corner))));
    for (int k = 1; k < n_seg; ++k) {
      const double yv = lay.y_L + (span * static_cast<double>(k)) / static_cast<double>(n_seg);
      out_ids.push_back(static_cast<int>(lay.pts.size()));
      lay.pts.push_back(Pt{yv, z_const, true});
    }
    out_ids.push_back(id_R);
  };

  const double h_bot_corner = std::abs(lay.pts[static_cast<size_t>(left_down.back())].z -
                                       lay.pts[static_cast<size_t>(left_down[left_down.size() - 2])].z);
  const double h_top_corner = std::abs(lay.pts[static_cast<size_t>(left_up.back())].z -
                                       lay.pts[static_cast<size_t>(left_up[left_up.size() - 2])].z);
  add_horiz_wall(lay.z_bot, left_down.back(), right_down.back(), h_bot_corner, lay.bot_wall);
  add_horiz_wall(lay.z_top, left_up.back(), right_up.back(), h_top_corner, lay.top_wall);

  auto push_chain = [&](const std::vector<int>& chain, bool is_surf) {
    for (size_t i = 0; i + 1 < chain.size(); ++i) {
      lay.c_segs.push_back(ConstrainedSeg{chain[i], chain[i + 1], is_surf});
    }
  };
  push_chain(lay.surf_ids, true);
  push_chain(left_down, false);
  push_chain(right_down, false);
  push_chain(left_up, false);
  push_chain(right_up, false);
  push_chain(lay.bot_wall, false);
  push_chain(lay.top_wall, false);

  lay.surf_seg_ym.resize(surf.size() - 1);
  lay.surf_seg_zm.resize(surf.size() - 1);
  lay.surf_seg_len.resize(surf.size() - 1);
  for (size_t i = 0; i + 1 < surf.size(); ++i) {
    lay.surf_seg_ym[i] = 0.5 * (surf[i].y + surf[i + 1].y);
    lay.surf_seg_zm[i] = 0.5 * (surf[i].z + surf[i + 1].z);
    lay.surf_seg_len[i] = std::hypot(surf[i + 1].y - surf[i].y, surf[i + 1].z - surf[i].z);
  }
  lay.seg_balls.reserve(lay.c_segs.size());
  for (const auto& s : lay.c_segs) {
    const Pt& a = lay.pts[static_cast<size_t>(s.u)];
    const Pt& b = lay.pts[static_cast<size_t>(s.v)];
    lay.seg_balls.push_back(SegBall{0.5 * (a.y + b.y), 0.5 * (a.z + b.z), std::hypot(b.y - a.y, b.z - a.z)});
  }

  // 3. Place graded interior points (earth downward & air upward) using staggered hex-like rows.
  PointQuadtree pt_tree(lay.y_L, lay.y_R, lay.z_top, lay.z_bot);
  for (size_t i = 0; i < lay.pts.size(); ++i) pt_tree.insert(static_cast<int>(i), lay.pts);

  auto point_clear = [&](double y, double z, double h_req) {
    if (y <= lay.y_L + 1e-6 || y >= lay.y_R - 1e-6 || z <= lay.z_top + 1e-6 || z >= lay.z_bot - 1e-6) {
      return false;
    }
    if (encroaches_any_seg(lay.seg_balls, y, z, 0.62)) return false;
    return !pt_tree.has_point_within(y, z, 0.66 * h_req, lay.pts);
  };

  auto populate_halfspace = [&](bool earth_side) {
    const double sign = earth_side ? 1.0 : -1.0;
    const double max_depth = earth_side ? (lay.z_bot - z_max_surf) : (z_min_surf - lay.z_top);
    double zeta = 0.72 * h_core;
    double dz = 0.72 * h_core;
    int row_idx = 0;
    while (zeta < max_depth * 0.96) {
      double y_cur = lay.y_L;
      if (row_idx % 2 == 1) y_cur += 0.5 * eval_local_h(lay, lay.y_L, z_mean + sign * zeta);
      while (y_cur < lay.y_R) {
        const double zs = eval_surface_z(y_cur, stations, taper_len, z_mean);
        const double z_pt = z_mean + (zs - z_mean) * std::exp(-zeta / std::max(1.0, taper_len)) + sign * zeta;
        const double h_loc = eval_local_h(lay, y_cur, z_pt);
        if (dz >= 0.48 * h_loc && point_clear(y_cur, z_pt, h_loc)) {
          const int id = static_cast<int>(lay.pts.size());
          lay.pts.push_back(Pt{y_cur, z_pt, false});
          pt_tree.insert(id, lay.pts);
        }
        y_cur += std::max(0.85 * h_loc, 0.5 * h_core);
      }
      dz = std::max(dz * 1.18, 0.20 * zeta);
      zeta += dz;
      ++row_idx;
    }
  };
  populate_halfspace(true);
  populate_halfspace(false);
  return lay;
}

void triangulate_and_refine_auto_l0(AutoL0SeedLayout& lay,
                                    double mid_y, double mid_z, double scale_norm,
                                    std::vector<Pt>& npts,
                                    std::vector<Tri>& clean_tris,
                                    TriAdjacency& clean_adj,
                                    std::unordered_set<uint64_t>& surface_edge_set) {
  const double inv_scale = 1.0 / scale_norm;
  npts.resize(lay.pts.size());
  for (size_t i = 0; i < lay.pts.size(); ++i) {
    npts[i] = Pt{(lay.pts[i].y - mid_y) * inv_scale, (lay.pts[i].z - mid_z) * inv_scale, lay.pts[i].locked};
  }
  PointQuadtree pt_tree(lay.y_L, lay.y_R, lay.z_top, lay.z_bot);
  for (size_t i = 0; i < lay.pts.size(); ++i) pt_tree.insert(static_cast<int>(i), lay.pts);

  constexpr double kSuperM = 10.0;
  const int sv0 = static_cast<int>(npts.size());
  npts.push_back(Pt{-2.0 * kSuperM, -kSuperM, true});
  const int sv1 = static_cast<int>(npts.size());
  npts.push_back(Pt{2.0 * kSuperM, -kSuperM, true});
  const int sv2 = static_cast<int>(npts.size());
  npts.push_back(Pt{0.0, 2.0 * kSuperM, true});

  std::vector<Tri> tris;
  tris.reserve(npts.size() * 4);
  TriAdjacency adj;
  adj.reserve(npts.size() * 6);
  Tri super_t{{sv0, sv1, sv2}, true};
  if (orient2d(npts[static_cast<size_t>(sv0)], npts[static_cast<size_t>(sv1)],
               npts[static_cast<size_t>(sv2)]) < 0.0) {
    std::swap(super_t.v[0], super_t.v[1]);
  }
  tris.push_back(super_t);
  adj.add_tri(0, super_t);

  int hint_tri = 0;
  for (int i = 0; i < sv0; ++i) {
    if (!bw_insert_vertex(i, npts, tris, adj, hint_tri)) {
      throw std::runtime_error("Auto-L0 Bowyer-Watson failed to insert boundary/interior vertex");
    }
  }

  // Ruppert-style circumcenter insertion for any triangle with min_angle < 25.0 deg.
  auto is_super = [&](int vid) { return vid == sv0 || vid == sv1 || vid == sv2; };
  constexpr double kTargetMinAng = 25.0;
  for (int iter = 0; iter < 240; ++iter) {
    std::vector<std::pair<double, size_t>> skinny;
    for (size_t t = 0; t < tris.size(); ++t) {
      if (!tris[t].alive) continue;
      if (is_super(tris[t].v[0]) || is_super(tris[t].v[1]) || is_super(tris[t].v[2])) continue;
      const double ang = tri_min_angle_deg(
          npts[static_cast<size_t>(tris[t].v[0])],
          npts[static_cast<size_t>(tris[t].v[1])],
          npts[static_cast<size_t>(tris[t].v[2])]);
      if (ang < kTargetMinAng) skinny.emplace_back(ang, t);
    }
    if (skinny.empty()) break;
    std::sort(skinny.begin(), skinny.end());

    bool inserted = false;
    for (const auto& cand : skinny) {
      const size_t t = cand.second;
      double ncy = 0.0, ncz = 0.0;
      if (!circumcenter(npts[static_cast<size_t>(tris[t].v[0])],
                        npts[static_cast<size_t>(tris[t].v[1])],
                        npts[static_cast<size_t>(tris[t].v[2])], ncy, ncz)) {
        continue;
      }
      const double cy = mid_y + ncy * scale_norm;
      const double cz = mid_z + ncz * scale_norm;
      if (cy <= lay.y_L + 1e-3 || cy >= lay.y_R - 1e-3 || cz <= lay.z_top + 1e-3 || cz >= lay.z_bot - 1e-3) {
        continue;
      }
      if (encroaches_any_seg(lay.seg_balls, cy, cz, 0.54)) continue;
      const double h_loc = eval_local_h(lay, cy, cz);
      if (pt_tree.has_point_within(cy, cz, 0.28 * h_loc, lay.pts)) continue;

      const int new_id = static_cast<int>(npts.size());
      npts.push_back(Pt{ncy, ncz, false});
      if (!bw_insert_vertex(new_id, npts, tris, adj, hint_tri)) {
        npts.pop_back();
        continue;
      }
      const int orig_id = static_cast<int>(lay.pts.size());
      lay.pts.push_back(Pt{cy, cz, false});
      pt_tree.insert(orig_id, lay.pts);
      inserted = true;
      break;
    }
    if (!inserted) break;
  }

  // Remove super-triangle vertices and rebuild clean compact adjacency.
  clean_tris.clear();
  clean_tris.reserve(tris.size());
  clean_adj.clear();
  clean_adj.reserve(tris.size() * 2);
  for (const auto& tr : tris) {
    if (!tr.alive) continue;
    if (is_super(tr.v[0]) || is_super(tr.v[1]) || is_super(tr.v[2])) continue;
    const int cid = static_cast<int>(clean_tris.size());
    clean_tris.push_back(tr);
    clean_adj.add_tri(cid, tr);
  }
  if (clean_adj.non_manifold_drops() > 0) {
    throw std::runtime_error("Auto-L0 mesh generator detected non-manifold edge");
  }

  // Enforce all constrained surface and boundary edges via verified Sloan diagonal flips.
  std::unordered_set<uint64_t> constrained_set;
  constrained_set.reserve(lay.c_segs.size() * 2);
  surface_edge_set.clear();
  surface_edge_set.reserve(lay.surf_ids.size() * 2);
  for (const auto& s : lay.c_segs) {
    if (!enforce_constrained_edge(s.u, s.v, npts, clean_tris, clean_adj)) {
      throw std::runtime_error("Auto-L0 mesh generator failed to enforce constrained boundary/surface edge");
    }
    const uint64_t ek = edge_key(s.u, s.v);
    constrained_set.insert(ek);
    if (s.is_surface) surface_edge_set.insert(ek);
  }
  if (clean_adj.non_manifold_drops() > 0) {
    throw std::runtime_error("Auto-L0 mesh generator detected non-manifold edge");
  }

  smooth_interior_vertices(npts, clean_tris, 5);
  delaunay_flip_cleanup(npts, clean_tris, clean_adj, constrained_set);
  if (clean_adj.non_manifold_drops() > 0) {
    throw std::runtime_error("Auto-L0 mesh generator detected non-manifold edge");
  }
  smooth_interior_vertices(npts, clean_tris, 3);
}

ForwardMesh classify_and_assemble_forward_mesh(
    const AutoL0SeedLayout& lay,
    const std::vector<std::pair<double, double>>& stations,
    double rho0, double mid_y, double mid_z, double scale_norm,
    const std::vector<Pt>& npts,
    const std::vector<Tri>& clean_tris,
    const TriAdjacency& clean_adj,
    const std::unordered_set<uint64_t>& surface_edge_set,
    AutoL0MeshStats* stats) {
  std::unordered_set<int> top_wall_verts(lay.top_wall.begin(), lay.top_wall.end());
  std::unordered_set<int> bot_wall_verts(lay.bot_wall.begin(), lay.bot_wall.end());
  std::vector<int> tri_attr(clean_tris.size(), 1);  // default earth (+1)
  std::vector<int> bfs_q;
  bfs_q.reserve(clean_tris.size());
  for (size_t t = 0; t < clean_tris.size(); ++t) {
    if (!clean_tris[t].alive) continue;
    const Tri& tr = clean_tris[t];
    if (top_wall_verts.count(tr.v[0]) || top_wall_verts.count(tr.v[1]) || top_wall_verts.count(tr.v[2])) {
      tri_attr[t] = -1;
      bfs_q.push_back(static_cast<int>(t));
    }
  }
  for (size_t head = 0; head < bfs_q.size(); ++head) {
    const int tid = bfs_q[head];
    const Tri& tr = clean_tris[static_cast<size_t>(tid)];
    for (int k = 0; k < 3; ++k) {
      const uint64_t ek = edge_key(tr.v[k], tr.v[(k + 1) % 3]);
      if (surface_edge_set.count(ek)) continue;
      const int nb = clean_adj.other_tri(ek, tid);
      if (nb >= 0 && clean_tris[static_cast<size_t>(nb)].alive &&
          tri_attr[static_cast<size_t>(nb)] != -1) {
        tri_attr[static_cast<size_t>(nb)] = -1;
        bfs_q.push_back(nb);
      }
    }
  }
  for (size_t t = 0; t < clean_tris.size(); ++t) {
    if (!clean_tris[t].alive) continue;
    const Tri& tr = clean_tris[t];
    if (tri_attr[t] == -1 &&
        (bot_wall_verts.count(tr.v[0]) || bot_wall_verts.count(tr.v[1]) || bot_wall_verts.count(tr.v[2]))) {
      throw std::runtime_error("Auto-L0 topological air flood-fill leaked into earth bottom boundary");
    }
  }

  std::vector<int> old_to_new(npts.size(), -1);
  ForwardMesh out;
  for (const auto& tr : clean_tris) {
    if (!tr.alive) continue;
    for (int k = 0; k < 3; ++k) {
      const size_t ov = static_cast<size_t>(tr.v[k]);
      if (old_to_new[ov] < 0) {
        old_to_new[ov] = static_cast<int>(out.y.size());
        out.y.push_back(mid_y + npts[ov].y * scale_norm);
        out.z.push_back(mid_z + npts[ov].z * scale_norm);
      }
    }
  }
  for (size_t si = 0; si < lay.station_vert_ids.size(); ++si) {
    const int sid = lay.station_vert_ids[si];
    if (sid >= 0 && old_to_new[static_cast<size_t>(sid)] >= 0) {
      const size_t nid = static_cast<size_t>(old_to_new[static_cast<size_t>(sid)]);
      out.y[nid] = stations[si].first;
      out.z[nid] = stations[si].second;
    }
  }
  out.rho.assign(out.y.size(), 1.0e12);

  std::vector<char> is_earth_v(out.y.size(), 0);
  size_t n_earth_t = 0, n_air_t = 0;
  double min_ang_all = 180.0;
  for (size_t t = 0; t < clean_tris.size(); ++t) {
    const auto& tr = clean_tris[t];
    if (!tr.alive) continue;
    int a = old_to_new[static_cast<size_t>(tr.v[0])];
    int b = old_to_new[static_cast<size_t>(tr.v[1])];
    int c = old_to_new[static_cast<size_t>(tr.v[2])];
    const double det = (out.y[b] - out.y[a]) * (out.z[c] - out.z[a]) -
                       (out.z[b] - out.z[a]) * (out.y[c] - out.y[a]);
    if (!(std::abs(det) >= 1e-12) || !std::isfinite(det)) {
      throw std::runtime_error("Auto-L0 mesh generator produced degenerate triangle");
    }
    if (det < 0.0) std::swap(b, c);
    const int attr = tri_attr[t];
    out.tri.push_back(a);
    out.tri.push_back(b);
    out.tri.push_back(c);
    out.attr.push_back(attr);
    if (attr == 1) {
      out.rho[static_cast<size_t>(a)] = rho0;
      out.rho[static_cast<size_t>(b)] = rho0;
      out.rho[static_cast<size_t>(c)] = rho0;
      is_earth_v[static_cast<size_t>(a)] = 1;
      is_earth_v[static_cast<size_t>(b)] = 1;
      is_earth_v[static_cast<size_t>(c)] = 1;
      ++n_earth_t;
    } else {
      ++n_air_t;
    }
    min_ang_all = std::min(min_ang_all, tri_min_angle_deg(
        Pt{out.y[a], out.z[a], false},
        Pt{out.y[b], out.z[b], false},
        Pt{out.y[c], out.z[c], false}));
  }

  if (n_earth_t == 0 || n_air_t == 0) {
    throw std::runtime_error("Auto-L0 mesh generator produced empty earth or air region");
  }
  out.station.clear();
  out.station.reserve(lay.station_vert_ids.size());
  for (int sid : lay.station_vert_ids) {
    const int nid = (sid >= 0) ? old_to_new[static_cast<size_t>(sid)] : -1;
    if (nid < 0) throw std::runtime_error("Auto-L0 mesh generator lost a station vertex");
    out.station.push_back(nid);
    out.rho[static_cast<size_t>(nid)] = rho0;
    is_earth_v[static_cast<size_t>(nid)] = 1;
  }

  if (stats) {
    size_t n_e = 0, n_a = 0;
    for (char flag : is_earth_v) {
      if (flag) ++n_e;
      else ++n_a;
    }
    std::vector<double> sorted_lens = lay.core_seg_lens;
    std::sort(sorted_lens.begin(), sorted_lens.end());
    stats->n_earth_verts = n_e;
    stats->n_air_verts = n_a;
    stats->n_earth_tris = n_earth_t;
    stats->n_air_tris = n_air_t;
    stats->min_angle_deg = min_ang_all;
    stats->pad_m = lay.pad;
    stats->air_height_m = lay.air_h;
    stats->h_surf_m = sorted_lens.empty() ? lay.d_sta : sorted_lens[sorted_lens.size() / 2];
  }
  return out;
}

}  // namespace

ForwardMesh generate_auto_l0_mesh(
    const std::vector<std::pair<double, double>>& stations_in,
    const std::vector<double>& freqs,
    double rho_init,
    AutoL0MeshStats* stats) {
  const std::vector<std::pair<double, double>> stations = deduplicate_stations_median(stations_in);
  const double rho0 = (rho_init > 0.0 && std::isfinite(rho_init)) ? rho_init : 100.0;

  AutoL0SeedLayout lay = build_auto_l0_boundary_and_seeds(stations, freqs, rho0);
  const double mid_y = 0.5 * (lay.y_L + lay.y_R);
  const double mid_z = 0.5 * (lay.z_top + lay.z_bot);
  const double scale_norm = std::max(1.0, 0.5 * std::max(lay.y_R - lay.y_L, lay.z_bot - lay.z_top));

  std::vector<Pt> npts;
  std::vector<Tri> clean_tris;
  TriAdjacency clean_adj;
  std::unordered_set<uint64_t> surface_edge_set;
  triangulate_and_refine_auto_l0(lay, mid_y, mid_z, scale_norm, npts, clean_tris, clean_adj,
                                 surface_edge_set);

  return classify_and_assemble_forward_mesh(lay, stations, rho0, mid_y, mid_z, scale_norm,
                                            npts, clean_tris, clean_adj, surface_edge_set, stats);
}

}  // namespace inv2d
