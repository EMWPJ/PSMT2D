// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/imprint.hpp"
#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/mesh.hpp"
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <unsupported/Eigen/BVH>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
namespace inv2d {
namespace {
const char kFail[] = "model imprint failed";
const double kBary = 1e-12;
struct Pt {
  double y, z;
};
Pt sub(Pt a, Pt b) { return Pt{a.y - b.y, a.z - b.z}; }
double dot(Pt a, Pt b) { return a.y * b.y + a.z * b.z; }
double dist2(Pt a, Pt b) {
  const double dy = a.y - b.y;
  const double dz = a.z - b.z;
  return dy * dy + dz * dz;
}
using TriangleTree = Eigen::KdBVH<double, 2, int>;

TriangleTree triangle_tree(const Mesh& mesh) {
  const size_t count = mesh.tri.size() / 3;
  TriangleTree::VolumeList boxes(count);
  std::vector<int> triangles(count);
  std::iota(triangles.begin(), triangles.end(), 0);
  for (size_t t = 0; t < count; ++t) {
    auto& box = boxes[t];
    for (int k = 0; k < 3; ++k) {
      const int i = mesh.tri[3*t+k];
      box.extend(Eigen::Vector2d(mesh.y[i], mesh.z[i]));
    }
    // PS micro-triangle point location accepts barycentric coordinates down to -1e-8.
    const Eigen::Vector2d pad = 4e-8 * box.sizes();
    box.min() -= pad;
    box.max() += pad;
  }
  return TriangleTree(triangles.begin(), triangles.end(), boxes.begin(), boxes.end());
}

struct FieldAtPoint {
  const Field& field;
  Eigen::Vector2d point;
  int first;
  double value;
  bool intersectVolume(const TriangleTree::Volume& box) const { return box.contains(point); }
  bool intersectObject(int t) {
    double v = 0.0;
    if (t < first && field.value_in_triangle(t, point.x(), point.y(), v)) {
      first = t;
      value = v;
    }
    // On shared edges hitting two triangles, pick the lower triangle index deterministically.
    return false;
  }
};
void segment_closest(Pt p, Pt a, Pt b, Pt& q) {
  const Pt ab = sub(b, a);
  const double len2 = dot(ab, ab);
  if (!(len2 > 0.0)) {
    q = a;
    return;
  }
  double t = dot(sub(p, a), ab) / len2;
  if (t < 0.0) t = 0.0;
  else if (t > 1.0) t = 1.0;
  q = Pt{a.y + t * ab.y, a.z + t * ab.z};
}
void triangle_closest(const Mesh& mesh, int tri, double y, double z, Pt& closest, double& d2) {
  const int i0 = mesh.tri[static_cast<size_t>(3 * tri)];
  const int i1 = mesh.tri[static_cast<size_t>(3 * tri + 1)];
  const int i2 = mesh.tri[static_cast<size_t>(3 * tri + 2)];
  const Pt v0{mesh.y[static_cast<size_t>(i0)], mesh.z[static_cast<size_t>(i0)]};
  const Pt v1{mesh.y[static_cast<size_t>(i1)], mesh.z[static_cast<size_t>(i1)]};
  const Pt v2{mesh.y[static_cast<size_t>(i2)], mesh.z[static_cast<size_t>(i2)]};
  const Pt p{y, z};
  const Pt v0v2 = sub(v2, v0);
  const Pt v0v1 = sub(v1, v0);
  const Pt v0p = sub(p, v0);
  const double dot00 = dot(v0v2, v0v2);
  const double dot01 = dot(v0v2, v0v1);
  const double dot02 = dot(v0v2, v0p);
  const double dot11 = dot(v0v1, v0v1);
  const double dot12 = dot(v0v1, v0p);
  const double denom = dot00 * dot11 - dot01 * dot01;
  if (denom > 0.0) {
    const double inv = 1.0 / denom;
    const double u = (dot11 * dot02 - dot01 * dot12) * inv;
    const double v = (dot00 * dot12 - dot01 * dot02) * inv;
    const double w = 1.0 - u - v;
    if (u >= -kBary && v >= -kBary && w >= -kBary) {
      closest = p;
      d2 = 0.0;
      return;
    }
  }
  Pt q;
  double best = std::numeric_limits<double>::infinity();
  Pt bestq = v0;
  segment_closest(p, v0, v1, q);
  const double d01 = dist2(p, q);
  if (d01 < best) {
    best = d01;
    bestq = q;
  }
  segment_closest(p, v1, v2, q);
  const double d12 = dist2(p, q);
  if (d12 < best) {
    best = d12;
    bestq = q;
  }
  segment_closest(p, v2, v0, q);
  const double d20 = dist2(p, q);
  if (d20 < best) {
    best = d20;
    bestq = q;
  }
  closest = bestq;
  d2 = best;
}
struct PullAtPoint {
  const Mesh& mesh;
  Eigen::Vector2d point;
  int first;
  bool intersectVolume(const TriangleTree::Volume& box) const { return box.contains(point); }
  bool intersectObject(int t) {
    if (t >= first) return false;
    Pt cp;
    double d2 = 0.0;
    triangle_closest(mesh, t, point.x(), point.y(), cp, d2);
    if (d2 == 0.0) first = t;
    return false;
  }
};
bool build_earth(const ForwardMesh& mesh, Mesh& earth, std::vector<int>& full) {
  full.clear();
  earth.y.clear();
  earth.z.clear();
  earth.tri.clear();
  if (mesh.y.size() != mesh.z.size() || mesh.y.size() != mesh.rho.size() || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3) {
    return false;
  }
  const int n = static_cast<int>(mesh.y.size());
  std::vector<int> used(static_cast<size_t>(n), 0), remap(static_cast<size_t>(n), -1);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) used[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
  }
  for (int i = 0; i < n; ++i) {
    if (!used[static_cast<size_t>(i)]) continue;
    remap[static_cast<size_t>(i)] = static_cast<int>(full.size());
    full.push_back(i);
  }
  const int ne = static_cast<int>(full.size());
  if (ne < 3) return false;
  earth.y.resize(static_cast<size_t>(ne));
  earth.z.resize(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    earth.y[static_cast<size_t>(i)] = mesh.y[static_cast<size_t>(full[static_cast<size_t>(i)])];
    earth.z[static_cast<size_t>(i)] = mesh.z[static_cast<size_t>(full[static_cast<size_t>(i)])];
  }
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])]);
    }
  }
  return true;
}
void mark_earth(const ForwardMesh& mesh, std::vector<int>& flag) {
  const int n = static_cast<int>(mesh.y.size());
  flag.assign(static_cast<size_t>(n), 0);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) flag[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
  }
}
// Nodes on shared edges use the edge-endpoint range; source vertices use their exact value,
// ensuring consistent bounds across both incident parent triangles.
double bound_at_source(const Mesh& mesh, const std::vector<double>& m, int tri,
                       Pt p, double value) {
  const int* id = &mesh.tri[3 * tri];
  const Pt a{mesh.y[id[0]], mesh.z[id[0]]};
  const Pt b{mesh.y[id[1]], mesh.z[id[1]]};
  const Pt c{mesh.y[id[2]], mesh.z[id[2]]};
  const Pt ba = sub(b, a), ca = sub(c, a), pa = sub(p, a);
  const double det = ba.y * ca.z - ba.z * ca.y;
  const double u = (pa.y * ca.z - pa.z * ca.y) / det;
  const double v = (ba.y * pa.z - ba.z * pa.y) / det;
  const double weights[] = {1.0 - u - v, u, v};
  double lo = std::numeric_limits<double>::infinity();
  double hi = -lo;
  for (int k = 0; k < 3; ++k) {
    if (weights[k] <= kBary) continue;
    lo = std::min(lo, m[id[k]]);
    hi = std::max(hi, m[id[k]]);
  }
  return std::min(std::max(value, lo), hi);
}

}
bool lowpass_log10(ForwardMesh& mesh, double rho_min, double rho_max, std::string& error) {
  error.clear();
  Mesh earth;
  std::vector<int> full;
  if (!build_earth(mesh, earth, full)) {
    error = "low-pass filter failed";
    return false;
  }
  const int ne = static_cast<int>(full.size());
  const int ntri = static_cast<int>(earth.tri.size() / 3);
  std::vector<double> m(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const double rho = mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
    if (!(rho > 0.0) || !std::isfinite(rho)) {
      error = "low-pass filter failed";
      return false;
    }
    m[static_cast<size_t>(i)] = std::log10(rho);
  }
  std::vector<double> edges;
  edges.reserve(static_cast<size_t>(ntri * 3));
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {earth.tri[static_cast<size_t>(3 * t)], earth.tri[static_cast<size_t>(3 * t + 1)],
                       earth.tri[static_cast<size_t>(3 * t + 2)]};
    for (int e = 0; e < 3; ++e) {
      const int a = id[e];
      const int b = id[(e + 1) % 3];
      const double dy = earth.y[static_cast<size_t>(a)] - earth.y[static_cast<size_t>(b)];
      const double dz = earth.z[static_cast<size_t>(a)] - earth.z[static_cast<size_t>(b)];
      const double len = std::sqrt(dy * dy + dz * dz);
      if (len > 0.0) edges.push_back(len);
    }
  }
  if (edges.empty()) {
    error = "low-pass filter failed";
    return false;
  }
  std::sort(edges.begin(), edges.end());
  const double h = edges[edges.size() / 2];
  const double alpha = h * h;
  std::vector<Eigen::Triplet<double>> trip;
  trip.reserve(static_cast<size_t>(ntri) * 9);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(ne);
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {earth.tri[static_cast<size_t>(3 * t)], earth.tri[static_cast<size_t>(3 * t + 1)],
                       earth.tri[static_cast<size_t>(3 * t + 2)]};
    const double y0 = earth.y[static_cast<size_t>(id[0])];
    const double z0 = earth.z[static_cast<size_t>(id[0])];
    const double y1 = earth.y[static_cast<size_t>(id[1])];
    const double z1 = earth.z[static_cast<size_t>(id[1])];
    const double y2 = earth.y[static_cast<size_t>(id[2])];
    const double z2 = earth.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0) || !(std::abs(twice) > 0.0)) continue;
    const double gy[3] = {(z1 - z2) / twice, (z2 - z0) / twice, (z0 - z1) / twice};
    const double gz[3] = {(y2 - y1) / twice, (y0 - y2) / twice, (y1 - y0) / twice};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double mass = (i == j) ? area / 6.0 : area / 12.0;
        const double stiff = area * (gy[i] * gy[j] + gz[i] * gz[j]);
        trip.emplace_back(id[i], id[j], mass + alpha * stiff);
        rhs[id[i]] += mass * m[static_cast<size_t>(id[j])];
      }
    }
  }
  Eigen::SparseMatrix<double> A(ne, ne);
  A.setFromTriplets(trip.begin(), trip.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
  solver.compute(A);
  if (solver.info() != Eigen::Success) {
    error = "low-pass filter failed";
    return false;
  }
  const Eigen::VectorXd s = solver.solve(rhs);
  if (solver.info() != Eigen::Success) {
    error = "low-pass filter failed";
    return false;
  }
  const double rho_lo = rho_min * (1.0 + 1e-9);
  const double rho_hi = rho_max / (1.0 + 1e-9);
  for (int i = 0; i < ne; ++i) {
    if (!std::isfinite(s[i])) {
      error = "low-pass filter failed";
      return false;
    }
    double rho = std::pow(10.0, s[i]);
    if (rho < rho_lo) rho = rho_lo;
    if (rho > rho_hi) rho = rho_hi;
    mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])] = rho;
  }
  return true;
}

bool imprint_log10(const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max, std::string& error) {
  return imprint_log10(src, dst, rho_min, rho_max, error, false);
}

bool imprint_log10(const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max,
                   std::string& error, bool bounded_ps) {
  error.clear();
  Mesh earth;
  std::vector<int> full;
  if (!build_earth(src, earth, full)) {
    error = kFail;
    return false;
  }
  const int ne = static_cast<int>(full.size());
  std::vector<double> m(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const double rho = src.rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
    if (!(rho > 0.0) || !std::isfinite(rho)) {
      error = kFail;
      return false;
    }
    const double lv = std::log10(rho);
    if (!std::isfinite(lv)) {
      error = kFail;
      return false;
    }
    m[static_cast<size_t>(i)] = lv;
  }
  std::vector<double> gy, gz;
  std::unique_ptr<Field> field;
  try {
    vertex_gradients(earth, m, gy, gz);
    field.reset(new Field(earth, m, gy, gz));
  } catch (...) {
    error = kFail;
    return false;
  }
  if (dst.y.size() != dst.z.size() || dst.y.size() != dst.rho.size() || dst.tri.size() % 3 != 0 ||
      dst.attr.size() != dst.tri.size() / 3) {
    error = kFail;
    return false;
  }
  std::vector<int> earth_node;
  mark_earth(dst, earth_node);
  std::vector<double> new_rho = dst.rho;
  const double rho_lo = rho_min * (1.0 + 1e-9);
  const double rho_hi = rho_max / (1.0 + 1e-9);
  const int ntri = static_cast<int>(earth.tri.size() / 3);
  const TriangleTree tree = triangle_tree(earth);
  for (size_t i = 0; i < dst.y.size(); ++i) {
    if (!earth_node[i]) continue;
    const double y = dst.y[i];
    const double z = dst.z[i];
    FieldAtPoint query{*field, Eigen::Vector2d(y, z), ntri, 0.0};
    Eigen::BVIntersect(tree, query);
    double value = query.value;
    Pt sample{y, z};
    int parent = query.first;
    if (parent == ntri) {
      int best_tri = -1;
      double best_d2 = std::numeric_limits<double>::infinity();
      Pt best_pt{0, 0};
      for (int t = 0; t < ntri; ++t) {
        Pt cp;
        double d2 = 0.0;
        triangle_closest(earth, t, y, z, cp, d2);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = t;
          best_pt = cp;
        }
      }
      parent = best_tri;
      sample = best_pt;
      if (best_tri < 0 || !field->value_in_triangle(best_tri, best_pt.y, best_pt.z, value)) {
        error = kFail;
        return false;
      }
    }
    if (bounded_ps) value = bound_at_source(earth, m, parent, sample, value);
    const double rho = std::pow(10.0, value);
    if (!std::isfinite(rho)) {
      error = kFail;
      return false;
    }
    double out = rho;
    if (out < rho_lo) out = rho_lo;
    else if (out > rho_hi) out = rho_hi;
    new_rho[i] = out;
  }
  dst.rho = new_rho;
  return true;
}

bool prepare_log10_pull(const ForwardMesh& src, const ForwardMesh& dst, Log10Pull& pull, std::string& error) {
  error.clear();
  pull = Log10Pull();
  if (!build_earth(src, pull.src_earth, pull.src_full)) {
    error = "prolongation failed";
    return false;
  }
  if (dst.y.size() != dst.z.size() || dst.y.size() != dst.rho.size() || dst.tri.size() % 3 != 0 ||
      dst.attr.size() != dst.tri.size() / 3) {
    error = "prolongation failed";
    return false;
  }
  try {
    gradient_jacobian(pull.src_earth, pull.jac);
  } catch (...) {
    error = "prolongation failed";
    return false;
  }
  std::vector<int> earth_node;
  mark_earth(dst, earth_node);
  const int ntri = static_cast<int>(pull.src_earth.tri.size() / 3);
  const TriangleTree tree = triangle_tree(pull.src_earth);
  for (size_t i = 0; i < dst.y.size(); ++i) {
    if (!earth_node[i]) continue;
    PullAtPoint query{pull.src_earth, Eigen::Vector2d(dst.y[i], dst.z[i]), ntri};
    Eigen::BVIntersect(tree, query);
    int best_tri = -1;
    Pt best_pt{dst.y[i], dst.z[i]};
    if (query.first < ntri) {
      best_tri = query.first;
    } else {
      double best_d2 = std::numeric_limits<double>::infinity();
      for (int t = 0; t < ntri; ++t) {
        Pt cp;
        double d2 = 0.0;
        triangle_closest(pull.src_earth, t, dst.y[i], dst.z[i], cp, d2);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = t;
          best_pt = cp;
          if (best_d2 == 0.0) break;
        }
      }
    }
    if (best_tri < 0) {
      error = "prolongation failed";
      return false;
    }
    Log10Pull::Hit hit;
    hit.node = static_cast<int>(i);
    hit.tri = best_tri;
    hit.y = best_pt.y;
    hit.z = best_pt.z;
    pull.hits.push_back(hit);
  }
  if (pull.hits.empty()) {
    error = "prolongation failed";
    return false;
  }
  return true;
}

bool apply_log10_pull(const Log10Pull& pull, const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max,
                      std::vector<char>& clipped, std::string& error) {
  error.clear();
  const int ne = static_cast<int>(pull.src_full.size());
  if (ne < 3 || static_cast<int>(src.rho.size()) < ne) {
    error = "prolongation failed";
    return false;
  }
  std::vector<double> m(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const double rho = src.rho[static_cast<size_t>(pull.src_full[static_cast<size_t>(i)])];
    if (!(rho > 0.0) || !std::isfinite(rho)) {
      error = "prolongation failed";
      return false;
    }
    m[static_cast<size_t>(i)] = std::log10(rho);
  }
  std::vector<double> gy, gz;
  std::unique_ptr<Field> field;
  try {
    vertex_gradients(pull.src_earth, m, gy, gz);
    field.reset(new Field(pull.src_earth, m, gy, gz));
  } catch (...) {
    error = "prolongation failed";
    return false;
  }
  if (dst.rho.size() != dst.y.size()) {
    error = "prolongation failed";
    return false;
  }
  clipped.assign(dst.rho.size(), 0);
  const double rho_lo = rho_min * (1.0 + 1e-9);
  const double rho_hi = rho_max / (1.0 + 1e-9);
  for (size_t h = 0; h < pull.hits.size(); ++h) {
    const Log10Pull::Hit& hit = pull.hits[h];
    double value = 0.0;
    if (!field->value_in_triangle(hit.tri, hit.y, hit.z, value)) {
      error = "prolongation failed";
      return false;
    }
    const double rho = std::pow(10.0, value);
    if (!std::isfinite(rho)) {
      error = "prolongation failed";
      return false;
    }
    double out = rho;
    if (out < rho_lo) {
      out = rho_lo;
      clipped[static_cast<size_t>(hit.node)] = 1;
    } else if (out > rho_hi) {
      out = rho_hi;
      clipped[static_cast<size_t>(hit.node)] = 1;
    }
    dst.rho[static_cast<size_t>(hit.node)] = out;
  }
  return true;
}

bool adjoint_log10_pull(const Log10Pull& pull, const std::vector<double>& m_src, const std::vector<double>& w_dst,
                        const std::vector<char>& clipped, std::vector<double>& w_src, std::string& error) {
  error.clear();
  if (m_src.size() != pull.src_full.size() || w_dst.size() != clipped.size() || pull.jac.size() != m_src.size()) {
    error = "prolongation failed";
    return false;
  }
  std::vector<double> gy, gz;
  std::unique_ptr<Field> field;
  try {
    vertex_gradients(pull.src_earth, m_src, gy, gz);
    field.reset(new Field(pull.src_earth, m_src, gy, gz));
    w_src.assign(m_src.size(), 0.0);
    for (size_t h = 0; h < pull.hits.size(); ++h) {
      const Log10Pull::Hit& hit = pull.hits[h];
      if (hit.node < 0 || hit.node >= static_cast<int>(w_dst.size())) {
        error = "prolongation failed";
        return false;
      }
      if (clipped[static_cast<size_t>(hit.node)]) continue;
      if (!field->add_value_deriv(hit.tri, hit.y, hit.z, pull.jac, w_src, w_dst[static_cast<size_t>(hit.node)])) {
        error = "prolongation failed";
        return false;
      }
    }
  } catch (...) {
    error = "prolongation failed";
    return false;
  }
  return true;
}
}
