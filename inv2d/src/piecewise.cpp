// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/piecewise.hpp"
#include "inv2d/meshio.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
namespace inv2d {
namespace {
double sci_round(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.10e", v);
  return std::strtod(buf, nullptr);
}
double signed_area(double y0, double z0, double y1, double z1, double y2, double z2) {
  return 0.5 * ((y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0));
}
bool barycentric(double y0, double z0, double y1, double z1, double y2, double z2, double y, double z, double& l0,
                 double& l1, double& l2) {
  const double den = signed_area(y0, z0, y1, z1, y2, z2);
  if (!(std::abs(den) > 0.0)) return false;
  l0 = signed_area(y, z, y1, z1, y2, z2) / den;
  l1 = signed_area(y0, z0, y, z, y2, z2) / den;
  l2 = signed_area(y0, z0, y1, z1, y, z) / den;
  return true;
}
double phi_at(double l0, double l1, double l2, double p0, double p1, double p2) {
  return l0 * p0 + l1 * p1 + l2 * p2;
}
bool nearly_zero(double p, double scale) { return std::abs(p) <= 1e-12 * std::max(1.0, scale); }
bool read_numbers(const std::string& path, std::vector<double>& values, std::string& error) {
  std::ifstream in(path);
  if (!in) {
    error = "failed to open table file";
    return false;
  }
  values.clear();
  double v = 0;
  while (in >> v) values.push_back(v);
  if (values.empty()) {
    error = "empty table";
    return false;
  }
  return true;
}
}
bool fit_level_line(double y0, double z0, double p0, double y1, double z1, double p1, double y2, double z2, double p2,
                    double& a, double& b, double& c) {
  const double area2 = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
  if (!(std::abs(area2) > 0.0)) return false;
  const double d0dy = (z1 - z2) / area2;
  const double d0dz = (y2 - y1) / area2;
  const double d1dy = (z2 - z0) / area2;
  const double d1dz = (y0 - y2) / area2;
  const double d2dy = (z0 - z1) / area2;
  const double d2dz = (y1 - y0) / area2;
  a = p0 * d0dy + p1 * d1dy + p2 * d2dy;
  b = p0 * d0dz + p1 * d1dz + p2 * d2dz;
  c = p0 - a * y0 - b * z0;
  return true;
}
bool level_zero_on_edge(double y0, double z0, double p0, double y1, double z1, double p1, double& y, double& z) {
  if (!(p0 * p1 < 0.0)) return false;
  const double t = p0 / (p0 - p1);
  y = y0 + t * (y1 - y0);
  z = z0 + t * (z1 - z0);
  return true;
}
bool level_segments(const ForwardMesh& mesh, const double* phi, int nlevel, std::vector<LevelSegment>& segments,
                    std::string& error) {
  segments.clear();
  if (phi == nullptr || (nlevel != 1 && nlevel != 2)) {
    error = "number of level sets must be 1 or 2";
    return false;
  }
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  if (mesh.tri.size() != static_cast<size_t>(ntri) * 3) {
    error = "mesh size mismatch";
    return false;
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= nnode) {
        error = "triangle node index out of bounds";
        return false;
      }
    }
    const double yv[3] = {sci_round(mesh.y[static_cast<size_t>(id[0])]), sci_round(mesh.y[static_cast<size_t>(id[1])]),
                          sci_round(mesh.y[static_cast<size_t>(id[2])])};
    const double zv[3] = {sci_round(mesh.z[static_cast<size_t>(id[0])]), sci_round(mesh.z[static_cast<size_t>(id[1])]),
                          sci_round(mesh.z[static_cast<size_t>(id[2])])};
    for (int level = 0; level < nlevel; ++level) {
      const double* row = phi + static_cast<size_t>(level) * static_cast<size_t>(nnode);
      const double pv[3] = {row[id[0]], row[id[1]], row[id[2]]};
      const double scale = std::max(std::max(std::abs(pv[0]), std::abs(pv[1])), std::abs(pv[2]));
      double cy[4], cz[4];
      int nc = 0;
      const int edge[3][2] = {{0, 1}, {1, 2}, {2, 0}};
      for (int e = 0; e < 3; ++e) {
        const int i = edge[e][0];
        const int j = edge[e][1];
        const bool zi = nearly_zero(pv[i], scale);
        const bool zj = nearly_zero(pv[j], scale);
        if (zi && zj) continue;
        if (zi) {
          cy[nc] = yv[i];
          cz[nc] = zv[i];
          ++nc;
        } else if (zj) {
          cy[nc] = yv[j];
          cz[nc] = zv[j];
          ++nc;
        } else if (pv[i] * pv[j] < 0.0) {
          double y = 0, z = 0;
          if (!level_zero_on_edge(yv[i], zv[i], pv[i], yv[j], zv[j], pv[j], y, z)) continue;
          cy[nc] = y;
          cz[nc] = z;
          ++nc;
        }
      }
      double uy[2], uz[2];
      int nu = 0;
      for (int i = 0; i < nc; ++i) {
        bool seen = false;
        for (int j = 0; j < nu; ++j) {
          const double dy = cy[i] - uy[j];
          const double dz = cz[i] - uz[j];
          if (dy * dy + dz * dz <= 1e-16 * (scale * scale + 1.0)) seen = true;
        }
        if (seen || nu == 2) continue;
        uy[nu] = cy[i];
        uz[nu] = cz[i];
        ++nu;
      }
      if (nu != 2) continue;
      double a = 0, b = 0, c = 0;
      if (!fit_level_line(yv[0], zv[0], pv[0], yv[1], zv[1], pv[1], yv[2], zv[2], pv[2], a, b, c)) continue;
      if (!(std::hypot(a, b) > 0.0)) continue;
      struct Span {
        double y0, z0, y1, z1;
        int extra;
      };
      std::vector<Span> spans(1);
      spans[0] = {uy[0], uz[0], uy[1], uz[1], 0};
      for (int other = 0; other < nlevel; ++other) {
        if (other == level) continue;
        const double* orow = phi + static_cast<size_t>(other) * static_cast<size_t>(nnode);
        const double op[3] = {orow[id[0]], orow[id[1]], orow[id[2]]};
        std::vector<Span> next;
        for (size_t s = 0; s < spans.size(); ++s) {
          double l0a, l1a, l2a, l0b, l1b, l2b;
          if (!barycentric(yv[0], zv[0], yv[1], zv[1], yv[2], zv[2], spans[s].y0, spans[s].z0, l0a, l1a, l2a) ||
              !barycentric(yv[0], zv[0], yv[1], zv[1], yv[2], zv[2], spans[s].y1, spans[s].z1, l0b, l1b, l2b)) {
            error = "interface point outside triangle";
            return false;
          }
          const double pa = phi_at(l0a, l1a, l2a, op[0], op[1], op[2]);
          const double pb = phi_at(l0b, l1b, l2b, op[0], op[1], op[2]);
          const int bit = 1 << other;
          if (pa * pb < 0.0) {
            double y = 0, z = 0;
            if (!level_zero_on_edge(spans[s].y0, spans[s].z0, pa, spans[s].y1, spans[s].z1, pb, y, z)) continue;
            const int left = pa >= 0.0 ? bit : 0;
            const int right = pb >= 0.0 ? bit : 0;
            next.push_back({spans[s].y0, spans[s].z0, y, z, spans[s].extra | left});
            next.push_back({y, z, spans[s].y1, spans[s].z1, spans[s].extra | right});
          } else {
            const int bit_on = (0.5 * (pa + pb) >= 0.0) ? bit : 0;
            next.push_back({spans[s].y0, spans[s].z0, spans[s].y1, spans[s].z1, spans[s].extra | bit_on});
          }
        }
        spans.swap(next);
      }
      const int self = 1 << level;
      for (size_t s = 0; s < spans.size(); ++s) {
        const double dy = spans[s].y1 - spans[s].y0;
        const double dz = spans[s].z1 - spans[s].z0;
        if (!(dy * dy + dz * dz > 0.0)) continue;
        LevelSegment seg;
        seg.tri = t;
        seg.level = level;
        seg.phase_pos = spans[s].extra | self;
        seg.phase_neg = spans[s].extra;
        seg.y0 = spans[s].y0;
        seg.z0 = spans[s].z0;
        seg.y1 = spans[s].y1;
        seg.z1 = spans[s].z1;
        seg.gy = a;
        seg.gz = b;
        seg.node[0] = id[0];
        seg.node[1] = id[1];
        seg.node[2] = id[2];
        segments.push_back(seg);
      }
    }
  }
  return true;
}
bool level_interface_gauss(const ForwardMesh& mesh, const std::vector<LevelSegment>& segments,
                           std::vector<LevelGauss>& gauss, std::string& error) {
  gauss.clear();
  const double xi[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const double w[4] = {0.34785484513745385, 0.6521451548625461, 0.6521451548625461, 0.34785484513745385};
  for (size_t s = 0; s < segments.size(); ++s) {
    const LevelSegment& seg = segments[s];
    if (seg.tri < 0 || seg.tri >= static_cast<int>(mesh.attr.size())) {
      error = "interface triangle index out of bounds";
      return false;
    }
    const int id0 = mesh.tri[static_cast<size_t>(3 * seg.tri)];
    const int id1 = mesh.tri[static_cast<size_t>(3 * seg.tri + 1)];
    const int id2 = mesh.tri[static_cast<size_t>(3 * seg.tri + 2)];
    const double y0 = sci_round(mesh.y[static_cast<size_t>(id0)]);
    const double z0 = sci_round(mesh.z[static_cast<size_t>(id0)]);
    const double y1 = sci_round(mesh.y[static_cast<size_t>(id1)]);
    const double z1 = sci_round(mesh.z[static_cast<size_t>(id1)]);
    const double y2 = sci_round(mesh.y[static_cast<size_t>(id2)]);
    const double z2 = sci_round(mesh.z[static_cast<size_t>(id2)]);
    const double length = std::hypot(seg.y1 - seg.y0, seg.z1 - seg.z0);
    for (int q = 0; q < 4; ++q) {
      LevelGauss g;
      g.tri = seg.tri;
      g.level = seg.level;
      g.phase_pos = seg.phase_pos;
      g.phase_neg = seg.phase_neg;
      g.y = 0.5 * (seg.y0 + seg.y1) + 0.5 * xi[q] * (seg.y1 - seg.y0);
      g.z = 0.5 * (seg.z0 + seg.z1) + 0.5 * xi[q] * (seg.z1 - seg.z0);
      g.ds = 0.5 * length * w[q];
      g.gy = seg.gy;
      g.gz = seg.gz;
      if (!barycentric(y0, z0, y1, z1, y2, z2, g.y, g.z, g.l0, g.l1, g.l2)) {
        error = "interface point outside triangle";
        return false;
      }
      g.node[0] = id0;
      g.node[1] = id1;
      g.node[2] = id2;
      gauss.push_back(g);
    }
  }
  return true;
}
void accumulate_level_shape(const std::vector<LevelGauss>& gauss, const double* g_te, const double* g_tm,
                            const double* sigma_phase, int nphase, int nnode, std::vector<double>& dphi) {
  if (dphi.size() != static_cast<size_t>(nnode) && dphi.size() != static_cast<size_t>(2 * nnode)) return;
  const int nlevel = dphi.size() == static_cast<size_t>(nnode) ? 1 : 2;
  for (size_t s = 0; s < gauss.size(); ++s) {
    const LevelGauss& g = gauss[s];
    if (g.level < 0 || g.level >= nlevel) continue;
    if (g.phase_pos < 0 || g.phase_neg < 0 || g.phase_pos >= nphase || g.phase_neg >= nphase) continue;
    const double grad = std::hypot(g.gy, g.gz);
    if (!(grad > 0.0)) continue;
    const double sp = sigma_phase[g.phase_pos];
    const double sn = sigma_phase[g.phase_neg];
    if (!(sp > 0.0) || !(sn > 0.0)) continue;
    const double jump_te = (sp - sn) * (g_te != nullptr ? g_te[s] : 0.0);
    const double jump_tm = (g_tm != nullptr ? g_tm[s] : 0.0) * (sp - sn) / (sp * sn);
    const double dens = (jump_te + jump_tm) / grad * g.ds;
    const double bary[3] = {g.l0, g.l1, g.l2};
    for (int k = 0; k < 3; ++k) {
      const int node = g.node[k];
      if (node < 0 || node >= nnode) continue;
      dphi[static_cast<size_t>(g.level) * static_cast<size_t>(nnode) + static_cast<size_t>(node)] += dens * bary[k];
    }
  }
}
bool inherit_log10(const ForwardMesh& parent, const std::vector<double>& parent_m, const ForwardMesh& child,
                   std::vector<double>& child_m, std::string& error) {
  const int np = static_cast<int>(parent.attr.size());
  const int nc = static_cast<int>(child.attr.size());
  if (static_cast<int>(parent_m.size()) != np || parent.tri.size() != static_cast<size_t>(np) * 3 ||
      child.tri.size() != static_cast<size_t>(nc) * 3) {
    error = "parent/child mesh and resistivity mismatch";
    return false;
  }
  child_m.assign(static_cast<size_t>(nc), 0.0);
  for (int t = 0; t < nc; ++t) {
    if (child.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {child.tri[static_cast<size_t>(3 * t)], child.tri[static_cast<size_t>(3 * t + 1)],
                       child.tri[static_cast<size_t>(3 * t + 2)]};
    double cy = 0, cz = 0;
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= static_cast<int>(child.y.size())) {
        error = "child triangle node out of bounds";
        return false;
      }
      cy += child.y[static_cast<size_t>(id[k])];
      cz += child.z[static_cast<size_t>(id[k])];
    }
    cy /= 3.0;
    cz /= 3.0;
    int found = -1;
    for (int p = 0; p < np; ++p) {
      if (parent.attr[static_cast<size_t>(p)] < 0) continue;
      const int pid[3] = {parent.tri[static_cast<size_t>(3 * p)], parent.tri[static_cast<size_t>(3 * p + 1)],
                          parent.tri[static_cast<size_t>(3 * p + 2)]};
      double l0, l1, l2;
      if (!barycentric(parent.y[static_cast<size_t>(pid[0])], parent.z[static_cast<size_t>(pid[0])],
                       parent.y[static_cast<size_t>(pid[1])], parent.z[static_cast<size_t>(pid[1])],
                       parent.y[static_cast<size_t>(pid[2])], parent.z[static_cast<size_t>(pid[2])], cy, cz, l0, l1,
                       l2))
        continue;
      if (l0 >= -1e-8 && l1 >= -1e-8 && l2 >= -1e-8) {
        found = p;
        break;
      }
    }
    if (found < 0) {
      error = "child triangle centroid outside parent mesh";
      return false;
    }
    child_m[static_cast<size_t>(t)] = parent_m[static_cast<size_t>(found)];
  }
  return true;
}
bool refine_inherited(const ForwardMesh& src, const std::vector<double>& src_m, ForwardMesh& dst,
                      std::vector<double>& dst_m, std::string& error) {
  const int ntri = static_cast<int>(src.attr.size());
  if (static_cast<int>(src_m.size()) != ntri || src.tri.size() != static_cast<size_t>(ntri) * 3) {
    error = "refined mesh and resistivity mismatch";
    return false;
  }
  dst = ForwardMesh();
  dst.y = src.y;
  dst.z = src.z;
  dst.rho = src.rho;
  dst.station = src.station;
  std::map<std::pair<int, int>, int> mid;
  auto midpoint = [&](int a, int b) {
    if (a > b) std::swap(a, b);
    const std::pair<int, int> key(a, b);
    const std::map<std::pair<int, int>, int>::const_iterator it = mid.find(key);
    if (it != mid.end()) return it->second;
    const int id = static_cast<int>(dst.y.size());
    dst.y.push_back(0.5 * (src.y[static_cast<size_t>(a)] + src.y[static_cast<size_t>(b)]));
    dst.z.push_back(0.5 * (src.z[static_cast<size_t>(a)] + src.z[static_cast<size_t>(b)]));
    dst.rho.push_back(0.5 * (src.rho[static_cast<size_t>(a)] + src.rho[static_cast<size_t>(b)]));
    mid[key] = id;
    return id;
  };
  dst_m.clear();
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {src.tri[static_cast<size_t>(3 * t)], src.tri[static_cast<size_t>(3 * t + 1)],
                       src.tri[static_cast<size_t>(3 * t + 2)]};
    const int m01 = midpoint(id[0], id[1]);
    const int m12 = midpoint(id[1], id[2]);
    const int m20 = midpoint(id[2], id[0]);
    const int child[4][3] = {{id[0], m01, m20}, {id[1], m12, m01}, {id[2], m20, m12}, {m01, m12, m20}};
    for (int c = 0; c < 4; ++c) {
      dst.tri.push_back(child[c][0]);
      dst.tri.push_back(child[c][1]);
      dst.tri.push_back(child[c][2]);
      dst.attr.push_back(src.attr[static_cast<size_t>(t)]);
      dst_m.push_back(src.attr[static_cast<size_t>(t)] < 0 ? 0.0 : src_m[static_cast<size_t>(t)]);
    }
  }
  return true;
}
void piecewise_jump(const ForwardMesh& mesh, const std::vector<double>& m, double length_m, double& phi_m,
                    std::vector<double>& grad, std::vector<double>* diag) {
  const int ntri = static_cast<int>(mesh.attr.size());
  phi_m = 0;
  grad.assign(static_cast<size_t>(ntri), 0.0);
  if (diag != nullptr) diag->assign(static_cast<size_t>(ntri), 0.0);
  if (static_cast<int>(m.size()) != ntri || !(length_m > 0.0)) return;
  std::map<std::pair<int, int>, std::vector<int>> edges;
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int e = 0; e < 3; ++e) {
      int a = id[e];
      int b = id[(e + 1) % 3];
      if (a > b) std::swap(a, b);
      edges[std::make_pair(a, b)].push_back(t);
    }
  }
  for (std::map<std::pair<int, int>, std::vector<int>>::const_iterator it = edges.begin(); it != edges.end(); ++it) {
    if (it->second.size() != 2) continue;
    const int i = it->second[0];
    const int j = it->second[1];
    const int a = it->first.first;
    const int b = it->first.second;
    const double len = std::hypot(mesh.y[static_cast<size_t>(a)] - mesh.y[static_cast<size_t>(b)],
                                  mesh.z[static_cast<size_t>(a)] - mesh.z[static_cast<size_t>(b)]);
    auto centroid = [&](int t, double& y, double& z) {
      y = 0;
      z = 0;
      for (int k = 0; k < 3; ++k) {
        const int id = mesh.tri[static_cast<size_t>(3 * t + k)];
        y += mesh.y[static_cast<size_t>(id)];
        z += mesh.z[static_cast<size_t>(id)];
      }
      y /= 3.0;
      z /= 3.0;
    };
    double yi, zi, yj, zj;
    centroid(i, yi, zi);
    centroid(j, yj, zj);
    double dist = std::hypot(yi - yj, zi - zj);
    if (!(dist > 1e-8 * std::max(len, 1.0))) dist = std::max(len, 1.0);
    const double w = len / dist;
    const double diff = m[static_cast<size_t>(i)] - m[static_cast<size_t>(j)];
    phi_m += w * diff * diff;
    grad[static_cast<size_t>(i)] += 2.0 * w * diff;
    grad[static_cast<size_t>(j)] -= 2.0 * w * diff;
    if (diag != nullptr) {
      (*diag)[static_cast<size_t>(i)] += 2.0 * w;
      (*diag)[static_cast<size_t>(j)] += 2.0 * w;
    }
  }
}
void piecewise_tv(const ForwardMesh& mesh, const std::vector<double>& m, double length_m, double eps, double& phi_m,
                  std::vector<double>& grad, std::vector<double>* diag) {
  const int ntri = static_cast<int>(mesh.attr.size());
  phi_m = 0;
  grad.assign(static_cast<size_t>(ntri), 0.0);
  if (diag != nullptr) diag->assign(static_cast<size_t>(ntri), 0.0);
  if (static_cast<int>(m.size()) != ntri || !(length_m > 0.0) || !(eps > 0.0)) return;
  std::map<std::pair<int, int>, std::vector<int>> edges;
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int e = 0; e < 3; ++e) {
      int a = id[e];
      int b = id[(e + 1) % 3];
      if (a > b) std::swap(a, b);
      edges[std::make_pair(a, b)].push_back(t);
    }
  }
  for (std::map<std::pair<int, int>, std::vector<int>>::const_iterator it = edges.begin(); it != edges.end(); ++it) {
    if (it->second.size() != 2) continue;
    const int i = it->second[0];
    const int j = it->second[1];
    const int a = it->first.first;
    const int b = it->first.second;
    const double len = std::hypot(mesh.y[static_cast<size_t>(a)] - mesh.y[static_cast<size_t>(b)],
                                  mesh.z[static_cast<size_t>(a)] - mesh.z[static_cast<size_t>(b)]);
    double yi = 0, zi = 0, yj = 0, zj = 0;
    for (int k = 0; k < 3; ++k) {
      const int idi = mesh.tri[static_cast<size_t>(3 * i + k)];
      const int idj = mesh.tri[static_cast<size_t>(3 * j + k)];
      yi += mesh.y[static_cast<size_t>(idi)];
      zi += mesh.z[static_cast<size_t>(idi)];
      yj += mesh.y[static_cast<size_t>(idj)];
      zj += mesh.z[static_cast<size_t>(idj)];
    }
    yi /= 3.0;
    zi /= 3.0;
    yj /= 3.0;
    zj /= 3.0;
    double dist = std::hypot(yi - yj, zi - zj);
    if (!(dist > 1e-8 * std::max(len, 1.0))) dist = std::max(len, 1.0);
    const double w = len / dist;
    const double diff = m[static_cast<size_t>(i)] - m[static_cast<size_t>(j)];
    const double s = std::sqrt(diff * diff + eps * eps);
    phi_m += w * s;
    const double g = w * diff / s;
    grad[static_cast<size_t>(i)] += g;
    grad[static_cast<size_t>(j)] -= g;
    if (diag != nullptr) {
      const double h = w * eps * eps / (s * s * s);
      (*diag)[static_cast<size_t>(i)] += h;
      (*diag)[static_cast<size_t>(j)] += h;
    }
  }
}
void level_dirichlet(const ForwardMesh& mesh, const double* phi, int nnode, int nlevel, double& energy,
                     std::vector<double>& grad, std::vector<double>* diag) {
  energy = 0;
  grad.assign(static_cast<size_t>(nlevel) * static_cast<size_t>(nnode), 0.0);
  if (diag != nullptr) diag->assign(grad.size(), 0.0);
  if (phi == nullptr || nnode < 1 || (nlevel != 1 && nlevel != 2)) return;
  double area_sum = 0;
  std::vector<double> raw = grad;
  double raw_energy = 0;
  const int ntri = static_cast<int>(mesh.attr.size());
  for (int level = 0; level < nlevel; ++level) {
    const double* row = phi + static_cast<size_t>(level) * static_cast<size_t>(nnode);
    for (int t = 0; t < ntri; ++t) {
      if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
      const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                         mesh.tri[static_cast<size_t>(3 * t + 2)]};
      double a = 0, b = 0, c = 0;
      if (!fit_level_line(mesh.y[static_cast<size_t>(id[0])], mesh.z[static_cast<size_t>(id[0])], row[id[0]],
                          mesh.y[static_cast<size_t>(id[1])], mesh.z[static_cast<size_t>(id[1])], row[id[1]],
                          mesh.y[static_cast<size_t>(id[2])], mesh.z[static_cast<size_t>(id[2])], row[id[2]], a, b, c))
        continue;
      const double area = std::abs(signed_area(mesh.y[static_cast<size_t>(id[0])], mesh.z[static_cast<size_t>(id[0])],
                                               mesh.y[static_cast<size_t>(id[1])], mesh.z[static_cast<size_t>(id[1])],
                                               mesh.y[static_cast<size_t>(id[2])], mesh.z[static_cast<size_t>(id[2])]));
      if (level == 0) area_sum += area;
      raw_energy += (a * a + b * b) * area;
      const double area2 = (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) *
                               (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) -
                           (mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[0])]) *
                               (mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[0])]);
      if (!(std::abs(area2) > 0.0)) continue;
      const double ddy[3] = {(mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[2])]) / area2,
                             (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) / area2,
                             (mesh.z[static_cast<size_t>(id[0])] - mesh.z[static_cast<size_t>(id[1])]) / area2};
      const double ddz[3] = {(mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[1])]) / area2,
                             (mesh.y[static_cast<size_t>(id[0])] - mesh.y[static_cast<size_t>(id[2])]) / area2,
                             (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) / area2};
      for (int k = 0; k < 3; ++k) {
        const double deriv = 2.0 * (a * ddy[k] + b * ddz[k]) * area;
        raw[static_cast<size_t>(level) * static_cast<size_t>(nnode) + static_cast<size_t>(id[k])] += deriv;
        if (diag != nullptr) {
          const double h = 2.0 * (ddy[k] * ddy[k] + ddz[k] * ddz[k]) * area;
          (*diag)[static_cast<size_t>(level) * static_cast<size_t>(nnode) + static_cast<size_t>(id[k])] += h;
        }
      }
    }
  }
  if (!(area_sum > 0.0)) return;
  energy = raw_energy / area_sum;
  for (size_t i = 0; i < grad.size(); ++i) grad[i] = raw[i] / area_sum;
  if (diag != nullptr) {
    for (size_t i = 0; i < diag->size(); ++i) (*diag)[i] /= area_sum;
  }
}
bool read_log10_table(const std::string& path, std::vector<double>& values, std::string& error) {
  std::vector<double> raw;
  if (!read_numbers(path, raw, error)) return false;
  const int n = static_cast<int>(raw[0]);
  if (n < 1 || static_cast<int>(raw.size()) != n + 1) {
    error = "resistivity table count mismatch";
    return false;
  }
  values.assign(raw.begin() + 1, raw.end());
  return true;
}
bool write_log10_table(const std::string& path, const std::vector<double>& values, std::string& error) {
  std::ofstream out(path);
  if (!out) {
    error = "failed to write resistivity table";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << values.size() << "\n";
  for (size_t i = 0; i < values.size(); ++i) out << values[i] << "\n";
  return true;
}
bool read_level_table(const std::string& path, int& nlevel, std::vector<double>& phase_log10, int nnode,
                      std::vector<double>& phi, std::string& error) {
  std::ifstream in(path);
  if (!in) {
    error = "failed to open level-set file";
    return false;
  }
  int nphase = 0, nodes = 0;
  if (!(in >> nlevel >> nphase >> nodes)) {
    error = "failed to parse level-set table";
    return false;
  }
  if ((nlevel != 1 && nlevel != 2) || nphase != (1 << nlevel) || nodes != nnode) {
    error = "level-set table does not match mesh";
    return false;
  }
  phase_log10.resize(static_cast<size_t>(nphase));
  for (int i = 0; i < nphase; ++i) {
    if (!(in >> phase_log10[static_cast<size_t>(i)])) {
      error = "unexpected EOF reading level-set phases";
      return false;
    }
  }
  phi.resize(static_cast<size_t>(nlevel) * static_cast<size_t>(nnode));
  for (size_t i = 0; i < phi.size(); ++i) {
    if (!(in >> phi[i])) {
      error = "unexpected EOF reading level-set nodal values";
      return false;
    }
  }
  return true;
}
bool write_level_table(const std::string& path, int nlevel, const std::vector<double>& phase_log10, int nnode,
                       const std::vector<double>& phi, std::string& error) {
  std::ofstream out(path);
  if (!out) {
    error = "failed to write level-set file";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << nlevel << " " << phase_log10.size() << " " << nnode << "\n";
  for (size_t i = 0; i < phase_log10.size(); ++i) out << phase_log10[i] << "\n";
  for (size_t i = 0; i < phi.size(); ++i) out << phi[i] << "\n";
  return true;
}
bool earth_piece_samples(const ForwardMesh& mesh, const ForwardRequest& request, int tri,
                         std::vector<CutSample>& samples, std::string& error) {
  samples.clear();
  const int ntri = static_cast<int>(mesh.attr.size());
  if (tri < 0 || tri >= ntri) {
    error = "triangle index out of bounds";
    return false;
  }
  const int id[3] = {mesh.tri[static_cast<size_t>(3 * tri)], mesh.tri[static_cast<size_t>(3 * tri + 1)],
                     mesh.tri[static_cast<size_t>(3 * tri + 2)]};
  const double y0 = sci_round(mesh.y[static_cast<size_t>(id[0])]);
  const double z0 = sci_round(mesh.z[static_cast<size_t>(id[0])]);
  const double y1 = sci_round(mesh.y[static_cast<size_t>(id[1])]);
  const double z1 = sci_round(mesh.z[static_cast<size_t>(id[1])]);
  const double y2 = sci_round(mesh.y[static_cast<size_t>(id[2])]);
  const double z2 = sci_round(mesh.z[static_cast<size_t>(id[2])]);
  if (request.element_log10 != nullptr) {
    const double sigma = std::pow(10.0, -request.element_log10[static_cast<size_t>(tri)]);
    if (!gauss_on_triangle(y0, z0, y1, z1, y2, z2, sigma, samples, error)) return false;
    for (size_t s = 0; s < samples.size(); ++s) samples[s].phase = tri;
    return true;
  }
  if (request.nlevel != 1 && request.nlevel != 2) {
    error = "number of level sets must be 1 or 2";
    return false;
  }
  const int nnode = static_cast<int>(mesh.y.size());
  if (request.phase_log10 == nullptr || request.level_phi == nullptr || request.nphase != (1 << request.nlevel)) {
    error = "phase resistivity count mismatch";
    return false;
  }
  double abc[6];
  for (int level = 0; level < request.nlevel; ++level) {
    const double* row = request.level_phi + static_cast<size_t>(level) * static_cast<size_t>(nnode);
    double a = 0, b = 0, c = 0;
    if (!fit_level_line(y0, z0, row[id[0]], y1, z1, row[id[1]], y2, z2, row[id[2]], a, b, c)) {
      error = "level-set fitting failed";
      return false;
    }
    abc[3 * level] = a;
    abc[3 * level + 1] = b;
    abc[3 * level + 2] = c;
  }
  std::vector<double> sigma(static_cast<size_t>(request.nphase));
  for (int p = 0; p < request.nphase; ++p) sigma[static_cast<size_t>(p)] = std::pow(10.0, -request.phase_log10[p]);
  return cut_halfplanes(y0, z0, y1, z1, y2, z2, abc, request.nlevel, sigma.data(), samples, error);
}
VertexSigma vertex_sigma_of(const ForwardMesh& mesh, const ForwardRequest& request, int node) {
  VertexSigma out;
  if (node < 0 || node >= static_cast<int>(mesh.y.size())) return out;
  if (request.element_log10 != nullptr) {
    int best = -1;
    const int ntri = static_cast<int>(mesh.attr.size());
    for (int t = 0; t < ntri; ++t) {
      if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
      for (int k = 0; k < 3; ++k) {
        if (mesh.tri[static_cast<size_t>(3 * t + k)] == node && (best < 0 || t < best)) best = t;
      }
    }
    if (best < 0) return out;
    out.slot = best;
    out.sigma = std::pow(10.0, -request.element_log10[static_cast<size_t>(best)]);
    return out;
  }
  if (request.nlevel < 1 || request.level_phi == nullptr || request.phase_log10 == nullptr) return out;
  int phase = 0;
  const int nnode = static_cast<int>(mesh.y.size());
  for (int level = 0; level < request.nlevel; ++level) {
    const double p = request.level_phi[static_cast<size_t>(level) * static_cast<size_t>(nnode) + static_cast<size_t>(node)];
    if (p >= 0.0) phase |= 1 << level;
  }
  if (phase < 0 || phase >= request.nphase) return out;
  out.slot = phase;
  out.sigma = std::pow(10.0, -request.phase_log10[phase]);
  return out;
}
}
