// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/gradient.hpp"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>
namespace inv2d {
namespace {
struct Acc {
  double a00, a01, a11, r0, r1;
};
void solve_min_norm(double a, double b, double c, double r0, double r1, double& gy, double& gz) {
  const double scale = std::max(std::abs(a), std::max(std::abs(b), std::abs(c)));
  if (!(scale > 0.0)) {
    gy = 0.0;
    gz = 0.0;
    return;
  }
  const double det = a * c - b * b;
  if (std::abs(det) > 1e-14 * scale * scale) {
    gy = (c * r0 - b * r1) / det;
    gz = (a * r1 - b * r0) / det;
    return;
  }
  const double lambda = a + c;
  if (!(std::abs(lambda) > 1e-18 * scale)) {
    gy = 0.0;
    gz = 0.0;
    return;
  }
  double vx = a;
  double vz = b;
  if (!(vx * vx + vz * vz > 1e-30 * scale * scale)) {
    vx = b;
    vz = c;
  }
  const double n2 = vx * vx + vz * vz;
  const double dot = vx * r0 + vz * r1;
  gy = vx * dot / (lambda * n2);
  gz = vz * dot / (lambda * n2);
}
}
void vertex_gradients(const Mesh& mesh, const std::vector<double>& m,
                      std::vector<double>& gy, std::vector<double>& gz) {
  if (mesh.y.size() != mesh.z.size() || m.size() != mesh.y.size()) {
    throw std::invalid_argument("size");
  }
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int n = static_cast<int>(m.size());
  std::set<std::pair<int, int>> edges;
  for (size_t t = 0; t < mesh.tri.size(); t += 3) {
    const int id[3] = {mesh.tri[t], mesh.tri[t + 1], mesh.tri[t + 2]};
    for (int e = 0; e < 3; ++e) {
      int i = id[e];
      int j = id[(e + 1) % 3];
      if (i < 0 || j < 0 || i >= n || j >= n) throw std::invalid_argument("index");
      if (i == j) continue;
      if (i > j) std::swap(i, j);
      edges.insert(std::make_pair(i, j));
    }
  }
  std::vector<Acc> acc(static_cast<size_t>(n), Acc{0, 0, 0, 0, 0});
  for (std::set<std::pair<int, int>>::const_iterator it = edges.begin(); it != edges.end(); ++it) {
    const int i = it->first;
    const int j = it->second;
    const double dy = mesh.y[static_cast<size_t>(j)] - mesh.y[static_cast<size_t>(i)];
    const double dz = mesh.z[static_cast<size_t>(j)] - mesh.z[static_cast<size_t>(i)];
    const double dist = std::sqrt(dy * dy + dz * dz);
    if (!(dist > 0.0)) continue;
    const double w = 1.0 / dist;
    const int vs[2] = {i, j};
    for (int s = 0; s < 2; ++s) {
      const int a = vs[s];
      const int b = vs[1 - s];
      const double ddy = mesh.y[static_cast<size_t>(b)] - mesh.y[static_cast<size_t>(a)];
      const double ddz = mesh.z[static_cast<size_t>(b)] - mesh.z[static_cast<size_t>(a)];
      const double dm = m[static_cast<size_t>(b)] - m[static_cast<size_t>(a)];
      Acc& slot = acc[static_cast<size_t>(a)];
      slot.a00 += w * ddy * ddy;
      slot.a01 += w * ddy * ddz;
      slot.a11 += w * ddz * ddz;
      slot.r0 += w * ddy * dm;
      slot.r1 += w * ddz * dm;
    }
  }
  gy.assign(static_cast<size_t>(n), 0.0);
  gz.assign(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    solve_min_norm(acc[static_cast<size_t>(i)].a00, acc[static_cast<size_t>(i)].a01,
                   acc[static_cast<size_t>(i)].a11, acc[static_cast<size_t>(i)].r0,
                   acc[static_cast<size_t>(i)].r1, gy[static_cast<size_t>(i)], gz[static_cast<size_t>(i)]);
  }
}
namespace {
struct Nb {
  int j;
  double w, dy, dz;
};
void neighbor_lists(const Mesh& mesh, std::vector<std::vector<Nb>>& nbs) {
  if (mesh.y.size() != mesh.z.size()) throw std::invalid_argument("size");
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int n = static_cast<int>(mesh.y.size());
  std::set<std::pair<int, int>> edges;
  for (size_t t = 0; t < mesh.tri.size(); t += 3) {
    const int id[3] = {mesh.tri[t], mesh.tri[t + 1], mesh.tri[t + 2]};
    for (int e = 0; e < 3; ++e) {
      int i = id[e];
      int j = id[(e + 1) % 3];
      if (i < 0 || j < 0 || i >= n || j >= n) throw std::invalid_argument("index");
      if (i == j) continue;
      if (i > j) std::swap(i, j);
      edges.insert(std::make_pair(i, j));
    }
  }
  nbs.assign(static_cast<size_t>(n), std::vector<Nb>());
  for (std::set<std::pair<int, int>>::const_iterator it = edges.begin(); it != edges.end(); ++it) {
    const int i = it->first;
    const int j = it->second;
    const double dy = mesh.y[static_cast<size_t>(j)] - mesh.y[static_cast<size_t>(i)];
    const double dz = mesh.z[static_cast<size_t>(j)] - mesh.z[static_cast<size_t>(i)];
    const double dist = std::sqrt(dy * dy + dz * dz);
    if (!(dist > 0.0)) continue;
    const double w = 1.0 / dist;
    nbs[static_cast<size_t>(i)].push_back(Nb{j, w, dy, dz});
    nbs[static_cast<size_t>(j)].push_back(Nb{i, w, -dy, -dz});
  }
}
}
void gradient_jacobian(const Mesh& mesh, std::vector<std::vector<GradientColumn>>& rows) {
  std::vector<std::vector<Nb>> nbs;
  neighbor_lists(mesh, nbs);
  const int n = static_cast<int>(nbs.size());
  rows.assign(static_cast<size_t>(n), std::vector<GradientColumn>());
  for (int i = 0; i < n; ++i) {
    double a00 = 0, a01 = 0, a11 = 0, sum0 = 0, sum1 = 0;
    const std::vector<Nb>& nb = nbs[static_cast<size_t>(i)];
    for (size_t k = 0; k < nb.size(); ++k) {
      a00 += nb[k].w * nb[k].dy * nb[k].dy;
      a01 += nb[k].w * nb[k].dy * nb[k].dz;
      a11 += nb[k].w * nb[k].dz * nb[k].dz;
      sum0 += nb[k].w * nb[k].dy;
      sum1 += nb[k].w * nb[k].dz;
    }
    for (size_t k = 0; k < nb.size(); ++k) {
      double dgy = 0, dgz = 0;
      solve_min_norm(a00, a01, a11, nb[k].w * nb[k].dy, nb[k].w * nb[k].dz, dgy, dgz);
      rows[static_cast<size_t>(i)].push_back(GradientColumn{nb[k].j, dgy, dgz});
    }
    double dgy = 0, dgz = 0;
    solve_min_norm(a00, a01, a11, -sum0, -sum1, dgy, dgz);
    rows[static_cast<size_t>(i)].push_back(GradientColumn{i, dgy, dgz});
  }
}
}
