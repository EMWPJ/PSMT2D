// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/hessian.hpp"
#include "inv2d/gradient.hpp"
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>
namespace inv2d {
namespace {
struct P2 {
  double y, z;
};
P2 at(const Mesh& mesh, int i) {
  return P2{mesh.y[static_cast<size_t>(i)], mesh.z[static_cast<size_t>(i)]};
}
P2 sub(P2 a, P2 b) { return P2{a.y - b.y, a.z - b.z}; }
double dot(P2 a, P2 b) { return a.y * b.y + a.z * b.z; }
double cross(P2 a, P2 b) { return a.y * b.z - a.z * b.y; }
bool solve2(double a00, double a01, double a10, double a11, double r0, double r1, double& u, double& v) {
  const double det = a00 * a11 - a01 * a10;
  if (!(std::abs(det) > 0.0)) return false;
  u = (a11 * r0 - a01 * r1) / det;
  v = (a00 * r1 - a10 * r0) / det;
  return true;
}
struct D {
  double v, d;
};
D operator+(D a, D b) { return D{a.v + b.v, a.d + b.d}; }
D operator-(D a, D b) { return D{a.v - b.v, a.d - b.d}; }
D operator*(double s, D a) { return D{s * a.v, s * a.d}; }
D operator*(D a, double s) { return D{a.v * s, a.d * s}; }
D dval(double v, double deriv) { return D{v, deriv}; }
void seconds(const P2 v[3], const P2& rij, const P2& zpt, int ia, int ib, const D m[3], const D gy[3],
             const D gz[3], D& myy, D& mzz, double& area) {
  const P2 vi = v[ia];
  const P2 vj = v[ib];
  const P2 edge = sub(vi, vj);
  const double den = dot(edge, edge);
  area = 0;
  myy = D{0, 0};
  mzz = D{0, 0};
  if (!(den > 0.0)) return;
  const double lam_i = dot(sub(rij, vj), edge) / den;
  const double lam_j = 1.0 - lam_i;
  D w[3];
  for (int k = 0; k < 3; ++k) {
    w[k] = m[k] + 0.5 * (gy[k] * (zpt.y - v[k].y) + gz[k] * (zpt.z - v[k].z));
  }
  const D bz = (1.0 / 3.0) * (w[0] + w[1] + w[2]);
  const D bA = m[ia];
  const D bAB = m[ia] + 0.5 * (gy[ia] * (rij.y - vi.y) + gz[ia] * (rij.z - vi.z));
  const D bAC = w[ia];
  const D beta = m[ib] + 0.5 * (gy[ib] * (rij.y - vj.y) + gz[ib] * (rij.z - vj.z));
  const D bB = lam_i * bAB + lam_j * beta;
  const D bC = bz;
  const D bBC = lam_i * w[ia] + lam_j * w[ib];
  const P2 ba = sub(rij, vi);
  const P2 ca = sub(zpt, vi);
  const double det = cross(ba, ca);
  if (!(std::abs(det) > 0.0)) return;
  const double idet = 1.0 / det;
  const double uy = ca.z * idet;
  const double uz = -ca.y * idet;
  const double vy = -ba.z * idet;
  const double vz = ba.y * idet;
  const D puu = 2.0 * (bA + bB - 2.0 * bAB);
  const D pvv = 2.0 * (bA + bC - 2.0 * bAC);
  const D puv = 2.0 * (bA - bAB - bAC + bBC);
  myy = (uy * uy) * puu + (vy * vy) * pvv + (2.0 * uy * vy) * puv;
  mzz = (uz * uz) * puu + (vz * vz) * pvv + (2.0 * uz * vz) * puv;
  area = 0.5 * std::abs(det);
}
void add_entry(std::map<std::pair<int, int>, double>& trip, int i, int j, double v) {
  if (v == 0.0) return;
  trip[std::make_pair(i, j)] += v;
}
}
void build_model_hessian(const Mesh& mesh, double length_m, double weight_y, double weight_z,
                         ModelHessian& out) {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  if (mesh.y.size() != mesh.z.size()) throw std::invalid_argument("size");
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const int n = static_cast<int>(mesh.y.size());
  std::vector<std::vector<GradientColumn>> jac;
  gradient_jacobian(mesh, jac);
  std::vector<P2> center(static_cast<size_t>(ntri));
  std::map<std::pair<int, int>, std::vector<int>> edge_tris;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    P2 sum{0, 0};
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= n) throw std::invalid_argument("index");
      const P2 p = at(mesh, id[k]);
      sum.y += p.y;
      sum.z += p.z;
    }
    center[static_cast<size_t>(t)] = P2{sum.y / 3.0, sum.z / 3.0};
    for (int e = 0; e < 3; ++e) {
      int a = id[e];
      int b = id[(e + 1) % 3];
      if (a > b) std::swap(a, b);
      edge_tris[std::make_pair(a, b)].push_back(t);
    }
  }
  std::map<std::pair<int, int>, P2> split;
  for (std::map<std::pair<int, int>, std::vector<int>>::const_iterator it = edge_tris.begin();
       it != edge_tris.end(); ++it) {
    const int i = it->first.first;
    const int j = it->first.second;
    const P2 vi = at(mesh, i);
    const P2 vj = at(mesh, j);
    P2 r{0.5 * (vi.y + vj.y), 0.5 * (vi.z + vj.z)};
    if (it->second.size() >= 2) {
      const P2 g0 = center[static_cast<size_t>(it->second[0])];
      const P2 g1 = center[static_cast<size_t>(it->second[1])];
      const P2 dg = sub(g1, g0);
      const P2 ev = sub(vj, vi);
      double tt = 0, ss = 0;
      if (solve2(dg.y, -ev.y, dg.z, -ev.z, vi.y - g0.y, vi.z - g0.z, tt, ss) && ss >= 0.0 && ss <= 1.0) {
        r = P2{vi.y + ss * ev.y, vi.z + ss * ev.z};
      }
    }
    split[it->first] = r;
  }
  std::map<std::pair<int, int>, double> trip;
  const double l2 = length_m * length_m;
  const double wy2 = weight_y * weight_y;
  const double wz2 = weight_z * weight_z;
  const int nxt[3] = {1, 2, 0};
  const int prv[3] = {2, 0, 1};
  const int nb[6][2] = {{0, nxt[0]}, {1, nxt[1]}, {2, nxt[2]}, {0, prv[0]}, {1, prv[1]}, {2, prv[2]}};
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const P2 v[3] = {at(mesh, id[0]), at(mesh, id[1]), at(mesh, id[2])};
    const P2 zpt = center[static_cast<size_t>(t)];
    for (int s = 0; s < 6; ++s) {
      const int ia = nb[s][0];
      const int ib = nb[s][1];
      int ea = id[ia];
      int eb = id[ib];
      if (ea > eb) std::swap(ea, eb);
      const P2 rij = split[std::make_pair(ea, eb)];
      double dmyy[9], dmzz[9];
      double area = 0;
      for (int p = 0; p < 9; ++p) {
        D m[3], gy[3], gz[3];
        for (int k = 0; k < 3; ++k) {
          m[k] = dval(0, p == k ? 1.0 : 0.0);
          gy[k] = dval(0, p == 3 + 2 * k ? 1.0 : 0.0);
          gz[k] = dval(0, p == 4 + 2 * k ? 1.0 : 0.0);
        }
        D myy, mzz;
        double ar = 0;
        seconds(v, rij, zpt, ia, ib, m, gy, gz, myy, mzz, ar);
        dmyy[p] = myy.d;
        dmzz[p] = mzz.d;
        area = ar;
      }
      if (!(area > 0.0)) continue;
      std::map<int, double> smyy, smzz;
      for (int a = 0; a < 3; ++a) {
        const int node = id[a];
        smyy[node] += dmyy[a];
        smzz[node] += dmzz[a];
        const std::vector<GradientColumn>& cols = jac[static_cast<size_t>(node)];
        for (size_t c = 0; c < cols.size(); ++c) {
          const double cy = dmyy[3 + 2 * a] * cols[c].dgy + dmyy[4 + 2 * a] * cols[c].dgz;
          const double cz = dmzz[3 + 2 * a] * cols[c].dgy + dmzz[4 + 2 * a] * cols[c].dgz;
          smyy[cols[c].index] += cy;
          smzz[cols[c].index] += cz;
        }
      }
      const double scale = 2.0 * l2 * area;
      for (std::map<int, double>::const_iterator ia_it = smyy.begin(); ia_it != smyy.end(); ++ia_it) {
        for (std::map<int, double>::const_iterator ib_it = smyy.begin(); ib_it != smyy.end(); ++ib_it) {
          const double h = scale * (wy2 * ia_it->second * smyy[ib_it->first] +
                                    wz2 * smzz[ia_it->first] * smzz[ib_it->first]);
          add_entry(trip, ia_it->first, ib_it->first, h);
        }
      }
    }
  }
  out.n = n;
  out.row_ptr.assign(static_cast<size_t>(n + 1), 0);
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    ++out.row_ptr[static_cast<size_t>(it->first.first + 1)];
  }
  for (int i = 0; i < n; ++i) out.row_ptr[static_cast<size_t>(i + 1)] += out.row_ptr[static_cast<size_t>(i)];
  out.col.assign(trip.size(), 0);
  out.value.assign(trip.size(), 0.0);
  std::vector<int> cursor = out.row_ptr;
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    const int pos = cursor[static_cast<size_t>(it->first.first)]++;
    out.col[static_cast<size_t>(pos)] = it->first.second;
    out.value[static_cast<size_t>(pos)] = it->second;
  }
}
void build_smooth_hessian(const Mesh& mesh, double length_m, double weight_y, double weight_z,
                          ModelHessian& out) {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  if (mesh.y.size() != mesh.z.size()) throw std::invalid_argument("size");
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const double inv_l2 = 1.0 / (length_m * length_m);
  const double wy2 = weight_y * weight_y;
  const double wz2 = weight_z * weight_z;
  std::map<std::pair<int, int>, double> trip;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= n) throw std::invalid_argument("index");
    }
    const double y0 = mesh.y[static_cast<size_t>(id[0])];
    const double z0 = mesh.z[static_cast<size_t>(id[0])];
    const double y1 = mesh.y[static_cast<size_t>(id[1])];
    const double z1 = mesh.z[static_cast<size_t>(id[1])];
    const double y2 = mesh.y[static_cast<size_t>(id[2])];
    const double z2 = mesh.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0) || !(std::abs(twice) > 0.0)) continue;
    const double gy[3] = {(z1 - z2) / twice, (z2 - z0) / twice, (z0 - z1) / twice};
    const double gz[3] = {(y2 - y1) / twice, (y0 - y2) / twice, (y1 - y0) / twice};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const double mass = (i == j) ? area / 6.0 : area / 12.0;
        const double stiff = area * (wy2 * gy[i] * gy[j] + wz2 * gz[i] * gz[j]);
        add_entry(trip, id[i], id[j], 2.0 * (mass * inv_l2 + stiff));
      }
    }
  }
  out.n = n;
  out.row_ptr.assign(static_cast<size_t>(n + 1), 0);
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    ++out.row_ptr[static_cast<size_t>(it->first.first + 1)];
  }
  for (int i = 0; i < n; ++i) out.row_ptr[static_cast<size_t>(i + 1)] += out.row_ptr[static_cast<size_t>(i)];
  out.col.assign(trip.size(), 0);
  out.value.assign(trip.size(), 0.0);
  std::vector<int> cursor = out.row_ptr;
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    const int pos = cursor[static_cast<size_t>(it->first.first)]++;
    out.col[static_cast<size_t>(pos)] = it->first.second;
    out.value[static_cast<size_t>(pos)] = it->second;
  }
}
void assemble_total_variation(const Mesh& mesh, const std::vector<double>& m, double length_m, double weight_y,
                              double weight_z, double eps, double& phi, std::vector<double>& grad, ModelHessian& out) {
  if (!(length_m > 0.0) || !(eps > 0.0)) throw std::invalid_argument("length");
  if (mesh.y.size() != mesh.z.size() || m.size() != mesh.y.size()) throw std::invalid_argument("size");
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int n = static_cast<int>(m.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const double scale = 1.0 / (length_m * length_m);
  const double ly = length_m * weight_y;
  const double lz = length_m * weight_z;
  phi = 0.0;
  grad.assign(static_cast<size_t>(n), 0.0);
  std::map<std::pair<int, int>, double> trip;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= n) throw std::invalid_argument("index");
    }
    const double y0 = mesh.y[static_cast<size_t>(id[0])];
    const double z0 = mesh.z[static_cast<size_t>(id[0])];
    const double y1 = mesh.y[static_cast<size_t>(id[1])];
    const double z1 = mesh.z[static_cast<size_t>(id[1])];
    const double y2 = mesh.y[static_cast<size_t>(id[2])];
    const double z2 = mesh.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0)) continue;
    const double dny[3] = {(z1 - z2) / twice, (z2 - z0) / twice, (z0 - z1) / twice};
    const double dnz[3] = {(y2 - y1) / twice, (y0 - y2) / twice, (y1 - y0) / twice};
    double my = 0.0, mz = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double mk = m[static_cast<size_t>(id[k])];
      my += mk * dny[k];
      mz += mk * dnz[k];
    }
    const double gy = ly * my;
    const double gz = lz * mz;
    const double s = std::sqrt(eps * eps + gy * gy + gz * gz);
    phi += scale * area * s;
    const double inv = scale * area / s;
    const double wy2 = ly * ly;
    const double wz2 = lz * lz;
    for (int a = 0; a < 3; ++a) {
      grad[static_cast<size_t>(id[a])] += inv * (gy * ly * dny[a] + gz * lz * dnz[a]);
      for (int b = 0; b < 3; ++b) {
        const double h = inv * (wy2 * dny[a] * dny[b] + wz2 * dnz[a] * dnz[b]);
        add_entry(trip, id[a], id[b], h);
      }
    }
  }
  out.n = n;
  out.row_ptr.assign(static_cast<size_t>(n + 1), 0);
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    ++out.row_ptr[static_cast<size_t>(it->first.first + 1)];
  }
  for (int i = 0; i < n; ++i) out.row_ptr[static_cast<size_t>(i + 1)] += out.row_ptr[static_cast<size_t>(i)];
  out.col.assign(trip.size(), 0);
  out.value.assign(trip.size(), 0.0);
  std::vector<int> cursor = out.row_ptr;
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    const int pos = cursor[static_cast<size_t>(it->first.first)]++;
    out.col[static_cast<size_t>(pos)] = it->first.second;
    out.value[static_cast<size_t>(pos)] = it->second;
  }
}
void assemble_gradient_support(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref,
                               double length_m, double weight_y, double weight_z, double dev_s, double& phi,
                               std::vector<double>& grad, ModelHessian& out) {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  if (!(dev_s > 0.0)) throw std::invalid_argument("dev");
  if (mesh.y.size() != mesh.z.size() || m.size() != mesh.y.size() || m_ref.size() != m.size()) {
    throw std::invalid_argument("size");
  }
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int n = static_cast<int>(m.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const double ly = length_m * weight_y;
  const double lz = length_m * weight_z;
  const double ly2 = ly * ly;
  const double lz2 = lz * lz;
  const double inv_l2 = 1.0 / (length_m * length_m);
  phi = 0.0;
  grad.assign(static_cast<size_t>(n), 0.0);
  std::map<std::pair<int, int>, double> trip;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= n) throw std::invalid_argument("index");
    }
    const double y0 = mesh.y[static_cast<size_t>(id[0])];
    const double z0 = mesh.z[static_cast<size_t>(id[0])];
    const double y1 = mesh.y[static_cast<size_t>(id[1])];
    const double z1 = mesh.z[static_cast<size_t>(id[1])];
    const double y2 = mesh.y[static_cast<size_t>(id[2])];
    const double z2 = mesh.z[static_cast<size_t>(id[2])];
    const double twice = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0)) continue;
    const double dny[3] = {(z1 - z2) / twice, (z2 - z0) / twice, (z0 - z1) / twice};
    const double dnz[3] = {(y2 - y1) / twice, (y0 - y2) / twice, (y1 - y0) / twice};
    double my = 0.0, mz = 0.0, mbar = 0.0, rbar = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double mk = m[static_cast<size_t>(id[k])];
      my += mk * dny[k];
      mz += mk * dnz[k];
      mbar += mk;
      rbar += m_ref[static_cast<size_t>(id[k])];
    }
    mbar /= 3.0;
    rbar /= 3.0;
    const double q = ly2 * my * my + lz2 * mz * mz;
    const double denom = q + 1.0;
    const double s = q / denom;
    const double dsdq = 1.0 / (denom * denom);
    const double weight = inv_l2 * area;
    const double pref = weight * dsdq;
    const double dev = mbar - rbar;
    const double cap = 1.0 / 6.0;
    double psi, slope, curv;
    if (dev * dev >= 1.0) {
      psi = cap;
      slope = 0.0;
      curv = 0.0;
    } else {
      const double v = 1.0 - dev * dev;
      psi = cap * (1.0 - v * v * v);
      slope = dev * v * v;
      curv = v * v;
    }
    const double g_dev = weight * (slope / 3.0);
    const double h_dev = weight * (curv / 9.0);
    phi += weight * (s + psi);
    for (int a = 0; a < 3; ++a) {
      grad[static_cast<size_t>(id[a])] += pref * (2.0 * ly2 * my * dny[a] + 2.0 * lz2 * mz * dnz[a]) + g_dev;
      for (int b = 0; b < 3; ++b) {
        const double h = pref * (2.0 * ly2 * dny[a] * dny[b] + 2.0 * lz2 * dnz[a] * dnz[b]) + h_dev;
        add_entry(trip, id[a], id[b], h);
      }
    }
  }
  out.n = n;
  out.row_ptr.assign(static_cast<size_t>(n + 1), 0);
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    ++out.row_ptr[static_cast<size_t>(it->first.first + 1)];
  }
  for (int i = 0; i < n; ++i) out.row_ptr[static_cast<size_t>(i + 1)] += out.row_ptr[static_cast<size_t>(i)];
  out.col.assign(trip.size(), 0);
  out.value.assign(trip.size(), 0.0);
  std::vector<int> cursor = out.row_ptr;
  for (std::map<std::pair<int, int>, double>::const_iterator it = trip.begin(); it != trip.end(); ++it) {
    const int pos = cursor[static_cast<size_t>(it->first.first)]++;
    out.col[static_cast<size_t>(pos)] = it->first.second;
    out.value[static_cast<size_t>(pos)] = it->second;
  }
}
namespace {
double max_diag(const ModelHessian& h) {
  double m = 0.0;
  for (int i = 0; i < h.n; ++i) {
    for (int k = h.row_ptr[static_cast<size_t>(i)]; k < h.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      if (h.col[static_cast<size_t>(k)] == i && h.value[static_cast<size_t>(k)] > m) {
        m = h.value[static_cast<size_t>(k)];
      }
    }
  }
  return m;
}

bool nonzero_rhs(const std::vector<double>& rhs) {
  double norm_squared=0.;
  for (double value:rhs) norm_squared+=value*value;
  return norm_squared>0.;
}
}
struct FactoredModelPreconditioner::Factor {
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
};

FactoredModelPreconditioner::FactoredModelPreconditioner(
    const ModelHessian& hessian, double lambda, const std::vector<double>& node_diag)
    : factor_(new Factor) {
  if (!(lambda >= 0.0)) throw std::invalid_argument("lambda");
  if (static_cast<int>(node_diag.size()) != hessian.n) throw std::invalid_argument("size");
  for (int i = 0; i < hessian.n; ++i) {
    if (!(node_diag[static_cast<size_t>(i)] > 0.0) || !std::isfinite(node_diag[static_cast<size_t>(i)])) {
      throw std::invalid_argument("diag");
    }
  }
  const int n = hessian.n;
  std::vector<Eigen::Triplet<double>> trips;
  trips.reserve(hessian.value.size() + static_cast<size_t>(n));
  std::vector<char> have(static_cast<size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    for (int k = hessian.row_ptr[static_cast<size_t>(i)]; k < hessian.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      const int col = hessian.col[static_cast<size_t>(k)];
      double v = lambda * hessian.value[static_cast<size_t>(k)];
      if (col == i) {
        v += node_diag[static_cast<size_t>(i)];
        have[static_cast<size_t>(i)] = 1;
      }
      trips.emplace_back(i, col, v);
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!have[static_cast<size_t>(i)]) trips.emplace_back(i, i, node_diag[static_cast<size_t>(i)]);
  }
  Eigen::SparseMatrix<double> A(n, n);
  A.setFromTriplets(trips.begin(), trips.end());
  factor_->solver.compute(A);
  if (factor_->solver.info() != Eigen::Success) throw std::invalid_argument("precondition");
}

FactoredModelPreconditioner::~FactoredModelPreconditioner() = default;

void FactoredModelPreconditioner::solve(const std::vector<double>& rhs, std::vector<double>& p) const {
  const auto& solver=factor_->solver;
  const int n=static_cast<int>(solver.rows());
  if (static_cast<int>(rhs.size()) != n) throw std::invalid_argument("size");
  p.assign(rhs.size(),0.);
  if (!nonzero_rhs(rhs)) return;
  Eigen::VectorXd b(n);
  for (int i = 0; i < n; ++i) b(i) = rhs[static_cast<size_t>(i)];
  const Eigen::VectorXd x = solver.solve(b);
  if (solver.info() != Eigen::Success) throw std::invalid_argument("precondition");
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(x(i))) throw std::invalid_argument("precondition");
    p[static_cast<size_t>(i)] = x(i);
  }
}
static void precondition_with_diag(const ModelHessian& hessian, double lambda, const std::vector<double>& rhs,
                                   std::vector<double>& p, const std::vector<double>& node_diag) {
  if (!(lambda >= 0.0)) throw std::invalid_argument("lambda");
  if (static_cast<int>(rhs.size()) != hessian.n || static_cast<int>(node_diag.size()) != hessian.n)
    throw std::invalid_argument("size");
  p.assign(rhs.size(),0.);
  if (!nonzero_rhs(rhs)) return;
  FactoredModelPreconditioner(hessian,lambda,node_diag).solve(rhs,p);
}

void precondition(const ModelHessian& hessian, double lambda, const std::vector<double>& rhs,
                  std::vector<double>& p, double gamma_abs) {
  if (!(lambda >= 0.0)) throw std::invalid_argument("lambda");
  if (static_cast<int>(rhs.size()) != hessian.n) throw std::invalid_argument("size");
  const double hmax = max_diag(hessian);
  double gamma = (gamma_abs >= 0.0) ? gamma_abs : 1e-6 * hmax;
  if (const char* rel = std::getenv("INV2D_GAMMA_REL")) {
    char* end = nullptr;
    const double v = std::strtod(rel, &end);
    if (end != rel && end != nullptr && *end == '\0' && v > 0.0) gamma = v * hmax;
  }
  if (!(gamma > 0.0)) gamma = 1e-6 * (hmax > 0.0 ? hmax : 1.0);
  precondition_with_diag(hessian, lambda, rhs, p, std::vector<double>(rhs.size(), gamma));
}
void precondition(const ModelHessian& hessian, double lambda, const std::vector<double>& rhs,
                  std::vector<double>& p, const std::vector<double>& diag) {
  precondition_with_diag(hessian, lambda, rhs, p, diag);
}
}
