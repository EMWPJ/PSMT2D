// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/field.hpp"
#include <cmath>
#include <cstdio>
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
struct Micro {
  P2 A, B, C;
  double bA, bAB, bAC, bB, bC, bBC;
  double det, myy, mzz, area;
  int id[3], ia, ib;
  double lam_i;
  P2 vert[3], rij, zpt;
};
// Transpose the quadratic Bernstein evaluation through the six control
// values used by Field::Field. Each coefficient contributes to the nodal
// value, the gradient projected toward the center, or toward the edge split.
void micro_partials(const Micro& hit, double alpha, double beta, double gamma, double dv[9]) {
  const int ia = hit.ia, ib = hit.ib;
  const double wi = hit.lam_i, wj = 1.0 - wi;
  double center[3] = {0., 0., 0.}, edge[3] = {0., 0., 0.};
  center[ia] = 2. * gamma * (alpha + beta * wi);
  center[ib] = 2. * gamma * beta * wj;
  edge[ia] = beta * (2. * alpha + beta * wi);
  edge[ib] = beta * beta * wj;
  for (int k = 0; k < 3; ++k) {
    center[k] += gamma * gamma / 3.;
    dv[k] = center[k] + edge[k] + (k == ia ? alpha * alpha : 0.);
    const P2 to_center = sub(hit.zpt, hit.vert[k]);
    const P2 to_edge = sub(hit.rij, hit.vert[k]);
    dv[3 + 2*k] = .5 * (center[k] * to_center.y + edge[k] * to_edge.y);
    dv[4 + 2*k] = .5 * (center[k] * to_center.z + edge[k] * to_edge.z);
  }
}
bool on_micro(const Micro& u, double y, double z, double& value) {
  const P2 d{y - u.A.y, z - u.A.z};
  const P2 ba = sub(u.B, u.A);
  const P2 ca = sub(u.C, u.A);
  const double beta = cross(d, ca) / u.det;
  const double gamma = cross(ba, d) / u.det;
  const double alpha = 1.0 - beta - gamma;
  const double eps = 1e-8;
  if (alpha < -eps || beta < -eps || gamma < -eps) return false;
  value = u.bA * alpha * alpha + u.bB * beta * beta + u.bC * gamma * gamma +
          2.0 * u.bAB * alpha * beta + 2.0 * u.bAC * alpha * gamma + 2.0 * u.bBC * beta * gamma;
  return true;
}
}
struct Field::Data {
  std::vector<std::vector<Micro>> tri;
};
Field::Field(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& gy,
             const std::vector<double>& gz)
    : data_(new Data) {
  if (mesh.y.size() != mesh.z.size() || m.size() != mesh.y.size() || gy.size() != m.size() ||
      gz.size() != m.size()) {
    throw std::invalid_argument("size");
  }
  if (mesh.tri.size() % 3 != 0) throw std::invalid_argument("tri");
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  const int n = static_cast<int>(m.size());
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
  int n_fallback = 0;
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
      if (solve2(dg.y, -ev.y, dg.z, -ev.z, vi.y - g0.y, vi.z - g0.z, tt, ss) && ss > 0.0 && ss < 1.0) {
        r = P2{vi.y + ss * ev.y, vi.z + ss * ev.z};
      } else {
        ++n_fallback;
      }
    }
    split[it->first] = r;
  }
  if (n_fallback > 0) {
    std::fprintf(stderr,
                 "[inv2d::PSField] warning: %d interior edge(s) fell back to midpoint split "
                 "(global C1 continuity requires centroid-segment intersection strictly inside each interior edge).\n",
                 n_fallback);
  }
  data_->tri.resize(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const P2 v[3] = {at(mesh, id[0]), at(mesh, id[1]), at(mesh, id[2])};
    const double mv[3] = {m[static_cast<size_t>(id[0])], m[static_cast<size_t>(id[1])],
                          m[static_cast<size_t>(id[2])]};
    const P2 g[3] = {P2{gy[static_cast<size_t>(id[0])], gz[static_cast<size_t>(id[0])]},
                     P2{gy[static_cast<size_t>(id[1])], gz[static_cast<size_t>(id[1])]},
                     P2{gy[static_cast<size_t>(id[2])], gz[static_cast<size_t>(id[2])]}};
    const P2 zpt = center[static_cast<size_t>(t)];
    double w[3];
    for (int k = 0; k < 3; ++k) w[k] = mv[k] + 0.5 * dot(g[k], sub(zpt, v[k]));
    const double bz = (w[0] + w[1] + w[2]) / 3.0;
    const int nxt[3] = {1, 2, 0};
    const int prv[3] = {2, 0, 1};
    const int nb[6][2] = {{0, nxt[0]}, {1, nxt[1]}, {2, nxt[2]}, {0, prv[0]}, {1, prv[1]}, {2, prv[2]}};
    for (int s = 0; s < 6; ++s) {
      const int ia = nb[s][0];
      const int ib = nb[s][1];
      int ea = id[ia];
      int eb = id[ib];
      if (ea > eb) std::swap(ea, eb);
      const P2 rij = split[std::make_pair(ea, eb)];
      const P2 vi = v[ia];
      const P2 vj = v[ib];
      const P2 edge = sub(vi, vj);
      const double den = dot(edge, edge);
      if (!(den > 0.0)) continue;
      const double lam_i = dot(sub(rij, vj), edge) / den;
      const double lam_j = 1.0 - lam_i;
      const double bA = mv[ia];
      const double bAB = mv[ia] + 0.5 * dot(g[ia], sub(rij, vi));
      const double bAC = w[ia];
      const double beta = mv[ib] + 0.5 * dot(g[ib], sub(rij, vj));
      const double bB = lam_i * bAB + lam_j * beta;
      const double bC = bz;
      const double bBC = lam_i * w[ia] + lam_j * w[ib];
      const P2 ba = sub(rij, vi);
      const P2 ca = sub(zpt, vi);
      const double det = cross(ba, ca);
      if (!(std::abs(det) > 0.0)) continue;
      const double idet = 1.0 / det;
      const double uy = ca.z * idet;
      const double uz = -ca.y * idet;
      const double vy = -ba.z * idet;
      const double vz = ba.y * idet;
      const double puu = 2.0 * (bA + bB - 2.0 * bAB);
      const double pvv = 2.0 * (bA + bC - 2.0 * bAC);
      const double puv = 2.0 * (bA - bAB - bAC + bBC);
      Micro u;
      u.A = vi;
      u.B = rij;
      u.C = zpt;
      u.bA = bA;
      u.bAB = bAB;
      u.bAC = bAC;
      u.bB = bB;
      u.bC = bC;
      u.bBC = bBC;
      u.det = det;
      u.myy = puu * uy * uy + pvv * vy * vy + 2.0 * puv * uy * vy;
      u.mzz = puu * uz * uz + pvv * vz * vz + 2.0 * puv * uz * vz;
      u.area = 0.5 * std::abs(det);
      for (int k = 0; k < 3; ++k) {
        u.id[k] = id[k];
        u.vert[k] = v[k];
      }
      u.ia = ia;
      u.ib = ib;
      u.lam_i = lam_i;
      u.rij = rij;
      u.zpt = zpt;
      data_->tri[static_cast<size_t>(t)].push_back(u);
    }
  }
}
Field::~Field() = default;
bool Field::value_in_triangle(int tri, double y, double z, double& value) const {
  if (tri < 0 || tri >= static_cast<int>(data_->tri.size())) throw std::invalid_argument("index");
  const std::vector<Micro>& ms = data_->tri[static_cast<size_t>(tri)];
  for (size_t i = 0; i < ms.size(); ++i) {
    if (on_micro(ms[i], y, z, value)) return true;
  }
  return false;
}
bool Field::value_at(double y, double z, double& value) const {
  for (int t = 0; t < static_cast<int>(data_->tri.size()); ++t) {
    if (value_in_triangle(t, y, z, value)) return true;
  }
  return false;
}
bool Field::eval_partials_in_triangle(int tri, double y, double z, double dv[9]) const {
  if (tri < 0 || tri >= static_cast<int>(data_->tri.size())) throw std::invalid_argument("index");
  const std::vector<Micro>& ms = data_->tri[static_cast<size_t>(tri)];
  for (size_t i = 0; i < ms.size(); ++i) {
    const Micro& u = ms[i];
    const P2 d{y - u.A.y, z - u.A.z};
    const P2 ba = sub(u.B, u.A);
    const P2 ca = sub(u.C, u.A);
    const double bt = cross(d, ca) / u.det;
    const double gm = cross(ba, d) / u.det;
    const double al = 1.0 - bt - gm;
    const double eps = 1e-8;
    if (al < -eps || bt < -eps || gm < -eps) continue;
    micro_partials(u, al, bt, gm, dv);
    return true;
  }
  return false;
}
bool Field::add_value_deriv(int tri, double y, double z, const std::vector<std::vector<GradientColumn>>& jac,
                            std::vector<double>& dm, double scale) const {
  if (tri < 0 || tri >= static_cast<int>(data_->tri.size())) throw std::invalid_argument("index");
  if (dm.size() != jac.size()) throw std::invalid_argument("size");
  const std::vector<Micro>& ms = data_->tri[static_cast<size_t>(tri)];
  const Micro* hit = nullptr;
  double alpha = 0, beta = 0, gamma = 0;
  for (size_t i = 0; i < ms.size(); ++i) {
    const Micro& u = ms[i];
    const P2 d{y - u.A.y, z - u.A.z};
    const P2 ba = sub(u.B, u.A);
    const P2 ca = sub(u.C, u.A);
    const double bt = cross(d, ca) / u.det;
    const double gm = cross(ba, d) / u.det;
    const double al = 1.0 - bt - gm;
    const double eps = 1e-8;
    if (al < -eps || bt < -eps || gm < -eps) continue;
    hit = &u;
    alpha = al;
    beta = bt;
    gamma = gm;
    break;
  }
  if (!hit) return false;
  double dv[9];
  micro_partials(*hit, alpha, beta, gamma, dv);
  for (int a = 0; a < 3; ++a) {
    const int node = hit->id[a];
    if (node < 0 || node >= static_cast<int>(dm.size())) throw std::invalid_argument("index");
    dm[static_cast<size_t>(node)] += scale * dv[a];
    const std::vector<GradientColumn>& cols = jac[static_cast<size_t>(node)];
    for (size_t c = 0; c < cols.size(); ++c) {
      const int j = cols[c].index;
      dm[static_cast<size_t>(j)] += scale * (dv[3 + 2 * a] * cols[c].dgy + dv[4 + 2 * a] * cols[c].dgz);
    }
  }
  return true;
}
bool Field::directional_value(int tri, double y, double z, const std::vector<std::vector<GradientColumn>>& jac,
                              const std::vector<double>& dm, double& out) const {
  if (tri < 0 || tri >= static_cast<int>(data_->tri.size())) throw std::invalid_argument("index");
  if (dm.size() != jac.size()) throw std::invalid_argument("size");
  const std::vector<Micro>& ms = data_->tri[static_cast<size_t>(tri)];
  const Micro* hit = nullptr;
  double alpha = 0, beta = 0, gamma = 0;
  for (size_t i = 0; i < ms.size(); ++i) {
    const Micro& u = ms[i];
    const P2 d{y - u.A.y, z - u.A.z};
    const P2 ba = sub(u.B, u.A);
    const P2 ca = sub(u.C, u.A);
    const double bt = cross(d, ca) / u.det;
    const double gm = cross(ba, d) / u.det;
    const double al = 1.0 - bt - gm;
    const double eps = 1e-8;
    if (al < -eps || bt < -eps || gm < -eps) continue;
    hit = &u;
    alpha = al;
    beta = bt;
    gamma = gm;
    break;
  }
  if (!hit) return false;
  double dv[9];
  micro_partials(*hit, alpha, beta, gamma, dv);
  double acc = 0.0;
  for (int a = 0; a < 3; ++a) {
    const int node = hit->id[a];
    if (node < 0 || node >= static_cast<int>(dm.size())) throw std::invalid_argument("index");
    acc += dv[a] * dm[static_cast<size_t>(node)];
    const std::vector<GradientColumn>& cols = jac[static_cast<size_t>(node)];
    for (size_t c = 0; c < cols.size(); ++c) {
      const int j = cols[c].index;
      if (j < 0 || j >= static_cast<int>(dm.size())) throw std::invalid_argument("index");
      acc += (dv[3 + 2 * a] * cols[c].dgy + dv[4 + 2 * a] * cols[c].dgz) * dm[static_cast<size_t>(j)];
    }
  }
  out = acc;
  return true;
}
int Field::local_patch_at(int tri,double y,double z) const {
  const auto& patches=data_->tri.at(tri);
  double value;
  for(std::size_t i=0;i<patches.size();++i) if(on_micro(patches[i],y,z,value))
    return static_cast<int>(i);
  return -1;
}
std::vector<PSLocalPatch> Field::local_patches() const {
  std::vector<PSLocalPatch> out;
  out.reserve(data_->tri.size()*6);
  for(size_t t=0;t<data_->tri.size();++t) for(const Micro& u:data_->tri[t]) {
    PSLocalPatch patch;patch.parent=static_cast<int>(t);patch.area=u.area;
    patch.origin={{u.A.y,u.A.z}};
    for(int i=0;i<3;++i)patch.id[i]=u.id[i];
    const P2 ba=sub(u.B,u.A),ca=sub(u.C,u.A);
    patch.ds={{ca.z/u.det,-ca.y/u.det}};
    patch.dt={{-ba.z/u.det,ba.y/u.det}};
    double a[9],b[9],c[9],ab[9],ac[9],bc[9];
    micro_partials(u,1,0,0,a);micro_partials(u,0,1,0,b);micro_partials(u,0,0,1,c);
    micro_partials(u,.5,.5,0,ab);micro_partials(u,.5,0,.5,ac);micro_partials(u,0,.5,.5,bc);
    for(int j=0;j<9;++j) {
      patch.polynomial[0][j]=a[j];
      patch.polynomial[1][j]=4*ab[j]-3*a[j]-b[j];
      patch.polynomial[2][j]=4*ac[j]-3*a[j]-c[j];
      patch.polynomial[3][j]=2*(a[j]+b[j]-2*ab[j]);
      patch.polynomial[4][j]=4*(bc[j]-ab[j]-ac[j]+a[j]);
      patch.polynomial[5][j]=2*(a[j]+c[j]-2*ac[j]);
    }
    out.push_back(patch);
  }
  return out;
}
double Field::roughness(double length_m, double weight_y, double weight_z) const {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  double phi = 0.0;
  const double l2 = length_m * length_m;
  for (size_t t = 0; t < data_->tri.size(); ++t) {
    const std::vector<Micro>& ms = data_->tri[t];
    for (size_t i = 0; i < ms.size(); ++i) {
      const Micro& u = ms[i];
      phi += l2 * u.area * (weight_y * weight_y * u.myy * u.myy + weight_z * weight_z * u.mzz * u.mzz);
    }
  }
  return phi;
}
}
