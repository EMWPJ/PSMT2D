// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/curvature.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
namespace inv2d {
namespace {
const double kInside = 1e-8;
double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
bool barycentric(const Mesh& mesh, int tri, double y, double z, double w[3]) {
  const int i0 = mesh.tri[static_cast<size_t>(3 * tri)];
  const int i1 = mesh.tri[static_cast<size_t>(3 * tri + 1)];
  const int i2 = mesh.tri[static_cast<size_t>(3 * tri + 2)];
  const double y0 = mesh.y[static_cast<size_t>(i0)];
  const double z0 = mesh.z[static_cast<size_t>(i0)];
  const double y1 = mesh.y[static_cast<size_t>(i1)];
  const double z1 = mesh.z[static_cast<size_t>(i1)];
  const double y2 = mesh.y[static_cast<size_t>(i2)];
  const double z2 = mesh.z[static_cast<size_t>(i2)];
  const double det = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0);
  if (!(std::abs(det) > 0.0)) return false;
  w[0] = ((y1 - y) * (z2 - z) - (z1 - z) * (y2 - y)) / det;
  w[1] = ((y2 - y) * (z0 - z) - (z2 - z) * (y0 - y)) / det;
  w[2] = 1.0 - w[0] - w[1];
  return std::isfinite(w[0]) && std::isfinite(w[1]) && std::isfinite(w[2]);
}
bool inside(const double w[3]) {
  return w[0] >= -kInside && w[1] >= -kInside && w[2] >= -kInside;
}
void clamp_weights(double w[3]) {
  for (int k = 0; k < 3; ++k) {
    if (w[k] < 0.0) w[k] = 0.0;
  }
  const double s = w[0] + w[1] + w[2];
  if (s > 0.0) {
    for (int k = 0; k < 3; ++k) w[k] /= s;
  }
}
void segment_closest(double py, double pz, double ay, double az, double by, double bz, double& qy, double& qz) {
  const double abx = by - ay;
  const double abz = bz - az;
  const double len2 = abx * abx + abz * abz;
  double t = 0;
  if (len2 > 0.0) t = ((py - ay) * abx + (pz - az) * abz) / len2;
  if (t < 0.0) t = 0.0;
  else if (t > 1.0) t = 1.0;
  qy = ay + t * abx;
  qz = az + t * abz;
}
bool project_weights(const Mesh& mesh, int tri, double y, double z, double w[3]) {
  const int id[3] = {mesh.tri[static_cast<size_t>(3 * tri)], mesh.tri[static_cast<size_t>(3 * tri + 1)],
                     mesh.tri[static_cast<size_t>(3 * tri + 2)]};
  double best = std::numeric_limits<double>::infinity();
  double qy = mesh.y[static_cast<size_t>(id[0])];
  double qz = mesh.z[static_cast<size_t>(id[0])];
  for (int e = 0; e < 3; ++e) {
    const int a = id[e];
    const int b = id[(e + 1) % 3];
    double ey, ez;
    segment_closest(y, z, mesh.y[static_cast<size_t>(a)], mesh.z[static_cast<size_t>(a)],
                    mesh.y[static_cast<size_t>(b)], mesh.z[static_cast<size_t>(b)], ey, ez);
    const double dy = y - ey;
    const double dz = z - ez;
    const double d2 = dy * dy + dz * dz;
    if (d2 < best) {
      best = d2;
      qy = ey;
      qz = ez;
    }
  }
  if (!barycentric(mesh, tri, qy, qz, w)) return false;
  clamp_weights(w);
  return w[0] + w[1] + w[2] > 0.0;
}
struct Row {
  int v[3];
  double w[3];
};
bool locate_all(const Mesh& src, const Mesh& dst, std::vector<Row>& rows, std::string& error) {
  const int ntri = static_cast<int>(src.tri.size() / 3);
  const int nd = static_cast<int>(dst.y.size());
  if (ntri < 1 || nd < 1 || src.y.size() != src.z.size()) {
    error = "curvature prolongation failed";
    return false;
  }
  rows.resize(static_cast<size_t>(nd));
  for (int i = 0; i < nd; ++i) {
    const double y = dst.y[static_cast<size_t>(i)];
    const double z = dst.z[static_cast<size_t>(i)];
    int hit = -1;
    double w[3] = {0, 0, 0};
    for (int t = 0; t < ntri; ++t) {
      double tw[3];
      if (!barycentric(src, t, y, z, tw) || !inside(tw)) continue;
      hit = t;
      w[0] = tw[0];
      w[1] = tw[1];
      w[2] = tw[2];
      clamp_weights(w);
      break;
    }
    if (hit < 0) {
      double best = std::numeric_limits<double>::infinity();
      for (int t = 0; t < ntri; ++t) {
        double tw[3];
        if (!project_weights(src, t, y, z, tw)) continue;
        const int a = src.tri[static_cast<size_t>(3 * t)];
        const int b = src.tri[static_cast<size_t>(3 * t + 1)];
        const int c = src.tri[static_cast<size_t>(3 * t + 2)];
        const double py = tw[0] * src.y[static_cast<size_t>(a)] + tw[1] * src.y[static_cast<size_t>(b)] +
                          tw[2] * src.y[static_cast<size_t>(c)];
        const double pz = tw[0] * src.z[static_cast<size_t>(a)] + tw[1] * src.z[static_cast<size_t>(b)] +
                          tw[2] * src.z[static_cast<size_t>(c)];
        const double dist = (y - py) * (y - py) + (z - pz) * (z - pz);
        if (dist < best) {
          best = dist;
          hit = t;
          w[0] = tw[0];
          w[1] = tw[1];
          w[2] = tw[2];
        }
      }
    }
    if (hit < 0) {
      error = "curvature prolongation failed";
      return false;
    }
    Row row;
    for (int k = 0; k < 3; ++k) {
      row.v[k] = src.tri[static_cast<size_t>(3 * hit + k)];
      row.w[k] = w[k];
      if (row.v[k] < 0 || row.v[k] >= static_cast<int>(src.y.size())) {
        error = "curvature prolongation failed";
        return false;
      }
    }
    rows[static_cast<size_t>(i)] = row;
  }
  return true;
}
void apply_p(const std::vector<Row>& rows, const std::vector<double>& z, std::vector<double>& out) {
  out.assign(rows.size(), 0.0);
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = rows[i];
    out[i] = r.w[0] * z[static_cast<size_t>(r.v[0])] + r.w[1] * z[static_cast<size_t>(r.v[1])] +
             r.w[2] * z[static_cast<size_t>(r.v[2])];
  }
}
void apply_pt(const std::vector<Row>& rows, int nc, const std::vector<double>& fz, std::vector<double>& out) {
  out.assign(static_cast<size_t>(nc), 0.0);
  for (size_t i = 0; i < rows.size(); ++i) {
    const Row& r = rows[i];
    out[static_cast<size_t>(r.v[0])] += r.w[0] * fz[i];
    out[static_cast<size_t>(r.v[1])] += r.w[1] * fz[i];
    out[static_cast<size_t>(r.v[2])] += r.w[2] * fz[i];
  }
}
bool solve_ptp(const std::vector<Row>& rows, int nc, const std::vector<double>& b, std::vector<double>& z) {
  z.assign(static_cast<size_t>(nc), 0.0);
  std::vector<double> r = b;
  std::vector<double> p = b;
  std::vector<double> fz, ap;
  double rr = dot(r, r);
  const double b2 = rr;
  if (!(b2 > 0.0)) return true;
  const double tol = 1e-14 * b2;
  for (int it = 0; it < 4 * nc + 40; ++it) {
    apply_p(rows, p, fz);
    apply_pt(rows, nc, fz, ap);
    const double den = dot(p, ap);
    if (!(den > 0.0) || !std::isfinite(den)) return false;
    const double alpha = rr / den;
    for (int i = 0; i < nc; ++i) z[static_cast<size_t>(i)] += alpha * p[static_cast<size_t>(i)];
    for (int i = 0; i < nc; ++i) r[static_cast<size_t>(i)] -= alpha * ap[static_cast<size_t>(i)];
    const double rr2 = dot(r, r);
    if (!(rr2 > tol) || !std::isfinite(rr2)) return true;
    const double beta = rr2 / rr;
    for (int i = 0; i < nc; ++i)
      p[static_cast<size_t>(i)] = r[static_cast<size_t>(i)] + beta * p[static_cast<size_t>(i)];
    rr = rr2;
  }
  return rr <= 1e-8 * b2;
}
bool transfer_covector(const std::vector<Row>& rows, int nc, const std::vector<double>& src_s,
                       const std::vector<double>& src_g, const std::vector<double>& dst_s, std::vector<double>& dst_g) {
  const double ys = dot(src_g, src_s);
  std::vector<double> z;
  if (!solve_ptp(rows, nc, src_g, z)) return false;
  apply_p(rows, z, dst_g);
  const double ys2 = dot(dst_g, dst_s);
  if (!std::isfinite(ys2)) return false;
  const double scale = std::max(std::abs(ys), 1e-8);
  return std::abs(ys2 - ys) <= 1e-6 * scale;
}
}
bool write_curvature(const std::string& path, const Mesh& earth, const std::vector<SecantPair>& pairs,
                     std::string& error, bool log10_coordinates) {
  error.clear();
  if (earth.y.size() != earth.z.size() || earth.tri.size() % 3 != 0) {
    error = "failed to write curvature file";
    return false;
  }
  const int nd = static_cast<int>(earth.y.size());
  for (size_t p = 0; p < pairs.size(); ++p) {
    if (static_cast<int>(pairs[p].s.size()) != nd || static_cast<int>(pairs[p].dg.size()) != nd) {
      error = "failed to write curvature file";
      return false;
    }
    if (pairs[p].split && (static_cast<int>(pairs[p].dg_data.size()) != nd ||
                           static_cast<int>(pairs[p].dg_model.size()) != nd)) {
      error = "failed to write curvature file";
      return false;
    }
  }
  std::ofstream out(path);
  if (!out) {
    error = "failed to write curvature file";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << "# inv2d curvature 2" << (log10_coordinates ? " log10_rho" : "") << "\n";
  out << nd << " " << static_cast<int>(earth.tri.size() / 3) << " " << static_cast<int>(pairs.size()) << "\n";
  for (int i = 0; i < nd; ++i) out << earth.y[static_cast<size_t>(i)] << " " << earth.z[static_cast<size_t>(i)] << "\n";
  for (size_t t = 0; t < earth.tri.size(); t += 3) {
    out << earth.tri[t] << " " << earth.tri[t + 1] << " " << earth.tri[t + 2] << "\n";
  }
  const std::vector<double> zeros(static_cast<size_t>(nd), 0.0);
  auto write_row = [&](const std::vector<double>& v) {
    for (int i = 0; i < nd; ++i) out << v[static_cast<size_t>(i)] << (i + 1 == nd ? "\n" : " ");
  };
  for (size_t p = 0; p < pairs.size(); ++p) {
    const SecantPair& sp = pairs[p];
    out << (sp.split ? 1 : 0) << " " << sp.rho << " " << (sp.split ? sp.lambda : 0.0) << "\n";
    write_row(sp.s);
    write_row(sp.dg);
    write_row(sp.split ? sp.dg_data : zeros);
    write_row(sp.split ? sp.dg_model : zeros);
  }
  if (!out) {
    error = "failed to write curvature file";
    return false;
  }
  return true;
}
bool read_curvature(const std::string& path, Mesh& earth, std::vector<SecantPair>& pairs, std::string& error, bool log10_coordinates) {
  error.clear();
  earth = Mesh();
  pairs.clear();
  std::ifstream in(path);
  if (!in) {
    error = "failed to read curvature file";
    return false;
  }
  std::string line;
  int version = 1;
  bool file_log10 = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == '#') {
      if (line.find("curvature 2") != std::string::npos) version = 2;
      if (line.find("curvature 2 log10_rho") != std::string::npos) file_log10 = true;
      continue;
    }
    break;
  }
  if (log10_coordinates != file_log10) {
    error = "curvature file coordinates do not match unknowns";
    return false;
  }
  std::istringstream head(line);
  int nd = 0, ntri = 0, np = 0;
  if (!(head >> nd >> ntri >> np) || nd < 3 || ntri < 1 || np < 0) {
    error = "failed to read curvature file";
    return false;
  }
  earth.y.resize(static_cast<size_t>(nd));
  earth.z.resize(static_cast<size_t>(nd));
  for (int i = 0; i < nd; ++i) {
    if (!(in >> earth.y[static_cast<size_t>(i)] >> earth.z[static_cast<size_t>(i)])) {
      error = "failed to read curvature file";
      return false;
    }
  }
  earth.tri.resize(static_cast<size_t>(3 * ntri));
  for (int t = 0; t < ntri; ++t) {
    int a, b, c;
    if (!(in >> a >> b >> c)) {
      error = "failed to read curvature file";
      return false;
    }
    earth.tri[static_cast<size_t>(3 * t)] = a;
    earth.tri[static_cast<size_t>(3 * t + 1)] = b;
    earth.tri[static_cast<size_t>(3 * t + 2)] = c;
  }
  pairs.resize(static_cast<size_t>(np));
  for (int p = 0; p < np; ++p) {
    SecantPair& sp = pairs[static_cast<size_t>(p)];
    sp.s.assign(static_cast<size_t>(nd), 0.0);
    sp.dg.assign(static_cast<size_t>(nd), 0.0);
    int split_flag = 0;
    if (version >= 2) {
      if (!(in >> split_flag >> sp.rho >> sp.lambda)) {
        error = "failed to read curvature file";
        return false;
      }
      sp.split = split_flag != 0;
      sp.dg_data.assign(static_cast<size_t>(nd), 0.0);
      sp.dg_model.assign(static_cast<size_t>(nd), 0.0);
    } else if (!(in >> sp.rho)) {
      error = "failed to read curvature file";
      return false;
    }
    for (int i = 0; i < nd; ++i) {
      if (!(in >> sp.s[static_cast<size_t>(i)])) {
        error = "failed to read curvature file";
        return false;
      }
    }
    for (int i = 0; i < nd; ++i) {
      if (!(in >> sp.dg[static_cast<size_t>(i)])) {
        error = "failed to read curvature file";
        return false;
      }
    }
    if (version >= 2) {
      for (int i = 0; i < nd; ++i) {
        if (!(in >> sp.dg_data[static_cast<size_t>(i)])) {
          error = "failed to read curvature file";
          return false;
        }
      }
      for (int i = 0; i < nd; ++i) {
        if (!(in >> sp.dg_model[static_cast<size_t>(i)])) {
          error = "failed to read curvature file";
          return false;
        }
      }
      if (!sp.split) {
        sp.dg_data.clear();
        sp.dg_model.clear();
        sp.lambda = 0;
      }
    }
  }
  return true;
}
bool prolong_secants(const Mesh& src, const std::vector<SecantPair>& src_pairs, const Mesh& dst,
                     std::vector<SecantPair>& dst_pairs, std::string& error) {
  error.clear();
  dst_pairs.clear();
  const int nc = static_cast<int>(src.y.size());
  std::vector<Row> rows;
  if (!locate_all(src, dst, rows, error)) return false;
  for (size_t p = 0; p < src_pairs.size(); ++p) {
    const SecantPair& sp = src_pairs[p];
    if (static_cast<int>(sp.s.size()) != nc || static_cast<int>(sp.dg.size()) != nc) continue;
    if (sp.split && (static_cast<int>(sp.dg_data.size()) != nc || static_cast<int>(sp.dg_model.size()) != nc)) continue;
    SecantPair out;
    apply_p(rows, sp.s, out.s);
    if (!sp.split) {
      const double ys = dot(sp.dg, sp.s);
      if (!(ys > 0.0) || !std::isfinite(ys)) continue;
      std::vector<double> z;
      if (!solve_ptp(rows, nc, sp.dg, z)) continue;
      apply_p(rows, z, out.dg);
      const double ys2 = dot(out.dg, out.s);
      if (!(ys2 > 0.0) || !std::isfinite(ys2)) continue;
      if (std::abs(ys2 - ys) > 1e-6 * ys) continue;
      out.rho = 1.0 / ys2;
      dst_pairs.push_back(out);
      continue;
    }
    if (!transfer_covector(rows, nc, sp.s, sp.dg_data, out.s, out.dg_data)) continue;
    if (!transfer_covector(rows, nc, sp.s, sp.dg_model, out.s, out.dg_model)) continue;
    out.split = true;
    out.lambda = sp.lambda;
    out.dg = out.dg_data;
    for (size_t i = 0; i < out.dg.size(); ++i) out.dg[i] += sp.lambda * out.dg_model[i];
    const double ys = dot(sp.dg_data, sp.s) + sp.lambda * dot(sp.dg_model, sp.s);
    const double ys2 = dot(out.dg, out.s);
    if (!(ys > 0.0) || !(ys2 > 0.0) || !std::isfinite(ys2)) continue;
    if (std::abs(ys2 - ys) > 1e-6 * ys) continue;
    out.rho = 1.0 / ys2;
    dst_pairs.push_back(out);
  }
  return true;
}
}
