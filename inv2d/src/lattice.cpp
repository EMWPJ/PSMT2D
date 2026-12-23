// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/lattice.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
namespace inv2d {
namespace {
bool finite_pos(double v) { return std::isfinite(v) && v > 0.0; }
}
bool lattice_valid(const Lattice& lat, std::string& error) {
  if (!(lat.y1 > lat.y0) || !(lat.z1 > lat.z0)) {
    error = "lattice domain has zero area";
    return false;
  }
  if (lat.ny < 3 || lat.nz < 3) {
    error = "lattice must be at least 3x3";
    return false;
  }
  if (!finite_pos(lat.background_rho)) {
    error = "lattice background resistivity must be positive";
    return false;
  }
  if (static_cast<int>(lat.log10_rho.size()) != lat.ny * lat.nz) {
    error = "lattice resistivity count mismatch";
    return false;
  }
  for (size_t i = 0; i < lat.log10_rho.size(); ++i) {
    if (!std::isfinite(lat.log10_rho[i])) {
      error = "lattice resistivity is non-finite";
      return false;
    }
  }
  error.clear();
  return true;
}
int lattice_cell(const Lattice& lat, double y, double z) {
  if (!(lat.ny > 0) || !(lat.nz > 0)) return -1;
  if (!(lat.y1 > lat.y0) || !(lat.z1 > lat.z0)) return -1;
  if (y < lat.y0 || y > lat.y1 || z < lat.z0 || z > lat.z1) return -1;
  const double dy = (lat.y1 - lat.y0) / static_cast<double>(lat.ny);
  const double dz = (lat.z1 - lat.z0) / static_cast<double>(lat.nz);
  const double scale = std::max(1.0, std::max(std::abs(lat.y0), std::max(std::abs(lat.y1),
                                                                         std::max(std::abs(lat.z0), std::abs(lat.z1)))));
  const double tol = 1e-12 * scale;
  int iy = static_cast<int>(std::floor((y - lat.y0) / dy));
  int iz = static_cast<int>(std::floor((z - lat.z0) / dz));
  if (iy > 0 && iy < lat.ny && y <= lat.y0 + static_cast<double>(iy) * dy + tol) --iy;
  if (iz > 0 && iz < lat.nz && z <= lat.z0 + static_cast<double>(iz) * dz + tol) --iz;
  if (iy >= lat.ny) iy = lat.ny - 1;
  if (iz >= lat.nz) iz = lat.nz - 1;
  if (iy < 0) iy = 0;
  if (iz < 0) iz = 0;
  return iz * lat.ny + iy;
}
bool lattice_blocks(const Lattice& lat, std::vector<RectBlock>& blocks, std::string& error) {
  if (!lattice_valid(lat, error)) return false;
  const double dy = (lat.y1 - lat.y0) / static_cast<double>(lat.ny);
  const double dz = (lat.z1 - lat.z0) / static_cast<double>(lat.nz);
  blocks.resize(static_cast<size_t>(lat.ny * lat.nz));
  for (int iz = 0; iz < lat.nz; ++iz) {
    for (int iy = 0; iy < lat.ny; ++iy) {
      const int id = iz * lat.ny + iy;
      RectBlock& b = blocks[static_cast<size_t>(id)];
      b.y0 = lat.y0 + static_cast<double>(iy) * dy;
      b.y1 = lat.y0 + static_cast<double>(iy + 1) * dy;
      b.z0 = lat.z0 + static_cast<double>(iz) * dz;
      b.z1 = lat.z0 + static_cast<double>(iz + 1) * dz;
      const double rho = std::pow(10.0, lat.log10_rho[static_cast<size_t>(id)]);
      if (!(rho > 0.0) || !std::isfinite(rho)) {
        error = "lattice resistivity must be positive";
        return false;
      }
      b.rho = rho;
    }
  }
  error.clear();
  return true;
}
bool cut_lattice_triangle(const Lattice& lat, const RectBlock* blocks, double y0, double z0, double y1, double z1,
                          double y2, double z2, std::vector<CutSample>& samples, std::string& error) {
  samples.clear();
  if (!(lat.ny > 0) || !(lat.nz > 0) || !(lat.y1 > lat.y0) || !(lat.z1 > lat.z0)) {
    error = "lattice domain has zero area";
    return false;
  }
  if (!(lat.background_rho > 0.0) || blocks == nullptr) {
    error = "no blocks provided";
    return false;
  }
  const double ymin = std::min(y0, std::min(y1, y2));
  const double ymax = std::max(y0, std::max(y1, y2));
  const double zmin = std::min(z0, std::min(z1, z2));
  const double zmax = std::max(z0, std::max(z1, z2));
  const double scale = std::max(1.0, std::max(std::abs(ymin), std::max(std::abs(ymax), std::max(std::abs(zmin), std::abs(zmax)))));
  const double tol = 1e-9 * scale;
  const double background = 1.0 / lat.background_rho;
  if (ymax < lat.y0 || ymin > lat.y1 || zmax < lat.z0 || zmin > lat.z1) {
    return gauss_on_triangle(y0, z0, y1, z1, y2, z2, background, samples, error);
  }
  const double dy = (lat.y1 - lat.y0) / static_cast<double>(lat.ny);
  const double dz = (lat.z1 - lat.z0) / static_cast<double>(lat.nz);
  int iy0 = static_cast<int>(std::floor((ymin - tol - lat.y0) / dy));
  int iy1 = static_cast<int>(std::floor((ymax + tol - lat.y0) / dy));
  int iz0 = static_cast<int>(std::floor((zmin - tol - lat.z0) / dz));
  int iz1 = static_cast<int>(std::floor((zmax + tol - lat.z0) / dz));
  if (iy0 < 0) iy0 = 0;
  if (iz0 < 0) iz0 = 0;
  if (iy1 >= lat.ny) iy1 = lat.ny - 1;
  if (iz1 >= lat.nz) iz1 = lat.nz - 1;
  if (iy1 < iy0 || iz1 < iz0) {
    return gauss_on_triangle(y0, z0, y1, z1, y2, z2, background, samples, error);
  }
  std::vector<RectBlock> local;
  local.reserve(static_cast<size_t>(iy1 - iy0 + 1) * static_cast<size_t>(iz1 - iz0 + 1));
  for (int iz = iz0; iz <= iz1; ++iz) {
    for (int iy = iy0; iy <= iy1; ++iy) local.push_back(blocks[static_cast<size_t>(iz * lat.ny + iy)]);
  }
  return cut_triangle(y0, z0, y1, z1, y2, z2, local.data(), static_cast<int>(local.size()), lat.background_rho, samples,
                      error);
}
bool lattice_refine(const Lattice& src, Lattice& dst, std::string& error) {
  if (!lattice_valid(src, error)) return false;
  Lattice out;
  out.y0 = src.y0;
  out.y1 = src.y1;
  out.z0 = src.z0;
  out.z1 = src.z1;
  out.ny = src.ny * 2;
  out.nz = src.nz * 2;
  out.background_rho = src.background_rho;
  out.log10_rho.assign(static_cast<size_t>(out.ny * out.nz), 0.0);
  for (int iz = 0; iz < out.nz; ++iz) {
    for (int iy = 0; iy < out.ny; ++iy) {
      const int parent = (iz / 2) * src.ny + (iy / 2);
      out.log10_rho[static_cast<size_t>(iz * out.ny + iy)] = src.log10_rho[static_cast<size_t>(parent)];
    }
  }
  dst = out;
  error.clear();
  return true;
}
bool read_lattice_rho(const std::string& path, Lattice& lat, std::string& error) {
  std::ifstream in(path);
  if (!in) {
    error = "failed to open parameter lattice file";
    return false;
  }
  int ny = 0, nz = 0;
  double y0 = 0, y1 = 0, z0 = 0, z1 = 0, bg = 0;
  in >> ny >> nz >> y0 >> y1 >> z0 >> z1 >> bg;
  if (!in) {
    error = "failed to read lattice header";
    return false;
  }
  auto near = [](double a, double b) {
    return std::abs(a - b) <= 1e-8 * std::max(1.0, std::max(std::abs(a), std::abs(b)));
  };
  if (ny != lat.ny || nz != lat.nz || !near(y0, lat.y0) || !near(y1, lat.y1) || !near(z0, lat.z0) || !near(z1, lat.z1)) {
    error = "lattice and initial model mismatch";
    return false;
  }
  std::vector<double> m(static_cast<size_t>(ny * nz));
  for (size_t i = 0; i < m.size(); ++i) {
    in >> m[i];
    if (!in || !std::isfinite(m[i])) {
      error = "failed to read lattice resistivity";
      return false;
    }
  }
  lat.background_rho = bg;
  lat.log10_rho.swap(m);
  if (!lattice_valid(lat, error)) return false;
  error.clear();
  return true;
}
bool write_lattice(const std::string& path, const Lattice& lat, std::string& error) {
  if (!lattice_valid(lat, error)) return false;
  std::ofstream out(path);
  if (!out) {
    error = "failed to write parameter lattice";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << lat.ny << " " << lat.nz << "\n";
  out << lat.y0 << " " << lat.y1 << " " << lat.z0 << " " << lat.z1 << " " << lat.background_rho << "\n";
  for (size_t i = 0; i < lat.log10_rho.size(); ++i) {
    out << lat.log10_rho[i] << "\n";
  }
  if (!out) {
    error = "failed to write parameter lattice";
    return false;
  }
  error.clear();
  return true;
}
void lattice_curvature(const Lattice& lat, const std::vector<double>& m, double length_m, double weight_y,
                       double weight_z, double& phi_m, std::vector<double>& grad, std::vector<double>* diag) {
  const int ny = lat.ny;
  const int nz = lat.nz;
  const int n = ny * nz;
  phi_m = 0.0;
  grad.assign(static_cast<size_t>(n), 0.0);
  if (diag != nullptr) diag->assign(static_cast<size_t>(n), 0.0);
  if (static_cast<int>(m.size()) != n || ny < 3 || nz < 3 || !(length_m > 0.0)) return;
  const double dy = (lat.y1 - lat.y0) / static_cast<double>(ny);
  const double dz = (lat.z1 - lat.z0) / static_cast<double>(nz);
  const double area = dy * dz;
  const double l2 = length_m * length_m;
  const double sy = 1.0 / (dy * dy);
  const double sz = 1.0 / (dz * dz);
  auto add = [&](int id, int ip, int im, double s, double weight) {
    const double d2 = s * (m[static_cast<size_t>(ip)] - 2.0 * m[static_cast<size_t>(id)] + m[static_cast<size_t>(im)]);
    const double c = 2.0 * l2 * area * weight * weight;
    phi_m += 0.5 * c * d2 * d2;
    const double g = c * d2 * s;
    grad[static_cast<size_t>(ip)] += g;
    grad[static_cast<size_t>(id)] += -2.0 * g;
    grad[static_cast<size_t>(im)] += g;
    if (diag != nullptr) {
      const double h = c * s * s;
      (*diag)[static_cast<size_t>(ip)] += h;
      (*diag)[static_cast<size_t>(id)] += 4.0 * h;
      (*diag)[static_cast<size_t>(im)] += h;
    }
  };
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 1; iy + 1 < ny; ++iy) {
      const int id = iz * ny + iy;
      add(id, id + 1, id - 1, sy, weight_y);
    }
  }
  for (int iy = 0; iy < ny; ++iy) {
    for (int iz = 1; iz + 1 < nz; ++iz) {
      const int id = iz * ny + iy;
      add(id, id + ny, id - ny, sz, weight_z);
    }
  }
}
}
