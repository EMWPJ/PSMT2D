// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/forward.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/piecewise.hpp"
#include <sys/stat.h>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
namespace {
bool ensure_dir(const std::string& path) {
  if (mkdir(path.c_str(), 0755) == 0 || errno == EEXIST) return true;
  return false;
}
std::vector<double> parse_freqs(const std::string& text) {
  std::vector<double> freqs;
  std::stringstream in(text);
  std::string item;
  while (std::getline(in, item, ',')) {
    if (item.empty()) continue;
    char* end = nullptr;
    const double v = std::strtod(item.c_str(), &end);
    if (end == item.c_str() || *end != '\0' || !(v > 0.0)) return {};
    freqs.push_back(v);
  }
  return freqs;
}
}
int main(int argc, char** argv) {
  bool tipper = false;
  bool tm = true;
  bool hp3 = false;
  std::string blocks_path;
  std::string dp1_path;
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tipper") tipper = true;
    else if (a == "--no-tm") tm = false;
    else if (a == "--hp3") hp3 = true;
    else if (a == "--blocks") {
      if (i + 1 >= argc) {
        std::cerr << "missing block file\n";
        return 2;
      }
      blocks_path = argv[++i];
    } else if (a == "--dp1") {
      if (i + 1 >= argc) {
        std::cerr << "missing DP1 coefficients\n";
        return 2;
      }
      dp1_path = argv[++i];
    } else args.push_back(a);
  }
  if (args.size() != 3) {
    std::cerr << "Usage: inv2d_synth <mesh> <out.dat> <f1,f2,...> [--tipper] [--no-tm] [--blocks file] [--dp1 coeffs]\n";
    return 2;
  }
  if (!blocks_path.empty() && !dp1_path.empty()) {
    std::cerr << "blocks and DP1 coefficients cannot be combined\n";
    return 2;
  }
  const char* env = std::getenv("INV2D_MT2D_LIB");
  if (env == nullptr || env[0] == '\0') {
    std::cerr << "INV2D_MT2D_LIB environment variable not set\n";
    return 2;
  }
  inv2d::ForwardMesh mesh;
  std::string error;
  if (!inv2d::read_mesh(args[0], mesh, error)) {
    std::cerr << error << "\n";
    return 1;
  }
  const std::vector<double> freqs = parse_freqs(args[2]);
  if (freqs.empty()) {
    std::cerr << "failed to parse frequency\n";
    return 1;
  }
  const std::string work = args[1] + ".work";
  if (!ensure_dir(work)) {
    std::cerr << "failed to create working directory\n";
    return 2;
  }
  inv2d::ForwardRequest req;
  req.lib_path = env;
  req.work_dir = work;
  if (hp3) req.forward_discretization = "hp3";
  std::vector<inv2d::RectBlock> blocks;
  if (!blocks_path.empty()) {
    std::ifstream in(blocks_path);
    if (!in) {
      std::cerr << "failed to read block file\n";
      return 1;
    }
    std::string line;
    bool have_bg = false;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream row(line);
      std::string key;
      row >> key;
      if (key == "background") {
        double rho = 0;
        row >> rho;
        if (!(rho > 0.0)) {
          std::cerr << "background resistivity must be positive\n";
          return 1;
        }
        req.background_rho = rho;
        req.side_sigma = 1.0 / rho;
        have_bg = true;
        continue;
      }
      std::stringstream nums(line);
      inv2d::RectBlock block;
      nums >> block.y0 >> block.y1 >> block.z0 >> block.z1 >> block.rho;
      if (!nums || !(block.rho > 0.0)) {
        std::cerr << "failed to parse block line\n";
        return 1;
      }
      blocks.push_back(block);
    }
    if (!have_bg || blocks.empty()) {
      std::cerr << "block file requires background and at least one block\n";
      return 1;
    }
    req.geometric_sigma = true;
    req.blocks = blocks.data();
    req.nblock = static_cast<int>(blocks.size());
  }
  std::vector<double> dp1_m;
  if (!dp1_path.empty()) {
    if (!inv2d::read_log10_table(dp1_path, dp1_m, error)) {
      std::cerr << (error.empty() ? "failed to read DP1 coefficients" : error) << "\n";
      return 1;
    }
    int n_earth = 0;
    for (size_t t = 0; t < mesh.attr.size(); ++t)
      if (mesh.attr[t] >= 0) ++n_earth;
    if (static_cast<int>(dp1_m.size()) != 3 * n_earth) {
      std::cerr << "DP1 coefficient count does not match earth triangles\n";
      return 1;
    }
    req.geometric_sigma = false;
    req.dp1_log10 = dp1_m.data();
    req.dp1_n = static_cast<int>(dp1_m.size());
  }
  std::vector<inv2d::Prediction> pred;
  const int rc = inv2d::run_forward(mesh, freqs, req, pred, error);
  if (rc != 0) {
    std::cerr << error << "\n";
    return 2;
  }
  const int nstat = static_cast<int>(mesh.station.size());
  if (nstat < 1 || static_cast<int>(pred.size()) != nstat * static_cast<int>(freqs.size())) {
    std::cerr << "station count mismatch\n";
    return 2;
  }
  std::ofstream out(args[1]);
  if (!out) {
    std::cerr << "failed to write observation file\n";
    return 2;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << "> Off_Diagonal_Rho_Phase\n> exp(+iwt)\n> ohm-m\n> 0.0\n> 0.0 0.0\n> 4 " << nstat << "\n";
  for (int f = 0; f < static_cast<int>(freqs.size()); ++f) {
    const double period = 1.0 / freqs[static_cast<size_t>(f)];
    for (int s = 0; s < nstat; ++s) {
      const inv2d::Prediction& p = pred[static_cast<size_t>(f * nstat + s)];
      const std::string site = "s" + std::to_string(s);
      out << period << " " << site << " 0 0 " << p.y_m << " 0 0 RHOXY " << p.rho_te << " " << 0.05 * p.rho_te << "\n";
      out << period << " " << site << " 0 0 " << p.y_m << " 0 0 PHSXY " << p.phase_te << " 2.9\n";
      if (tm) {
        out << period << " " << site << " 0 0 " << p.y_m << " 0 0 RHOYX " << p.rho_tm << " " << 0.05 * p.rho_tm << "\n";
        out << period << " " << site << " 0 0 " << p.y_m << " 0 0 PHSYX " << p.phase_tm << " 2.9\n";
      }
    }
  }
  if (tipper) {
    out << "> Full_Vertical_Components\n> exp(+iwt)\n> []\n> 0.0\n> 0.0 0.0\n> 4 " << nstat << "\n";
    for (int f = 0; f < static_cast<int>(freqs.size()); ++f) {
      const double period = 1.0 / freqs[static_cast<size_t>(f)];
      for (int s = 0; s < nstat; ++s) {
        const inv2d::Prediction& p = pred[static_cast<size_t>(f * nstat + s)];
        out << period << " s" << s << " 0 0 " << p.y_m << " 0 0 TY " << p.tipper_re << " " << p.tipper_im << " 0.02\n";
      }
    }
  }
  std::cout << "stations " << nstat << " freqs " << freqs.size() << "\n";
  return 0;
}
