// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/imprint.hpp"
#include "inv2d/meshio.hpp"
#include <iostream>
#include <string>
int main(int argc, char** argv) {
  bool lowpass = false;
  bool bounded_ps = false;
  int arg0 = 1;
  if (argc == 5 && std::string(argv[1]) == "--lowpass") {
    lowpass = true;
    arg0 = 2;
  } else if (argc == 5 && std::string(argv[1]) == "--bounded-ps") {
    bounded_ps = true;
    arg0 = 2;
  }
  if (arg0 + 3 != argc) {
    std::cerr << "Usage: inv2d_imprint [--lowpass|--bounded-ps] <src_mesh> <dst_mesh> <out_mesh>\n";
    return 1;
  }
  inv2d::ForwardMesh src;
  inv2d::ForwardMesh dst;
  std::string error;
  if (!inv2d::read_mesh(argv[arg0], src, error)) {
    std::cerr << error << "\n";
    return 2;
  }
  if (!inv2d::read_mesh(argv[arg0 + 1], dst, error)) {
    std::cerr << error << "\n";
    return 2;
  }
  if (lowpass && !inv2d::lowpass_log10(src, 0.01, 100000.0, error)) {
    std::cerr << error << "\n";
    return 2;
  }
  if (!inv2d::imprint_log10(src, dst, 0.01, 100000.0, error, bounded_ps)) {
    std::cerr << error << "\n";
    return 2;
  }
  if (!inv2d::write_mesh(argv[arg0 + 2], dst, error)) {
    std::cerr << error << "\n";
    return 2;
  }
  return 0;
}
