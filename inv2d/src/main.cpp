// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert.hpp"
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {
bool file_exists(const std::string& p) {
  struct stat st;
  return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string resolve_default_fwd_lib(const char* argv0) {
  if (!argv0 || argv0[0] == '\0') return std::string();
  std::string exe(argv0);
  const size_t slash = exe.find_last_of('/');
  const std::string dir = (slash == std::string::npos) ? std::string(".") : exe.substr(0, slash);
#if defined(__APPLE__)
  const std::vector<std::string> exts = {"dylib", "so"};
#else
  const std::vector<std::string> exts = {"so", "dylib"};
#endif
  for (const std::string& ext : exts) {
    const std::vector<std::string> cands = {
        dir + "/../psmt2d_fwd/libpsmt2d_fwd." + ext,
        dir + "/../lib/libpsmt2d_fwd." + ext,
        dir + "/libpsmt2d_fwd." + ext,
    };
    for (const std::string& c : cands) {
      if (file_exists(c)) return c;
    }
  }
  return std::string();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: inv2d <control_file>\n";
    return 2;
  }
  const char* env = std::getenv("INV2D_MT2D_LIB");
  if (env == nullptr || env[0] == '\0') env = std::getenv("PSMT2D_FWD_LIB");
  std::string lib_path = (env != nullptr && env[0] != '\0') ? std::string(env) : resolve_default_fwd_lib(argv[0]);
  try {
    inv2d::InvertStatus status;
    const int code = inv2d::invert_control(argv[1], lib_path, status);
    if (code == 0) {
      std::cout << status.stop << "\nrms " << status.rms << "\n";
    } else if (!status.message.empty()) {
      std::cerr << status.message << "\n";
    }
    return code;
  } catch (const std::exception& ex) {
    std::cerr << "Fatal error: " << ex.what() << "\n";
    return 2;
  } catch (...) {
    std::cerr << "Fatal error: unknown exception\n";
    return 2;
  }
}
