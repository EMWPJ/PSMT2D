// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/meshio.hpp"
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
namespace inv2d {
namespace {
std::string strip_cr(std::string s) {
  if (!s.empty() && s.back() == '\r') s.pop_back();
  return s;
}
bool next_body(std::istream& in, std::string& body) {
  std::string line;
  while (std::getline(in, line)) {
    line = strip_cr(line);
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    size_t b = 0;
    while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
    if (b == line.size()) continue;
    body = line.substr(b);
    return true;
  }
  return false;
}
bool parse_int(const std::string& s, int& v) {
  errno = 0;
  char* end = nullptr;
  const long x = std::strtol(s.c_str(), &end, 10);
  if (errno == ERANGE || end == s.c_str() || *end != '\0') return false;
  if (x < static_cast<long>(std::numeric_limits<int>::min()) ||
      x > static_cast<long>(std::numeric_limits<int>::max())) return false;
  v = static_cast<int>(x);
  return true;
}
bool parse_double(const std::string& s, double& v) {
  errno = 0;
  char* end = nullptr;
  const double x = std::strtod(s.c_str(), &end);
  if (errno == ERANGE || end == s.c_str() || *end != '\0' || !std::isfinite(x)) return false;
  v = x;
  return true;
}
std::vector<std::string> tokens(const std::string& line) {
  std::istringstream iss(line);
  std::vector<std::string> tok;
  std::string t;
  while (iss >> t) tok.push_back(t);
  return tok;
}
}
bool read_mesh(const std::string& path, ForwardMesh& mesh, std::string& error) {
  std::ifstream in(path);
  if (!in) {
    error = "failed to open mesh file";
    return false;
  }
  std::string body;
  if (!next_body(in, body)) {
    error = "empty mesh file";
    return false;
  }
  const auto head = tokens(body);
  int nnode = 0, ntri = 0, nstat = 0;
  if (head.size() != 3 || !parse_int(head[0], nnode) || !parse_int(head[1], ntri) || !parse_int(head[2], nstat) ||
      nnode < 3 || ntri < 1 || nstat < 1) {
    error = "failed to parse mesh header";
    return false;
  }
  ForwardMesh m;
  m.y.resize(static_cast<size_t>(nnode));
  m.z.resize(static_cast<size_t>(nnode));
  m.rho.resize(static_cast<size_t>(nnode));
  for (int i = 0; i < nnode; ++i) {
    if (!next_body(in, body)) {
      error = "insufficient mesh vertices";
      return false;
    }
    const auto tok = tokens(body);
    if (tok.size() != 3 || !parse_double(tok[0], m.y[static_cast<size_t>(i)]) ||
        !parse_double(tok[1], m.z[static_cast<size_t>(i)]) || !parse_double(tok[2], m.rho[static_cast<size_t>(i)])) {
      error = "failed to parse mesh vertex";
      return false;
    }
    if (!(m.rho[static_cast<size_t>(i)] > 0.0)) {
      error = "nodal resistivity must be positive";
      return false;
    }
  }
  m.tri.reserve(static_cast<size_t>(3 * ntri));
  m.attr.reserve(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) {
    if (!next_body(in, body)) {
      error = "insufficient mesh triangles";
      return false;
    }
    const auto tok = tokens(body);
    int a = 0, b = 0, c = 0, attr = 0;
    if (tok.size() != 4 || !parse_int(tok[0], a) || !parse_int(tok[1], b) || !parse_int(tok[2], c) ||
        !parse_int(tok[3], attr)) {
      error = "failed to parse mesh triangle";
      return false;
    }
    if (a < 0 || b < 0 || c < 0 || a >= nnode || b >= nnode || c >= nnode || a == b || b == c || a == c) {
      error = "invalid node index in mesh triangle";
      return false;
    }
    if (attr != -1 && attr != 1) {
      error = "triangle attribute must be -1 or 1";
      return false;
    }
    m.tri.push_back(a);
    m.tri.push_back(b);
    m.tri.push_back(c);
    m.attr.push_back(attr);
  }
  for (int s = 0; s < nstat; ++s) {
    if (!next_body(in, body)) {
      error = "insufficient station nodes";
      return false;
    }
    const auto tok = tokens(body);
    int id = 0;
    if (tok.size() != 1 || !parse_int(tok[0], id) || id < 0 || id >= nnode) {
      error = "invalid station node index";
      return false;
    }
    m.station.push_back(id);
  }
  mesh = m;
  error.clear();
  return true;
}
bool write_mesh(const std::string& path, const ForwardMesh& mesh, std::string& error) {
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  const int nstat = static_cast<int>(mesh.station.size());
  if (nnode < 3 || static_cast<int>(mesh.z.size()) != nnode || static_cast<int>(mesh.rho.size()) != nnode ||
      static_cast<int>(mesh.tri.size()) != 3 * ntri || ntri < 1 || nstat < 1) {
    error = "mesh content mismatch";
    return false;
  }
  std::ofstream out(path);
  if (!out) {
    error = "failed to write mesh file";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(16);
  out << "# inv2d mesh 1\n";
  out << nnode << " " << ntri << " " << nstat << "\n";
  for (int i = 0; i < nnode; ++i) {
    out << mesh.y[static_cast<size_t>(i)] << " " << mesh.z[static_cast<size_t>(i)] << " "
        << mesh.rho[static_cast<size_t>(i)] << "\n";
  }
  for (int t = 0; t < ntri; ++t) {
    out << mesh.tri[static_cast<size_t>(3 * t)] << " " << mesh.tri[static_cast<size_t>(3 * t + 1)] << " "
        << mesh.tri[static_cast<size_t>(3 * t + 2)] << " " << mesh.attr[static_cast<size_t>(t)] << "\n";
  }
  for (int s = 0; s < nstat; ++s) out << mesh.station[static_cast<size_t>(s)] << "\n";
  error.clear();
  return true;
}
}
