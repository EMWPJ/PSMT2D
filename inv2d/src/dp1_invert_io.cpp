// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "dp1_invert_internal.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/phase.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace inv2d {
namespace dp1_internal {

namespace {
struct Acc {
  double ss = 0;
  int n = 0;
  void add(double r) {
    ss += r * r;
    ++n;
  }
  double rms() const { return std::sqrt(ss / static_cast<double>(n)); }
};
}  // namespace

bool ensure_dir(const std::string& path) {
  std::string cur;
  for (size_t i = 0; i < path.size(); ++i) {
    cur.push_back(path[i]);
    if (path[i] == '/' || i + 1 == path.size()) {
      if (cur == "/") continue;
      if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void fail(InvertStatus& status, int code, const std::string& message) {
  status.code = code;
  status.message = message;
  status.stop.clear();
}

bool same_y(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (a[i] != b[i]) return false;
  return true;
}

bool internal_value(const Prediction& p, Quantity q, double& v) {
  if (q == Quantity::Log10RhoTe) {
    if (!(p.rho_te > 0.0)) return false;
    v = std::log10(p.rho_te);
    return true;
  }
  if (q == Quantity::Log10RhoTm) {
    if (!(p.rho_tm > 0.0)) return false;
    v = std::log10(p.rho_tm);
    return true;
  }
  if (q == Quantity::PhaseTe) {
    v = p.phase_te;
    return true;
  }
  if (q == Quantity::PhaseTm) {
    v = p.phase_tm;
    return true;
  }
  if (q == Quantity::TipperRe) {
    v = p.tipper_re;
    return true;
  }
  if (q == Quantity::TipperIm) {
    v = p.tipper_im;
    return true;
  }
  return false;
}

std::string component_name(const Datum& d) {
  if (!d.component.empty()) return d.component;
  if (d.q == Quantity::Log10RhoTe) return "RHOXY";
  if (d.q == Quantity::Log10RhoTm) return "RHOYX";
  if (d.q == Quantity::PhaseTe) return "PHSXY";
  if (d.q == Quantity::PhaseTm) return "PHSYX";
  if (d.q == Quantity::TipperRe) return "TY_R";
  return "TY_I";
}

bool write_rms_file(const std::string& path, const std::vector<Datum>& data,
                    const std::vector<double>& pred, std::string& error) {
  std::map<std::string, Acc> by_site, by_freq, by_comp;
  std::ostringstream rows;
  rows.setf(std::ios::scientific);
  rows.precision(8);
  for (size_t i = 0; i < data.size(); ++i) {
    const bool phase = data[i].q == Quantity::PhaseTe || data[i].q == Quantity::PhaseTm;
    const double numer = phase ? phase_delta(data[i].value, pred[i]) : data[i].value - pred[i];
    const double r = numer / data[i].sigma;
    char freq[64];
    std::snprintf(freq, sizeof(freq), "%.10g", data[i].freq_hz);
    const std::string comp = component_name(data[i]);
    by_site[data[i].site].add(r);
    by_freq[freq].add(r);
    by_comp[comp].add(r);
    rows << data[i].site << " " << freq << " " << comp << " " << data[i].value << " " << pred[i]
         << " " << r << "\n";
  }
  std::ofstream out(path);
  if (!out) {
    error = "failed to write RMS file";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(8);
  out << "# overall rms\n" << rms(data, pred) << "\n# station\n";
  for (std::map<std::string, Acc>::const_iterator it = by_site.begin(); it != by_site.end(); ++it)
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  out << "# frequency\n";
  for (std::map<std::string, Acc>::const_iterator it = by_freq.begin(); it != by_freq.end(); ++it)
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  out << "# component\n";
  for (std::map<std::string, Acc>::const_iterator it = by_comp.begin(); it != by_comp.end(); ++it)
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  out << "# data\n" << rows.str();
  return true;
}

bool write_iteration_file(const std::string& path, const std::string& algorithm,
                          const std::vector<LogRow>& rows, const std::string& stop,
                          std::string& error) {
  std::ofstream out(path);
  if (!out) {
    error = "failed to write iteration log";
    return false;
  }
  out << "# algorithm " << algorithm << "\n";
  out << "# iter rms lambda phi_d phi_m max_abs_dlog10\n";
  out.setf(std::ios::scientific);
  out.precision(12);
  for (size_t i = 0; i < rows.size(); ++i) {
    const LogRow& r = rows[i];
    out << r.iter << " " << r.rms << " " << r.lambda << " " << r.phi_d << " " << r.phi_m << " "
        << r.dlog << "\n";
  }
  out << "# stop reason\n" << stop << "\n";
  return true;
}

double resistivity_log_sigma(const std::vector<Datum>& data) {
  std::vector<double> sigmas;
  for (size_t i = 0; i < data.size(); ++i) {
    const Quantity q = data[i].q;
    if (q != Quantity::Log10RhoTe && q != Quantity::Log10RhoTm) continue;
    if (!(data[i].sigma > 0.0) || !std::isfinite(data[i].sigma)) continue;
    sigmas.push_back(data[i].sigma);
  }
  if (sigmas.empty()) throw std::runtime_error("no apparent resistivity errors available to scale jump");
  std::sort(sigmas.begin(), sigmas.end());
  const size_t n = sigmas.size();
  if (n % 2 == 1) return sigmas[n / 2];
  return 0.5 * (sigmas[n / 2 - 1] + sigmas[n / 2]);
}

bool load_survey(const Control& control, ForwardMesh& mesh, std::vector<Datum>& data,
                 SurveyStatus& survey, InvertStatus& status) {
  std::string error;
  if (!read_mesh(control.mesh_path, mesh, error)) {
    fail(status, 1, error.empty() ? "failed to read mesh" : error);
    return false;
  }
  data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail(status, 1, error);
    return false;
  }
  std::vector<double> station_x;
  for (size_t i = 0; i < mesh.station.size(); ++i) {
    const int id = mesh.station[i];
    if (id < 0 || id >= static_cast<int>(mesh.y.size())) {
      fail(status, 1, "invalid station node index");
      return false;
    }
    station_x.push_back(mesh.y[static_cast<size_t>(id)]);
  }
  survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail(status, 1, survey.reason);
    return false;
  }
  if (!ensure_dir(control.output_dir) || !ensure_dir(control.output_dir + "/work")) {
    fail(status, 2, "failed to create output directory");
    return false;
  }
  return true;
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

double hessian_hmax(const ModelHessian& H) {
  double h = 0;
  for (int i = 0; i < H.n; ++i) {
    for (int k = H.row_ptr[static_cast<size_t>(i)]; k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      if (H.col[static_cast<size_t>(k)] == i && H.value[static_cast<size_t>(k)] > h)
        h = H.value[static_cast<size_t>(k)];
    }
  }
  return h;
}

bool same_topology(const ForwardMesh& a, const ForwardMesh& b) {
  return a.y.size() == b.y.size() && a.tri == b.tri && a.attr == b.attr &&
         a.rho.size() == b.rho.size();
}

bool earth_coefficients(const ForwardMesh& mesh, std::vector<double>& m, std::string& error) {
  m.clear();
  if (mesh.tri.size() % 3 != 0 || mesh.attr.size() != mesh.tri.size() / 3 ||
      mesh.rho.size() != mesh.y.size()) {
    error = "mesh size mismatch";
    return false;
  }
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = mesh.tri[static_cast<size_t>(3 * t + k)];
      if (id < 0 || id >= nnode || !(mesh.rho[static_cast<size_t>(id)] > 0.0)) {
        error = "initial resistivity must be positive";
        return false;
      }
      m.push_back(std::log10(mesh.rho[static_cast<size_t>(id)]));
    }
  }
  if (m.empty()) {
    error = "mesh contains no earth triangles";
    return false;
  }
  error.clear();
  return true;
}

}  // namespace dp1_internal
}  // namespace inv2d
