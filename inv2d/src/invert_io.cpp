// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

// Utility, linear-algebra, deflation, and output-serialization helpers
// for the single-grid inversion driver (declared in inv2d/invert_detail.hpp).

#include "inv2d/invert_detail.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace inv2d {
namespace invert_detail {

void Acc::add(double r) {
  ss += r * r;
  ++n;
}

double Acc::rms() const {
  return std::sqrt(ss / static_cast<double>(n));
}

const char* certificate_label(Hp3Verdict verdict) {
  return verdict == Hp3Verdict::pass ? "verified"
         : verdict == Hp3Verdict::fail ? "rejected"
                                       : "unresolved";
}

double log_sigma_median(const std::vector<Datum>& data) {
  std::vector<double> sigmas;
  for (size_t i = 0; i < data.size(); ++i) {
    const Quantity q = data[i].q;
    if (q != Quantity::Log10RhoTe && q != Quantity::Log10RhoTm) continue;
    if (!(data[i].sigma > 0.0) || !std::isfinite(data[i].sigma)) continue;
    sigmas.push_back(data[i].sigma);
  }
  if (sigmas.empty()) throw std::runtime_error("no apparent resistivity errors available to scale perturbation");
  std::sort(sigmas.begin(), sigmas.end());
  const size_t n = sigmas.size();
  if (n % 2 == 1) return sigmas[n / 2];
  return 0.5 * (sigmas[n / 2 - 1] + sigmas[n / 2]);
}
const char* kStopRms = "RMS below 1";
const char* kStopIter = "maximum iterations reached";
const char* kStopModel = "max |delta log10(rho)| < 0.01 for 3 consecutive steps";
const char* kStopDelta = "RMS plateau reached";
const char* kStopOccam = "Occam: smaller lambda worsened misfit; keeping largest target-fitting lambda";
const char* kStopAdaptiveJoint = "target misfit and weighted objective stationarity satisfied";
const char* kStopAdaptive = "target misfit reached within numerical tolerance";
const char* kMiss = "target RMS not reached";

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

double rho_stable(double y, double rho_min, double rho_max) {
  if (y >= 0.0) {
    const double e = std::exp(-y);
    return (rho_min * e + rho_max) / (e + 1.0);
  }
  return rho_from_y(y, rho_min, rho_max);
}

void hessian_times(const ModelHessian& h, const std::vector<double>& x, std::vector<double>& y) {
  y.assign(static_cast<size_t>(h.n), 0.0);
  for (int i = 0; i < h.n; ++i) {
    double s = 0.0;
    for (int k = h.row_ptr[static_cast<size_t>(i)]; k < h.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      s += h.value[static_cast<size_t>(k)] * x[static_cast<size_t>(h.col[static_cast<size_t>(k)])];
    }
    y[static_cast<size_t>(i)] = s;
  }
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

double predicted_component(const Prediction& p, Quantity q) {
  if (q == Quantity::Log10RhoTe) return std::log10(p.rho_te);
  if (q == Quantity::PhaseTe) return p.phase_te;
  if (q == Quantity::Log10RhoTm) return std::log10(p.rho_tm);
  if (q == Quantity::PhaseTm) return p.phase_tm;
  if (q == Quantity::TipperRe) return p.tipper_re;
  if (q == Quantity::TipperIm) return p.tipper_im;
  throw std::runtime_error("unknown data component");
}

double datum_value(const std::vector<Prediction>& pred, const Datum& one) {
  const Prediction* row=match_prediction(pred,one.x_m,one.freq_hz);
  if (!row) throw std::runtime_error("data frequency or station does not match forward output");
  return predicted_component(*row,one.q);
}

void deflate_linear(const std::vector<double>& y, const std::vector<double>& z, std::vector<double>& m) {
  const int n = static_cast<int>(m.size());
  if (n == 0) return;
  double yc = 0, zc = 0, mean = 0;
  for (int i = 0; i < n; ++i) {
    yc += y[static_cast<size_t>(i)];
    zc += z[static_cast<size_t>(i)];
    mean += m[static_cast<size_t>(i)];
  }
  yc /= n;
  zc /= n;
  mean /= n;
  double A[3][3] = {};
  double rhs[3] = {};
  for (int i = 0; i < n; ++i) {
    const double row[3] = {1.0, y[static_cast<size_t>(i)] - yc, z[static_cast<size_t>(i)] - zc};
    for (int r = 0; r < 3; ++r) {
      rhs[r] += row[r] * m[static_cast<size_t>(i)];
      for (int c = 0; c < 3; ++c) A[r][c] += row[r] * row[c];
    }
  }
  for (int k = 0; k < 3; ++k) {
    int piv = k;
    for (int r = k + 1; r < 3; ++r) {
      if (std::abs(A[r][k]) > std::abs(A[piv][k])) piv = r;
    }
    if (!(std::abs(A[piv][k]) > 1e-14 * std::abs(A[0][0]))) {
      for (int i = 0; i < n; ++i) m[static_cast<size_t>(i)] -= mean;
      return;
    }
    if (piv != k) {
      for (int c = 0; c < 3; ++c) std::swap(A[piv][c], A[k][c]);
      std::swap(rhs[piv], rhs[k]);
    }
    for (int r = k + 1; r < 3; ++r) {
      const double f = A[r][k] / A[k][k];
      for (int c = k; c < 3; ++c) A[r][c] -= f * A[k][c];
      rhs[r] -= f * rhs[k];
    }
  }
  double coeff[3] = {};
  for (int k = 2; k >= 0; --k) {
    double s = rhs[k];
    for (int c = k + 1; c < 3; ++c) s -= A[k][c] * coeff[c];
    coeff[k] = s / A[k][k];
  }
  for (int i = 0; i < n; ++i) {
    m[static_cast<size_t>(i)] -=
        coeff[0] + coeff[1] * (y[static_cast<size_t>(i)] - yc) + coeff[2] * (z[static_cast<size_t>(i)] - zc);
  }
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



bool write_rms_file(const std::string& path, const std::vector<Datum>& data, const std::vector<double>& pred,
                    std::string& error) {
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
    rows << data[i].site << " " << freq << " " << comp << " " << data[i].value << " " << pred[i] << " " << r << "\n";
  }
  std::ofstream out(path);
  if (!out) {
    error = "failed to write RMS file";
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(8);
  out << "# overall rms\n" << rms(data, pred) << "\n# station\n";
  for (std::map<std::string, Acc>::const_iterator it = by_site.begin(); it != by_site.end(); ++it) {
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  }
  out << "# frequency\n";
  for (std::map<std::string, Acc>::const_iterator it = by_freq.begin(); it != by_freq.end(); ++it) {
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  }
  out << "# component\n";
  for (std::map<std::string, Acc>::const_iterator it = by_comp.begin(); it != by_comp.end(); ++it) {
    out << it->first << " " << it->second.n << " " << it->second.rms() << "\n";
  }
  out << "# data\n" << rows.str();
  return true;
}

bool write_iteration_file(const std::string& path, const std::string& algorithm, const std::vector<LogRow>& rows,
                          const std::string& stop, std::string& error) {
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
    out << r.iter << " " << r.rms << " " << r.lambda << " " << r.phi_d << " " << r.phi_m << " " << r.dlog << "\n";
    if (r.anchor) out << "# am0 reference model\n";
  }
  out << "# stop reason\n" << stop << "\n";
  return true;
}

void fail(InvertStatus& status, int code, const std::string& message) {
  status.code = code;
  status.message = message;
  status.stop.clear();
}

}  // namespace invert_detail
}  // namespace inv2d
