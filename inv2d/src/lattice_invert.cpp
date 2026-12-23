// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/lattice.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/optimize.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/survey.hpp"
#include <sys/stat.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace inv2d {
namespace {
const char* kStopRms = "RMS below 1";
const char* kStopIter = "maximum iterations reached";
const char* kStopModel = "max |delta log10(rho)| < 0.01 for 3 consecutive steps";
const char* kStopDelta = "RMS plateau reached";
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
struct Acc {
  double ss = 0;
  int n = 0;
  void add(double r) {
    ss += r * r;
    ++n;
  }
  double rms() const { return std::sqrt(ss / static_cast<double>(n)); }
};
struct LogRow {
  int iter = 0;
  double rms = 0, lambda = 0, phi_d = 0, phi_m = 0, dlog = 0;
};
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
  }
  out << "# stop reason\n" << stop << "\n";
  return true;
}
bool paint_mesh(ForwardMesh& mesh, const Lattice& lat, std::string& error) {
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    const int cell = lattice_cell(lat, mesh.y[i], mesh.z[i]);
    const double rho = cell >= 0 ? std::pow(10.0, lat.log10_rho[static_cast<size_t>(cell)]) : lat.background_rho;
    if (!(rho > 0.0) || !std::isfinite(rho)) {
      error = "lattice resistivity must be positive";
      return false;
    }
    mesh.rho[i] = rho;
  }
  return true;
}
}
int invert_lattice(const Control& control, const std::string& lib_path, InvertStatus& status) {
  std::string error;
  if (lib_path.empty()) {
    fail(status, 2, "INV2D_MT2D_LIB environment variable not set");
    return 2;
  }
  ForwardMesh mesh;
  if (!read_mesh(control.mesh_path, mesh, error)) {
    fail(status, 1, error.empty() ? "failed to read mesh" : error);
    return 1;
  }
  const std::vector<Datum> data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail(status, 1, error);
    return 1;
  }
  std::vector<double> station_x;
  station_x.reserve(mesh.station.size());
  for (size_t i = 0; i < mesh.station.size(); ++i) {
    const int id = mesh.station[i];
    if (id < 0 || id >= static_cast<int>(mesh.y.size())) {
      fail(status, 1, "invalid station node index");
      return 1;
    }
    station_x.push_back(mesh.y[static_cast<size_t>(id)]);
  }
  const SurveyStatus survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail(status, 1, survey.reason);
    return 1;
  }
  Lattice lat;
  lat.y0 = control.lattice_y0;
  lat.y1 = control.lattice_y1;
  lat.z0 = control.lattice_z0;
  lat.z1 = control.lattice_z1;
  lat.ny = control.lattice_ny;
  lat.nz = control.lattice_nz;
  lat.background_rho = control.lattice_background;
  lat.log10_rho.assign(static_cast<size_t>(lat.ny * lat.nz), std::log10(lat.background_rho));
  if (!control.lattice_init.empty() && !read_lattice_rho(control.lattice_init, lat, error)) {
    fail(status, 1, error.empty() ? "failed to read parameter lattice" : error);
    return 1;
  }
  if (!lattice_valid(lat, error)) {
    fail(status, 1, error.empty() ? "invalid parameter lattice" : error);
    return 1;
  }
  const int ncell = lat.ny * lat.nz;
  std::vector<double> y(static_cast<size_t>(ncell));
  for (int i = 0; i < ncell; ++i) {
    const double rho = std::pow(10.0, lat.log10_rho[static_cast<size_t>(i)]);
    if (!(rho > control.rho_min && rho < control.rho_max)) {
      fail(status, 2, "initial resistivity out of bounds");
      return 2;
    }
    y[static_cast<size_t>(i)] = y_from_rho(rho, control.rho_min, control.rho_max);
  }
  if (!ensure_dir(control.output_dir) || !ensure_dir(control.output_dir + "/work")) {
    fail(status, 2, "failed to create output directory");
    return 2;
  }
  std::fprintf(stderr, "lattice %d x %d  y %.6g %.6g  z %.6g %.6g  bg %.6g  L %.6g\n", lat.ny, lat.nz, lat.y0, lat.y1,
               lat.z0, lat.z1, lat.background_rho, survey.length_m);
  std::fflush(stderr);
  ForwardRequest request;
  request.lib_path = lib_path;
  request.work_dir = control.output_dir + "/work";
  request.geometric_sigma = true;
  request.side_sigma = 0.01;
  request.lattice_grid = true;
  request.lattice_ny = lat.ny;
  request.lattice_nz = lat.nz;
  request.lattice_y0 = lat.y0;
  request.lattice_y1 = lat.y1;
  request.lattice_z0 = lat.z0;
  request.lattice_z1 = lat.z1;
  const std::vector<double> freqs = frequencies_of(data);
  std::vector<RectBlock> blocks;
  std::vector<double> model_diag(static_cast<size_t>(ncell), 0.0);
  std::vector<double> chain(static_cast<size_t>(ncell), 1.0);
  double lambda = control.lambda0;
  double gamma_abs = -1.0;
  bool have_lambda = false;
  bool have_model = false;
  bool have_rms_base = false;
  double rms_prev = 0, phi_prev = 0, rms_at_lambda = 0;
  int small_run = 0;
  std::vector<double> m_prev(static_cast<size_t>(ncell), 0.0);
  std::vector<double> rms_since_lambda;
  std::vector<LogRow> rows;
  std::string reason;
  std::vector<Prediction> accepted_pred;
  std::vector<double> accepted_y = y;
  bool have_eval = false;
  const auto t0 = std::chrono::steady_clock::now();
  struct Cache {
    std::vector<double> y;
    std::vector<double> dphi;
    std::vector<double> hm;
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0;
    bool with_gradient = false;
    bool valid = false;
  } cache;
  auto objective = [&](const std::vector<double>& yy, bool new_iteration, bool with_gradient) {
    const bool reuse = cache.valid && same_y(cache.y, yy) && (cache.with_gradient || !with_gradient);
    std::vector<double> dphi, hm, m(static_cast<size_t>(ncell));
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0;
    if (reuse) {
      dphi = cache.dphi;
      hm = cache.hm;
      pred = cache.pred;
      phi_d = cache.phi_d;
      phi_m = cache.phi_m;
      for (int i = 0; i < ncell; ++i) {
        const double rho = rho_from_y(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max);
        m[static_cast<size_t>(i)] = std::log10(rho);
      }
    } else {
      for (int i = 0; i < ncell; ++i) {
        const double rho = rho_from_y(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max);
        if (!(rho > 0.0) || !std::isfinite(rho)) throw std::runtime_error("resistivity must be positive");
        m[static_cast<size_t>(i)] = std::log10(rho);
        lat.log10_rho[static_cast<size_t>(i)] = m[static_cast<size_t>(i)];
      }
      if (!lattice_blocks(lat, blocks, error)) throw std::runtime_error(error.empty() ? "invalid parameter lattice" : error);
      request.background_rho = lat.background_rho;
      request.blocks = blocks.data();
      request.nblock = ncell;
      const int rc = block_data_gradient(mesh, data, freqs, request, dphi, phi_d, error, &pred, with_gradient);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      if (static_cast<int>(dphi.size()) != ncell) throw std::runtime_error("block gradient size mismatch");
      lattice_curvature(lat, m, survey.length_m, control.weight_y, control.weight_z, phi_m, hm, &model_diag);
      cache.y = yy;
      cache.dphi = dphi;
      cache.hm = hm;
      cache.pred = pred;
      cache.phi_d = phi_d;
      cache.phi_m = phi_m;
      cache.with_gradient = with_gradient;
      cache.valid = true;
    }
    if (!std::isfinite(phi_d) || !std::isfinite(phi_m)) throw std::runtime_error("objective function is non-finite");
    Eval ev;
    ev.restart = false;
    ev.stop = false;
    if (new_iteration) {
      double max_dlog = 0;
      if (have_model) {
        for (int i = 0; i < ncell; ++i)
          max_dlog = std::max(max_dlog, std::abs(m[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
      }
      const double rms_now = std::sqrt(phi_d / static_cast<double>(data.size()));
      const double phi_seen = phi_d + lambda * phi_m;
      if (rms_now < control.rms_target) {
        ev.stop = true;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      } else if (control.stop_delta) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
        const DeltaRmsDecision delta = delta_rms_action(lambda, rms_at_lambda, rms_since_lambda.data(),
                                                        static_cast<int>(rms_since_lambda.size()), lambda_min,
                                                        control.delta_cool_rel);
        if (delta.restart) {
          lambda = delta.lambda;
          ev.restart = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          small_run = 0;
        } else if (delta.stop) {
          ev.stop = true;
          reason = kStopDelta;
        }
      } else {
        LambdaDecision decision =
            apply_search_cool(control, lambda, have_lambda, rms_now, rms_prev, phi_seen, phi_prev);
        if (decision.restart) small_run = 0;
        lambda = decision.lambda;
        ev.restart = decision.restart;
        const StepWatch watch = watch_model_change(small_run, have_model, max_dlog);
        small_run = watch.run;
        LambdaDecision frozen = apply_frozen_cool(control, lambda, watch.stop, rms_now);
        if (frozen.restart) {
          lambda = frozen.lambda;
          ev.restart = true;
          small_run = 0;
        }
        if (watch.stop && !frozen.restart) {
          ev.stop = true;
          reason = kStopModel;
        }
      }
      have_lambda = true;
      rms_prev = rms_now;
      phi_prev = phi_d + lambda * phi_m;
      LogRow row;
      row.iter = static_cast<int>(rows.size());
      row.rms = rms_now;
      row.lambda = lambda;
      row.phi_d = phi_d;
      row.phi_m = phi_m;
      row.dlog = max_dlog;
      rows.push_back(row);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "iter %d rms %.6g phi_m %.6g lambda %.6g dlog %.3g t %.1f\n", row.iter, rms_now, phi_m,
                   lambda, max_dlog, elapsed);
      std::fflush(stderr);
      m_prev = m;
      have_model = true;
      accepted_pred = pred;
      accepted_y = yy;
      have_eval = true;
    }
    ev.phi = phi_d + lambda * phi_m;
    ev.lambda = lambda;
    ev.have_lambda = true;
    if (!with_gradient) return ev;
    ev.grad.assign(static_cast<size_t>(ncell), 0.0);
    ev.grad_data.assign(static_cast<size_t>(ncell), 0.0);
    ev.grad_model.assign(static_cast<size_t>(ncell), 0.0);
    double gd2 = 0;
    for (int i = 0; i < ncell; ++i) {
      const double rho = std::pow(10.0, m[static_cast<size_t>(i)]);
      const double dm = dm_dy(yy[static_cast<size_t>(i)], rho, control.rho_min, control.rho_max);
      chain[static_cast<size_t>(i)] = dm;
      const double gd = dphi[static_cast<size_t>(i)] * dm;
      const double gm = hm[static_cast<size_t>(i)] * dm;
      ev.grad_data[static_cast<size_t>(i)] = gd;
      ev.grad_model[static_cast<size_t>(i)] = gm;
      ev.grad[static_cast<size_t>(i)] = gd + lambda * gm;
      gd2 += gd * gd;
      if (!std::isfinite(ev.grad[static_cast<size_t>(i)])) throw std::runtime_error("gradient is non-finite");
    }
    if (new_iteration && gamma_abs < 0.0 && phi_d > 0.0) {
      gamma_abs = std::max(1e-8, gd2 / (2.0 * phi_d));
      std::fprintf(stderr, "lbfgs gamma %.6g\n", gamma_abs);
      std::fflush(stderr);
    }
    return ev;
  };
  auto precondition = [&](const std::vector<double>& grad, std::vector<double>& out) {
    out.resize(grad.size());
    const double gam = gamma_abs > 0.0 ? gamma_abs : 1.0;
    for (size_t i = 0; i < grad.size(); ++i) {
      const double slope = i < chain.size() ? chain[i] : 1.0;
      const double hii = i < model_diag.size() ? model_diag[i] : 0.0;
      double denom = lambda * hii * slope * slope + gam;
      if (!(denom > 0.0) || !std::isfinite(denom)) denom = gam;
      out[i] = grad[i] / denom;
    }
  };
  OptimizeOptions options;
  options.max_iter = control.max_iter;
  OptimizeResult out;
  int code = 0;
  std::vector<double> final_y = y;
  try {
    optimize(Algorithm::ModemLbfgs, objective, precondition, y, options, out);
    final_y = out.y;
    status.iterations = out.iterations;
    if (out.failed || out.no_descent) {
      code = 2;
      reason = "line search failed to decrease objective";
    } else if (reason.empty()) {
      reason = kStopIter;
    }
  } catch (const std::exception& ex) {
    code = 2;
    reason = ex.what();
    if (!have_eval) {
      fail(status, 2, reason);
      return 2;
    }
    final_y = accepted_y;
    status.iterations = static_cast<int>(rows.size() > 0 ? rows.size() - 1 : 0);
  }
  for (int i = 0; i < ncell; ++i) {
    const double rho = rho_from_y(final_y[static_cast<size_t>(i)], control.rho_min, control.rho_max);
    lat.log10_rho[static_cast<size_t>(i)] = std::log10(rho);
  }
  if (rows.empty() || accepted_pred.empty()) {
    fail(status, 2, reason.empty() ? "no forward evaluation completed" : reason);
    return 2;
  }
  if (code == 0 && !(rows.back().rms < control.rms_target)) {
    reason += "\n";
    reason += kMiss;
  }
  std::vector<double> pred_v(data.size(), 0.0);
  for (size_t i = 0; i < data.size(); ++i) {
    const Prediction* p = match_prediction(accepted_pred, data[i].x_m, data[i].freq_hz);
    if (p == nullptr || !internal_value(*p, data[i].q, pred_v[i])) {
      fail(status, 2, "predicted data does not match observations");
      return 2;
    }
  }
  if (!paint_mesh(mesh, lat, error) || !write_mesh(control.output_dir + "/model.mesh", mesh, error) ||
      !write_lattice(control.output_dir + "/lattice.txt", lat, error) ||
      !write_predicted_list(control.data_path, accepted_pred, control.output_dir + "/predicted.dat", error) ||
      !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
      !write_iteration_file(control.output_dir + "/iteration.txt", control.algorithm, rows, reason, error)) {
    fail(status, 2, error.empty() ? "failed to write output" : error);
    return 2;
  }
  status.code = code;
  status.rms = rms(data, pred_v);
  status.stop = reason;
  status.message = reason;
  return code;
}
}
