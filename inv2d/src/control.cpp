// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/control.hpp"
#include <cctype>
#include <cmath>
#include <cstdlib>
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

void trim_inplace(std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  s.assign(s.substr(b, e - b));
}

std::vector<std::string> split_tokens(const std::string& line) {
  std::istringstream iss(line);
  std::vector<std::string> tok;
  std::string t;
  while (iss >> t) tok.push_back(t);
  return tok;
}

bool parse_int_token(const std::string& s, int& v) {
  char* end = nullptr;
  const long x = std::strtol(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0') return false;
  v = static_cast<int>(x);
  return true;
}

bool parse_double_token(const std::string& s, double& v) {
  char* end = nullptr;
  const double x = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || !std::isfinite(x)) return false;
  v = x;
  return true;
}

struct ParsedControlFlags {
  bool have_data = false;
  bool have_mesh = false;
  bool have_output = false;
  bool have_algorithm = false;
  bool have_max_iter = false;
  bool have_weight_y = false;
  bool have_weight_z = false;
  bool have_rho_min = false;
  bool have_rho_max = false;
  bool have_lambda0 = false;
  bool have_regularization_field = false;
  bool have_stationarity_energy = false;
  bool have_stationarity_objective = false;
  bool have_lambda_min = false;
  bool have_rms_target = false;
  bool have_tv_eps = false;
  bool have_am0_lambda = false;
  bool have_delta_cool_rel = false;
  bool have_lambda_cool_div = false;
  bool have_lattice_ny = false;
  bool have_lattice_nz = false;
  bool have_lattice_y0 = false;
  bool have_lattice_y1 = false;
  bool have_lattice_z0 = false;
  bool have_lattice_z1 = false;
  bool have_lattice_background = false;
};

bool validate_control(Control& c, const ParsedControlFlags& f, std::string& error) {
  if (!f.have_data) {
    error = "missing data file";
    return false;
  }
  if (!f.have_mesh) {
    error = "missing mesh file";
    return false;
  }
  if (!f.have_output) {
    error = "missing output directory";
    return false;
  }

  if (!f.have_algorithm) c.algorithm = c.nested_mgopt ? "gncg" : "rodi";
  if (!f.have_max_iter) c.max_iter = 200;
  if (!f.have_weight_y) c.weight_y = 1.0;
  if (!f.have_weight_z) c.weight_z = 1.0;
  if (!f.have_rho_min) c.rho_min = 0.01;
  if (!f.have_rho_max) c.rho_max = 100000.0;
  if (!f.have_lambda0) c.lambda0 = 1000.0;
  if (c.adaptive && !f.have_lambda0) c.lambda_auto = true;
  if (!f.have_lambda_min) c.lambda_min = 1.0e-4;
  c.lambda_min_explicit = f.have_lambda_min;
  if (!f.have_rms_target) c.rms_target = 1.0;
  if (!f.have_delta_cool_rel) c.delta_cool_rel = 0.05;
  if (c.model.empty()) c.model = "curvature";
  if (c.forward_discretization == "hp3" && (c.lattice || c.piecewise || c.levelset || c.dp1)) {
    error = "hp3 currently supports vertex PS conductivity only"; return false;
  }
  if (!f.have_regularization_field) c.regularization_field = c.adaptive ? "ps" : "p1";
  if (f.have_regularization_field && !c.adaptive) {
    error = "regularization_field requires adaptive smooth/smooth_h2/soft_l1/ps_support"; return false;
  }
  if (c.lambda_auto && !c.adaptive) {
    error = "lambda0 auto requires adaptive";
    return false;
  }
  if (c.data_exact && !c.adaptive) {
    error = "data_error exact requires adaptive";
    return false;
  }
  if (f.have_stationarity_energy != f.have_stationarity_objective ||
      ((f.have_stationarity_energy || c.probe_covariance_search) && !c.solve_before_refine)) {
    error = "paired derived stationarity references / experimental covariance search require solve_before_refine"; return false;
  }
  if (c.solve_before_refine && (!c.adaptive || c.data_exact || c.postfit_refine || c.postfit_only || c.model != "smooth" || c.regularization_field != "ps")) {
    error = "solve_before_refine requires smooth PS sigma adaptive without postfit"; return false;
  }
  if (c.adaptive && !c.forward_mesh.empty()) {
    error = "adaptive does not accept reduced-unknown forward_mesh";
    return false;
  }
  if (c.regularization_curvature_scale == "survey" && c.model != "smooth_h2") {
    error = "survey curvature scale requires smooth_h2"; return false;
  }
  if (c.model == "ps_support" && (!c.adaptive || c.regularization_field != "ps")) {
    error = "ps_support requires adaptive + PS regularization field"; return false;
  }
  if (c.model == "smooth_h2" && (!c.adaptive || c.regularization_field != "ps")) {
    error = "smooth_h2 requires adaptive PS regularization"; return false;
  }
  if (c.model == "soft_l1" && !c.adaptive) {
    error = "soft_l1 requires adaptive + lbfgs";
    return false;
  }
  if (c.algorithm == "gncg" && !c.nested_mgopt) {
    error = "algorithm gncg requires nested_mgopt 1";
    return false;
  }
  if (c.adaptive && ((c.model != "smooth" && c.model != "smooth_h2" && c.model != "soft_l1" && c.model != "ps_support") ||
                     (c.algorithm != "lbfgs" && !(c.nested_mgopt && c.algorithm == "gncg")) || c.dp1 || c.lattice ||
                     c.piecewise || c.levelset || c.am0 || c.lambda_hold || c.lambda_cool ||
                     c.stop_delta || c.cool_until_min || c.occam || (!c.nested_mgopt && f.have_lambda_min) || f.have_lambda_cool_div)) {
    error = "adaptive requires smooth/smooth_h2/soft_l1/ps_support + lbfgs (or gncg with nested_mgopt 1) without legacy stop/cool/lambda_min flags";
    return false;
  }
  if (!f.have_tv_eps) c.tv_eps = 0.02;
  if (c.cool_until_min && !c.stop_delta) {
    error = "cool_until_min requires stop_delta";
    return false;
  }
  if (c.occam && c.model != "smooth") {
    error = "occam requires smooth regularization";
    return false;
  }
  if (c.am0 && c.model != "curvature") {
    error = "am0 is only supported for curvature regularization";
    return false;
  }
  if (f.have_am0_lambda && !(c.am0_lambda > 0.0)) {
    error = "am0_lambda must be positive";
    return false;
  }
  if (c.am0 && c.stop_delta && c.am0_lambda > c.lambda0) {
    error = "am0_lambda must not exceed lambda0";
    return false;
  }

  if (c.max_iter < 1) {
    error = "max_iter must be >= 1";
    return false;
  }
  if (c.weight_y <= 0.0 || c.weight_z <= 0.0) {
    error = "weight must be positive";
    return false;
  }
  if (!(c.rho_min < c.rho_max)) {
    error = "rho_min must be less than rho_max";
    return false;
  }
  if (c.lambda0 <= 0.0) {
    error = "lambda0 must be positive";
    return false;
  }
  if (!(c.lambda_min > 0.0)) {
    error = "lambda_min must be positive";
    return false;
  }
  if (!(c.rms_target > 0.0)) {
    error = "rms_target must be positive";
    return false;
  }
  if (!(c.delta_cool_rel > 0.0) || !(c.delta_cool_rel < 1.0)) {
    error = "delta_cool_rel must be in (0, 1)";
    return false;
  }
  if (f.have_lambda_cool_div && !(c.lambda_cool_div > 1.0)) {
    error = "lambda_cool_div must be greater than 1";
    return false;
  }
  if (c.model == "tv" && !(c.tv_eps > 0.0)) {
    error = "tv_eps must be positive";
    return false;
  }
  if (!c.reference.empty() && c.model != "mgs" && c.model != "smooth" && c.model != "smooth_h2" && c.model != "soft_l1" && c.model != "ps_support" && !c.dp1) {
    error = "reference is only supported for mgs, smooth, soft_l1, ps_support, or dp1";
    return false;
  }
  if (c.dp1) {
    if (c.piecewise || c.levelset || c.lattice) {
      error = "DP1 cannot be combined with other parameterizations";
      return false;
    }
    if (c.model == "tv") {
      error = "DP1 does not support TV regularization";
      return false;
    }
    if (c.am0) {
      error = "DP1 does not support am0";
      return false;
    }
    if (!c.forward_mesh.empty()) {
      error = "DP1 does not support forward_mesh";
      return false;
    }
    if (c.lambda_hold) {
      error = "DP1 does not support lambda_hold";
      return false;
    }
    if (c.algorithm != "lbfgs") {
      error = "DP1 requires lbfgs";
      return false;
    }
  }
  if (!f.have_lattice_background) c.lattice_background = 100.0;
  if (c.lattice) {
    if (!f.have_lattice_ny || !f.have_lattice_nz || !f.have_lattice_y0 || !f.have_lattice_y1 || !f.have_lattice_z0 ||
        !f.have_lattice_z1) {
      error = "lattice missing bounds or grid size";
      return false;
    }
    if (c.lattice_ny < 3 || c.lattice_nz < 3) {
      error = "lattice must be at least 3x3";
      return false;
    }
    if (!(c.lattice_y1 > c.lattice_y0) || !(c.lattice_z1 > c.lattice_z0)) {
      error = "lattice domain has zero area";
      return false;
    }
    if (!(c.lattice_background > 0.0)) {
      error = "lattice background resistivity must be positive";
      return false;
    }
    if (c.algorithm != "lbfgs") {
      error = "lattice requires lbfgs";
      return false;
    }
    if (c.model != "curvature") {
      error = "lattice supports curvature regularization only";
      return false;
    }
    if (c.am0) {
      error = "lattice does not support am0";
      return false;
    }
    if (!c.forward_mesh.empty()) {
      error = "lattice does not support forward_mesh";
      return false;
    }
  }
  if (c.piecewise && c.levelset) {
    error = "element-constant and level-set modes cannot be combined";
    return false;
  }
  if (c.piecewise || c.levelset) {
    if (c.lattice) {
      error = "piecewise model and lattice cannot be combined";
      return false;
    }
    if (c.algorithm != "lbfgs") {
      error = "piecewise model requires lbfgs";
      return false;
    }
    if (c.piecewise) {
      if (c.model != "curvature" && c.model != "tv") {
        error = "element-constant mode supports curvature or TV only";
        return false;
      }
    } else if (c.model != "curvature") {
      error = "level-set mode supports curvature regularization only";
      return false;
    }
    if (c.am0) {
      error = "piecewise model does not support am0";
      return false;
    }
    if (!c.forward_mesh.empty()) {
      error = "piecewise model does not support forward_mesh";
      return false;
    }
  }
  if (c.levelset && c.levelset_n == 0) c.levelset_n = 2;
  if (c.levelset && c.levelset_n != 1 && c.levelset_n != 2) {
    error = "number of level sets must be 1 or 2";
    return false;
  }
  if (c.piecewise && !c.piecewise_parent.empty() && c.piecewise_init.empty()) {
    error = "piecewise_init is required when inheriting parent mesh";
    return false;
  }

  if (c.regularization_domain == "survey" && (!c.adaptive || c.regularization_field != "ps")) {
    error = "survey regularization_domain requires adaptive PS"; return false;
  }
  if (c.postfit_only) c.postfit_refine = true;
  if ((c.discrepancy_continuation || c.discrepancy_handoff) &&
      (!c.adaptive || c.data_exact || c.solve_before_refine || (c.postfit_refine && c.postfit_search != "dual_mode" && c.postfit_search != "dual_mode_certified") ||
       c.model != "smooth" || c.regularization_field != "ps" || c.forward_discretization != "hp3")) {
    error = "discrepancy_continuation/discrepancy_handoff requires full-mesh adaptive smooth PS HP3 sigma without joint stationarity";
    return false;
  }
  if (c.discrepancy_handoff && (c.lambda_auto || c.discrepancy_continuation)) {
    error = "discrepancy_handoff requires inherited lambda0 and separate fine handoff correction";
    return false;
  }
  if (c.minimum_structure_finish && !c.nested_mgopt &&
      (!c.profiled_coarse_gauss_newton || c.coarse_update == "regions" ||
       c.coarse_update == "joint" || c.coarse_update == "guarded" || c.coarse_update == "amplitude_profile" ||
       c.coarse_update == "direct_discrepancy")) {
    error = "minimum_structure_finish requires profiled coarse or nested_mgopt with fixed PS regularization"; return false;
  }
  if (c.coarse_update != "control" && !c.profiled_coarse_gauss_newton) {
    error = "coarse_update requires profiled_coarse_gauss_newton"; return false;
  }
  if (c.profiled_coarse_gauss_newton &&
      (!c.discrepancy_continuation || !c.lambda_auto || c.algorithm != "lbfgs" ||
       c.regularization_domain != "global" || c.probe_covariance_search)) {
    error = "profiled_coarse_gauss_newton requires coarse global PS, lambda0 auto, and lbfgs discrepancy_continuation";
    return false;
  }
  if (c.postfit_refine && (!c.adaptive || c.data_exact || c.regularization_field != "ps" ||
      (c.model != "smooth" && c.model != "smooth_h2" && c.model != "ps_support") || !c.forward_mesh.empty() ||
      c.lattice || c.piecewise || c.levelset || c.dp1 || c.am0)) {
    error = "postfit requires full-mesh adaptive PS smooth/ps_support sigma inversion"; return false;
  }
  if (c.postfit_only && c.postfit_search != "dual_mode_certified" && (c.reference.empty() || c.lambda_auto)) {
    error = "postfit_only requires prior reference and initial target lambda0"; return false;
  }
  if (c.postfit_search != "structured" && (!c.postfit_refine || (c.model != "smooth" && c.model != "smooth_h2"))) {
    error = "constrained solver requires smooth PS postfit"; return false;
  }
  if (c.postfit_search == "feasible_arc" && c.forward_discretization != "hp3") {
    error = "feasible_arc requires HP3 session operators"; return false;
  }
  if ((c.postfit_search == "dual_mode" || c.postfit_search == "dual_mode_certified") && (c.forward_discretization != "hp3" || c.model != "smooth")) {
    error = "dual_mode requires HP3 and quadratic smooth PS regularization"; return false;
  }
  if (c.huber_delta > 0.0 && !c.nested_mgopt) {
    error = "huber_delta currently requires nested_mgopt 1";
    return false;
  }
  if (!c.coarse_mesh.empty() && !c.nested_mgopt) {
    error = "coarse_mesh requires nested_mgopt 1";
    return false;
  }
  if (c.nested_mgopt) {
    const bool mesh_is_auto = (c.mesh_path == "auto" || c.mesh_path == "AUTO");
    if (c.coarse_mesh.empty() && !mesh_is_auto) {
      error = "nested_mgopt requires coarse_mesh";
      return false;
    }
    if (c.forward_discretization != "hp3") {
      error = "nested_mgopt requires forward_discretization hp3";
      return false;
    }
    if (c.regularization_field != "ps") {
      error = "nested_mgopt requires regularization_field ps";
      return false;
    }
    if (c.model != "smooth" && c.model != "soft_l1" && c.model != "ps_support") {
      error = "nested_mgopt supports model smooth, soft_l1, or ps_support only";
      return false;
    }
    if (c.dp1 || c.lattice || c.piecewise || c.levelset || !c.forward_mesh.empty()) {
      error = "nested_mgopt cannot be combined with dp1, lattice, piecewise, levelset, or forward_mesh";
      return false;
    }
  }
  return true;
}

}  // namespace

bool read_control(const std::string& path, Control& out, std::string& error) {
  std::ifstream in(path);
  if (!in) {
    error = "failed to open control file";
    return false;
  }

  Control c{};
  ParsedControlFlags f{};
  bool& have_data = f.have_data;
  bool& have_mesh = f.have_mesh;
  bool& have_output = f.have_output;
  bool& have_algorithm = f.have_algorithm;
  bool& have_max_iter = f.have_max_iter;
  bool& have_weight_y = f.have_weight_y;
  bool& have_weight_z = f.have_weight_z;
  bool& have_rho_min = f.have_rho_min;
  bool& have_rho_max = f.have_rho_max;
  bool& have_lambda0 = f.have_lambda0;
  bool& have_regularization_field = f.have_regularization_field;
  bool& have_stationarity_energy = f.have_stationarity_energy;
  bool& have_stationarity_objective = f.have_stationarity_objective;
  bool& have_lambda_min = f.have_lambda_min;
  bool& have_rms_target = f.have_rms_target;
  bool& have_tv_eps = f.have_tv_eps;
  bool& have_am0_lambda = f.have_am0_lambda;
  bool& have_delta_cool_rel = f.have_delta_cool_rel;
  bool& have_lambda_cool_div = f.have_lambda_cool_div;
  bool& have_lattice_ny = f.have_lattice_ny;
  bool& have_lattice_nz = f.have_lattice_nz;
  bool& have_lattice_y0 = f.have_lattice_y0;
  bool& have_lattice_y1 = f.have_lattice_y1;
  bool& have_lattice_z0 = f.have_lattice_z0;
  bool& have_lattice_z1 = f.have_lattice_z1;
  bool& have_lattice_background = f.have_lattice_background;

  std::string line;
  while (std::getline(in, line)) {
    line = strip_cr(line);
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    trim_inplace(line);
    if (line.empty()) continue;

    const auto tok = split_tokens(line);
    if (tok.size() != 2) {
      error = "failed to parse control file line";
      return false;
    }
    const std::string& key = tok[0];
    const std::string& val = tok[1];

    if (key == "data") {
      c.data_path = val;
      have_data = true;
    } else if (key == "mesh") {
      c.mesh_path = val;
      have_mesh = true;
    } else if (key == "output") {
      c.output_dir = val;
      have_output = true;
    } else if (key == "algorithm") {
      if (val != "rodi" && val != "modem" && val != "lbfgs" && val != "gncg") {
        error = "algorithm must be rodi, modem, lbfgs, or gncg";
        return false;
      }
      c.algorithm = val;
      have_algorithm = true;
    } else if (key == "regularization_curvature_scale") {
      if(val!="mesh"&&val!="survey"){error="regularization_curvature_scale must be mesh or survey";return false;}
      c.regularization_curvature_scale=val;
    } else if (key == "regularization_domain") {
      if (val != "global" && val != "survey") { error = "regularization_domain must be global or survey"; return false; }
      c.regularization_domain = val;
      c.regularization_domain_explicit = true;
    } else if (key == "regularization_field") {
      if (val != "ps" && val != "p1") { error = "regularization_field must be ps or p1"; return false; }
      c.regularization_field = val;
      have_regularization_field = true;
    } else if (key == "max_iter") {
      if (!parse_int_token(val, c.max_iter)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_max_iter = true;
      c.max_iter_explicit = true;
    } else if (key == "weight_y") {
      if (!parse_double_token(val, c.weight_y)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_weight_y = true;
    } else if (key == "weight_z") {
      if (!parse_double_token(val, c.weight_z)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_weight_z = true;
    } else if (key == "rho_min") {
      if (!parse_double_token(val, c.rho_min)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_rho_min = true;
    } else if (key == "rho_max") {
      if (!parse_double_token(val, c.rho_max)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_rho_max = true;
    } else if (key == "lambda0") {
      c.lambda_auto = val == "auto";
      if (c.lambda_auto) c.lambda0 = 1.0;  // Placeholder before first evaluation; replaced by auto-calibrated lambda.
      else if (!parse_double_token(val, c.lambda0)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lambda0 = true;
    } else if (key == "adaptive") {
      if (val != "0" && val != "1") {
        error = "adaptive must be 0 or 1";
        return false;
      }
      c.adaptive = val == "1";
    } else if (key == "solve_before_refine") {
      if (val != "0" && val != "1") { error = "solve_before_refine must be 0 or 1"; return false; }
      c.solve_before_refine = val == "1";
    } else if(key=="stationarity_reference_energy" || key=="stationarity_reference_objective") {
      double number;
      if(!parse_double_token(val,number) || (key=="stationarity_reference_energy" ? number<0 : number<=0)) {
        error="stationarity reference must be finite, energy nonnegative and objective positive";return false;
      }
      if(key=="stationarity_reference_energy"){c.stationarity_reference_energy=number;have_stationarity_energy=true;}
      else{c.stationarity_reference_objective=number;have_stationarity_objective=true;}
    } else if(key=="discrepancy_continuation" || key=="discrepancy_handoff") {
      if(val!="0"&&val!="1"){error=key+" must be 0 or 1";return false;}
      if (key=="discrepancy_handoff") c.discrepancy_handoff=val=="1";
      else c.discrepancy_continuation=val=="1";
    } else if (key == "profiled_coarse_gauss_newton") {
      if (val != "0" && val != "1") { error = key + " must be 0 or 1"; return false; }
      c.profiled_coarse_gauss_newton = val == "1";
    } else if (key == "minimum_structure_finish") {
      if (val != "0" && val != "1") { error = key + " must be 0 or 1"; return false; }
      c.minimum_structure_finish = val == "1";
    } else if (key == "coarse_update") {
      if (val!="control" && val!="bands" && val!="regions" && val!="joint" && val!="guarded" && val!="current" && val!="krylov" &&
          val!="simpeg_gncg" && val!="simpeg_gncg_sampled" && val!="simpeg_gncg_efficient" &&
          val!="simpeg_start_krylov" && val!="amplitude_profile" && val!="direct_discrepancy" && val!="recycled_subspace" &&
          val!="profiled_path") {
        error="invalid coarse_update option"; return false;
      }
      c.coarse_update=val;
    } else if(key=="probe_covariance_search") {
      if(val!="0"&&val!="1"){error="probe_covariance_search must be 0 or 1";return false;}
      c.probe_covariance_search=val=="1";
    } else if (key == "postfit_refine" || key == "postfit_only") {
      if (val != "0" && val != "1") { error = "postfit flag must be 0 or 1"; return false; }
      if (key == "postfit_refine") c.postfit_refine = val == "1";
      else c.postfit_only = val == "1";
    } else if (key == "postfit_search") {
      if (val != "structured" && val != "structured_filtered" && val != "model_metric" &&
          val != "feasible_arc" && val != "dual_mode" && val != "dual_mode_certified") {
        error = "invalid postfit_search option"; return false;
      }
      c.postfit_search = val;
    } else if (key == "postfit_max_iter") {
      if (!parse_int_token(val,c.postfit_max_iter) || c.postfit_max_iter<=0) { error = "postfit_max_iter must be positive"; return false; }
    } else if (key == "data_error") {
      if (val != "exact" && val != "sigma") {
        error = "data_error must be exact or sigma";
        return false;
      }
      c.data_exact = val == "exact";
    } else if (key == "lambda_min") {
      if (!parse_double_token(val, c.lambda_min)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lambda_min = true;
    } else if (key == "lambda_cool") {
      if (val != "0" && val != "1") {
        error = "lambda_cool must be 0 or 1";
        return false;
      }
      c.lambda_cool = val == "1";
    } else if (key == "lambda_hold") {
      if (val != "0" && val != "1") {
        error = "lambda_hold must be 0 or 1";
        return false;
      }
      c.lambda_hold = val == "1";
    } else if (key == "stop_delta") {
      if (val != "0" && val != "1") {
        error = "stop_delta must be 0 or 1";
        return false;
      }
      c.stop_delta = val == "1";
    } else if (key == "delta_cool_rel") {
      if (!parse_double_token(val, c.delta_cool_rel)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_delta_cool_rel = true;
    } else if (key == "lambda_cool_div") {
      if (!parse_double_token(val, c.lambda_cool_div)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lambda_cool_div = true;
    } else if (key == "am0") {
      if (val != "0" && val != "1") {
        error = "am0 must be 0 or 1";
        return false;
      }
      c.am0 = val == "1";
    } else if (key == "am0_lambda") {
      if (!parse_double_token(val, c.am0_lambda)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_am0_lambda = true;
    } else if (key == "rms_target") {
      if (!parse_double_token(val, c.rms_target)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_rms_target = true;
    } else if (key == "curvature") {
      c.curvature_path = val;
    } else if (key == "forward_discretization") {
      if (val != "p2" && val != "hp3") { error = "forward_discretization must be p2 or hp3"; return false; }
      c.forward_discretization = val;
    } else if (key == "forward_mesh") {
      c.forward_mesh = val;
    } else if (key == "model") {
      if (val != "curvature" && val != "tv" && val != "mgs" && val != "smooth" && val != "smooth_h2" && val != "soft_l1" && val != "ps_support") {
        error = "model must be curvature, tv, mgs, smooth, smooth_h2, soft_l1, or ps_support";
        return false;
      }
      c.model = val;
    } else if (key == "tv_eps") {
      if (!parse_double_token(val, c.tv_eps)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_tv_eps = true;
    } else if (key == "reference") {
      c.reference = val;
    } else if (key == "lattice") {
      if (val != "0" && val != "1") {
        error = "lattice must be 0 or 1";
        return false;
      }
      c.lattice = val == "1";
    } else if (key == "lattice_ny") {
      if (!parse_int_token(val, c.lattice_ny)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_ny = true;
    } else if (key == "lattice_nz") {
      if (!parse_int_token(val, c.lattice_nz)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_nz = true;
    } else if (key == "lattice_y0") {
      if (!parse_double_token(val, c.lattice_y0)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_y0 = true;
    } else if (key == "lattice_y1") {
      if (!parse_double_token(val, c.lattice_y1)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_y1 = true;
    } else if (key == "lattice_z0") {
      if (!parse_double_token(val, c.lattice_z0)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_z0 = true;
    } else if (key == "lattice_z1") {
      if (!parse_double_token(val, c.lattice_z1)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_z1 = true;
    } else if (key == "lattice_background") {
      if (!parse_double_token(val, c.lattice_background)) {
        error = "failed to parse number in control file";
        return false;
      }
      have_lattice_background = true;
    } else if (key == "lattice_init") {
      c.lattice_init = val;
    } else if (key == "piecewise") {
      if (val != "0" && val != "1") {
        error = "piecewise must be 0 or 1";
        return false;
      }
      c.piecewise = val == "1";
    } else if (key == "piecewise_init") {
      c.piecewise_init = val;
    } else if (key == "piecewise_parent") {
      c.piecewise_parent = val;
    } else if (key == "levelset") {
      if (val != "0" && val != "1") {
        error = "levelset must be 0 or 1";
        return false;
      }
      c.levelset = val == "1";
    } else if (key == "levelset_n") {
      if (!parse_int_token(val, c.levelset_n)) {
        error = "failed to parse number in control file";
        return false;
      }
    } else if (key == "levelset_init") {
      c.levelset_init = val;
    } else if (key == "dp1") {
      if (val != "0" && val != "1") {
        error = "dp1 must be 0 or 1";
        return false;
      }
      c.dp1 = val == "1";
    } else if (key == "dp1_init") {
      c.dp1_init = val;
    } else if (key == "cool_until_min") {
      if (val != "0" && val != "1") {
        error = "cool_until_min must be 0 or 1";
        return false;
      }
      c.cool_until_min = val == "1";
    } else if (key == "occam") {
      if (val != "0" && val != "1") {
        error = "occam must be 0 or 1";
        return false;
      }
      c.occam = val == "1";
    } else if (key == "nested_mgopt") {
      if (val != "0" && val != "1") {
        error = "nested_mgopt must be 0 or 1";
        return false;
      }
      c.nested_mgopt = val == "1";
    } else if (key == "coarse_mesh") {
      c.coarse_mesh = val;
    } else if (key == "huber_delta") {
      if (!parse_double_token(val, c.huber_delta) || c.huber_delta < 0.0) {
        error = "huber_delta must be non-negative";
        return false;
      }
    } else if (key == "side_sigma") {
      if (!parse_double_token(val, c.side_sigma) || !(c.side_sigma > 0.0)) {
        error = "side_sigma must be positive";
        return false;
      }
    } else {
      error = "unrecognized key " + key;
      return false;
    }
  }

  if (!validate_control(c, f, error)) return false;
  out = c;
  error.clear();
  return true;
}

}  // namespace inv2d
