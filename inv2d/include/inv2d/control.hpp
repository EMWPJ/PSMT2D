// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include <string>

namespace inv2d {

struct Control {
  std::string forward_discretization = "p2";
  std::string data_path;
  std::string mesh_path;
  std::string output_dir;
  std::string algorithm;
  int max_iter;
  // Only explicit resource budgets cap adaptive mode; legacy mode defaults to 200.
  bool max_iter_explicit = false;
  double weight_y;
  double weight_z;
  double rho_min;
  double rho_max;
  double lambda0;
  // Adaptive smooth continuation: scales lambda by integral norm; cools/stops by optimality and data misfit.
  bool adaptive = false;
  // Coarse/mid handoff requires both data target and stationarity; fine level exits on first target hit by default.
  bool solve_before_refine = false;
  // Derived carrier from the coarsest initial accepted point, not per-model tuning.
  // Both omitted (-1) or both provided; never reset on mesh/lambda changes.
  double stationarity_reference_energy = -1;
  double stationarity_reference_objective = -1;
  // Experimental low-rank GN search, not promoted over the default GN diagonal.
  bool probe_covariance_search = false;
  bool discrepancy_continuation = false;
  bool profiled_coarse_gauss_newton = false;
  std::string coarse_update = "control";
  bool minimum_structure_finish = false;
  // When fine-grid handoff exceeds target misfit, compute a correction step on the retained factorization.
  bool discrepancy_handoff = false;
  bool postfit_refine = false;
  bool postfit_only = false;
  int postfit_max_iter = 0;
  // structured: legacy data/model metric; model_metric: fixed exact PS H1 metric.
  std::string postfit_search = "structured";
  // adaptive uses the actual PS field by default; explicit p1 is for comparison only. legacy uses P1.
  std::string regularization_field;
  // survey: geometry-only decaying mass anchor; gradient penalty unchanged.
  std::string regularization_domain = "global";
  bool regularization_domain_explicit = false;
  // smooth_h2: mesh is numerical stabilization; survey is continuous H2 at L.
  std::string regularization_curvature_scale = "mesh";
  // lambda0=auto initializes lambda to phi_d / phi_unit on the first data evaluation.
  bool lambda_auto = false;
  // Explicit stationarity diagnostics also check first-order pure-data gradient; not enabled automatically.
  bool data_exact = false;
  // When 1, divide lambda by 10 on RMS stagnation or frozen model step (default off).
  bool lambda_cool;
  // When 1, hold lambda fixed at lambda0 throughout (overrides lambda_cool; default off).
  bool lambda_hold;
  // Lower bound for lambda cooling (default 1e-4; nested_mgopt defaults to 1e-5 unless set explicitly).
  double lambda_min;
  bool lambda_min_explicit = false;
  // Exterior 1D side-boundary host conductivity in S/m (default 0.01 S/m = 100 ohm-m).
  double side_sigma = 0.01;
  // When 1, do not stop early on RMS=1 or small model step (max_iter remains a safety cap).
  // On RMS plateau, divide lambda by 10 if this lambda reduced RMS significantly and lambda > lambda_min;
  // otherwise stop. Ignores lambda_cool and lambda_hold (default off; unused on fine grid).
  bool stop_delta;
  // stop_delta: minimum relative RMS drop since last lambda change to justify another cooling step (default 0.05).
  double delta_cool_rel;
  // Cooling divisor applied to lambda on plateau (default 10).
  double lambda_cool_div = 10.0;
  // With stop_delta=1: always cool on plateau while lambda > lambda_min regardless of delta_cool_rel,
  // and do not stop below rms_target until lambda_min is reached (default off).
  bool cool_until_min = false;
  // With model=smooth and stop_delta=1: enable Occam recovery to largest feasible lambda (default 0).
  bool occam = false;
  // Stop once RMS falls below this target (default 1.0, fitting to data noise level).
  double rms_target;
  // Enable AM0 reference-model updating for curvature regularization (default off).
  // Standalone: hold lambda at lambda0 with model penalty relative to reference.
  // With stop_delta: cool lambda with absolute curvature down to am0_lambda, then switch to reference updates.
  bool am0;
  // Lambda threshold for switching to AM0 reference updates under stop_delta (0 uses lambda0).
  double am0_lambda;
  // Optional curvature.txt from previous level; empty starts L-BFGS with fresh memory.
  std::string curvature_path;
  // When non-empty, mesh defines model unknowns while forward/adjoint run on this finer forward mesh.
  // Earth log10(rho) is prolonged via Powell-Sabin to the forward mesh and gradients pulled back.
  std::string forward_mesh;
  // Model penalty: curvature (default), tv (smooth TV), mgs (minimum gradient support + prior deviation),
  // or smooth (L2 prior deviation + first-order gradient norm; default reference is initial model).
  // adaptive integrates on the exact PS field by default; legacy keeps the original discretization.
  std::string model;
  // TV smoothing threshold eps (quadratic below slope eps/L; default 0.02; model=tv only).
  double tv_eps;
  // Optional prior log10(rho) mesh matching mesh vertices (or triangle vertices for dp1).
  // Empty defaults prior to initial model (used by mgs, smooth, dp1; ignored by curvature and tv).
  std::string reference;
  // When 1, unknowns are rectangular lattice cells (one log10(rho) per cell) on the forward mesh.
  // Outside the lattice uses lattice_background; L-BFGS + curvature only (exclusive with am0/tv/forward_mesh).
  bool lattice;
  int lattice_ny;
  int lattice_nz;
  double lattice_y0;
  double lattice_y1;
  double lattice_z0;
  double lattice_z1;
  double lattice_background;
  // Optional initial lattice file from a previous stage; empty initializes to background.
  std::string lattice_init;
  // When 1, unknowns are piecewise-constant log10(rho) per earth triangle (jumps on mesh edges).
  // When piecewise_parent is set, inherit piecewise_init from parent mesh via child centroids.
  bool piecewise;
  std::string piecewise_init;
  std::string piecewise_parent;
  // When 1, unknowns are 1 or 2 nodal level-set functions plus 2 or 4 phase log10(rho) values.
  // Zero contours may cut across triangles with sub-triangle interface quadrature.
  bool levelset;
  int levelset_n;
  std::string levelset_init;
  // When 1, unknowns are discontinuous P1 log10(rho) (3 unshared values per earth triangle).
  // Penalty combines area-normalized slope, saturated edge jumps, and prior deviation; lambda0 = phi_d / phi_1.
  // Exclusive with piecewise, levelset, lattice, am0, forward_mesh, lambda_hold; uses L-BFGS.
  // Both curvature and mgs route here; empty dp1_init copies initial values from mesh vertices.
  bool dp1 = false;
  std::string dp1_init;
  // When 1, run FMG-Nested-MG/Opt with exact first-order tau_H correction and fine-grid GNCG finish.
  // coarse_mesh specifies the coarse mesh and mesh the fine mesh (requires forward_discretization = hp3).
  bool nested_mgopt = false;
  std::string coarse_mesh;
  // Huber robust misfit threshold in units of sigma (0 = standard L2; >0 enables exact Huber gradient & IRLS GN).
  double huber_delta = 0.0;
};

bool read_control(const std::string& path, Control& out, std::string& error);

}  // namespace inv2d
