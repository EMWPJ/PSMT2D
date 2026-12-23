// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

namespace inv2d {

// Both inputs must be finite and strictly positive; zero data misfit is handled by the caller.
double balanced_lambda(double phi_d, double phi_unit);

// Pure data gradient normalized by its initial norm, without introducing the model Hessian or its floor.
// When the initial gradient is zero but the current gradient is nonzero, use numeric_phi as the precision floor.
double relative_data_metric(double current_squared, double initial_squared,
                            double initial_phi, double numeric_phi);

// Data scale plus the machine-rounding floor of lambda*H; no arbitrary fixed tuning floor is added.
double adaptive_search_gamma(double gd_squared, double phi_d, double lambda,
                             double hmax, double numeric_phi);

// Linearized data misfit along the direction: phi + slope*t + quadratic*t^2.
// Returns the smallest positive step reaching the target, or 0 if unreachable.
double linearized_discrepancy_step(double phi, double target, double slope, double quadratic);

// Detects model-dominated stagnation from finite changes on an accepted step, independent of parameterization.
bool discrepancy_tradeoff(double previous_data, double data, double previous_model,
                          double model, double lambda, double noise_fluctuation);

struct AdaptiveDecision {
  double lambda;
  bool stationary = false;
  bool stop = false;
  bool restart = false;
  bool exhausted = false;
  bool inner_required = false;
  bool unresolved_stationary = false;
  double decrement = 0;
  double relative_change = 0;
  double data_decrement = 0;
};

// previous_phi must come from the same lambda; if have_previous is false, only finite non-negativity is checked.
// gradient_metric is the non-negative objective gradient energy; production callers use relative_data_metric
// normalized by initial gradient energy and objective, independent of the preconditioner. exhausted != converged.
// total_g2 = ||gF||^2 and model_weighted_g2 = ||lambda*gm||^2 must be finite and non-negative.
// Cooling is allowed only when model gradient is at least as large as total gradient; data-handoff may also use
// stalled data progress as early cooling evidence, while joint stationarity keeps the original criterion.
// In sigma mode, stop indicates RMS target acceptance (with sqrt(eps_float) relative margin),
// which may precede stationarity; require_stationarity=true enforces both for coarse/mid handoff.
// exact mode requires both total-objective and data-gradient stationarity.
AdaptiveDecision adaptive_regularization(
    double lambda, double phi_d, double phi_m, double phi_unit,
    int n_data, double target, double gradient_metric,
    double previous_phi, bool have_previous,
    double total_g2, double model_weighted_g2, bool require_stationarity = false,
    bool data_progress_limited = false, bool model_tradeoff = false, bool strict_target = false);

// Noise-free mode: numeric_phi is the interface precision reference, not a noise target.
// data_metric uses relative_data_metric normalized by initial pure-data gradient energy (no model Hessian).
// data_reference_phi may hold the level's initial data misfit (finite >= 0; 0 uses current residual).
// data_decrement = sqrt(data_metric / max(phi_d, numeric_phi, data_reference_phi)),
// a normalized pure-data gradient norm rather than a strict Newton decrement.
AdaptiveDecision adaptive_exact_regularization(
    double lambda, double phi_d, double phi_m, double phi_unit,
    int n_data, double numeric_phi, double total_metric, double data_metric,
    double previous_phi, bool have_previous, double total_g2,
    double model_weighted_g2, double data_reference_phi = 0.0);

} // namespace inv2d
