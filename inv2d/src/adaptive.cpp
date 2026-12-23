// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/adaptive.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace inv2d {
namespace {
void nonnegative(double value, const char* name) {
  if (!std::isfinite(value) || value < 0)
    throw std::invalid_argument(name);
}
void positive(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0)
    throw std::invalid_argument(name);
}
double representable_positive(long double value, const char* name) {
  const double result = static_cast<double>(value);
  positive(result, name);
  return result;
}
// Cooling lambda has clear first-order attribution only when stationarity is constrained by the model gradient.
bool cooling_attribution(AdaptiveDecision& decision, double total_g2, double model_weighted_g2) {
  if (total_g2 == 0 && model_weighted_g2 == 0) {
    decision.unresolved_stationary = true;
    return false;
  }
  if (model_weighted_g2 > 0 && total_g2 <= model_weighted_g2) return true;
  decision.inner_required = true;
  return false;
}
} // namespace

double balanced_lambda(double phi_d, double phi_unit) {
  positive(phi_d, "balanced_lambda: phi_d must be finite and positive");
  positive(phi_unit, "balanced_lambda: phi_unit must be finite and positive");
  return representable_positive(static_cast<long double>(phi_d)/phi_unit,
                                "balanced_lambda: unrepresentable ratio");
}

double relative_data_metric(double current_squared, double initial_squared,
                            double initial_phi, double numeric_phi) {
  nonnegative(current_squared, "relative data metric: current squared gradient must be finite and nonnegative");
  nonnegative(initial_squared, "relative data metric: initial squared gradient must be finite and nonnegative");
  nonnegative(initial_phi, "relative data metric: initial objective must be finite and nonnegative");
  positive(numeric_phi, "relative data metric: numeric reference must be finite and positive");
  if (current_squared == 0) return 0;
  const long double metric = initial_squared > 0
      ? 2.0L*std::max(initial_phi,numeric_phi)*current_squared/initial_squared
      : static_cast<long double>(current_squared)/numeric_phi;
  const double result = static_cast<double>(metric);
  nonnegative(result, "relative data metric: unrepresentable result");
  return result;
}

double adaptive_search_gamma(double gd_squared, double phi_d, double lambda,
                             double hmax, double numeric_phi) {
  nonnegative(gd_squared, "adaptive gamma: squared data gradient must be finite and nonnegative");
  nonnegative(phi_d, "adaptive gamma: data objective must be finite and nonnegative");
  positive(lambda, "adaptive gamma: lambda must be finite and positive");
  positive(hmax, "adaptive gamma: hmax must be finite and positive");
  nonnegative(numeric_phi, "adaptive gamma: numeric reference must be finite and nonnegative");
  const long double reference = std::max(phi_d,numeric_phi);
  const long double data_scale = reference > 0 ? gd_squared/(2*reference) : 0;
  const long double roundoff = static_cast<long double>(std::numeric_limits<double>::epsilon())*
                               lambda*hmax;
  return representable_positive(std::max(data_scale,roundoff),
                                "adaptive gamma: unrepresentable positive result");
}

double linearized_discrepancy_step(double phi, double target, double slope, double quadratic) {
  if (!(phi>target && target>=0. && slope<0. && quadratic>=0.) ||
      !std::isfinite(phi) || !std::isfinite(slope) || !std::isfinite(quadratic))
    return 0.;
  const long double drop=static_cast<long double>(phi)-target;
  const long double half_slope=-.5L*slope;
  const long double discriminant=half_slope*half_slope-quadratic*drop;
  if (discriminant<0.) return 0.;
  const double step=static_cast<double>(drop/(half_slope+std::sqrt(discriminant)));
  return std::isfinite(step) ? step : 0.;
}

bool discrepancy_tradeoff(double previous_data, double data, double previous_model,
                          double model, double lambda, double noise_fluctuation) {
  const double data_gain = previous_data-data;
  const double model_gain = lambda*(previous_model-model);
  return data_gain <= noise_fluctuation && model_gain > 0. &&
         model_gain >= std::abs(data_gain);
}

AdaptiveDecision adaptive_regularization(
    double lambda, double phi_d, double phi_m, double phi_unit,
    int n_data, double target, double gradient_metric,
    double previous_phi, bool have_previous, double total_g2, double model_weighted_g2,
    bool require_stationarity, bool data_progress_limited, bool model_tradeoff, bool strict_target) {
  positive(lambda, "adaptive: lambda must be finite and positive");
  nonnegative(phi_d, "adaptive: phi_d must be finite and nonnegative");
  nonnegative(phi_m, "adaptive: phi_m must be finite and nonnegative");
  positive(phi_unit, "adaptive: phi_unit must be finite and positive");
  if (n_data <= 0) throw std::invalid_argument("adaptive: n_data must be positive");
  positive(target, "adaptive: target must be finite and positive");
  nonnegative(gradient_metric, "adaptive: gradient metric must be finite and nonnegative");
  nonnegative(previous_phi, "adaptive: previous objective must be finite and nonnegative");
  nonnegative(total_g2, "adaptive: total gradient energy must be finite and nonnegative");
  nonnegative(model_weighted_g2, "adaptive: weighted model gradient energy must be finite and nonnegative");

  // Extended precision avoids intermediate overflow; public output must still fit in double.
  const long double target_phi = static_cast<long double>(n_data)*target*target;
  representable_positive(target_phi, "adaptive: unrepresentable target objective");
  const long double objective = phi_d + static_cast<long double>(lambda)*phi_m;
  nonnegative(static_cast<double>(objective), "adaptive: unrepresentable objective");
  const long double scale = std::max(objective, target_phi);
  const double floor = representable_positive(
      std::numeric_limits<double>::epsilon()*target_phi/phi_unit,
      "adaptive: unrepresentable numerical lambda floor");
  AdaptiveDecision decision{lambda};
  decision.decrement = static_cast<double>(gradient_metric/scale);
  decision.relative_change = have_previous
      ? static_cast<double>(std::abs(objective-previous_phi)/scale) : 0;
  const double tolerance = std::sqrt(std::numeric_limits<float>::epsilon());
  decision.stationary = have_previous && decision.decrement <= tolerance &&
                        decision.relative_change <= tolerance;
  const long double accepted_target = strict_target ? target_phi : target_phi*(1.0L+tolerance)*(1.0L+tolerance);
  if (phi_d <= accepted_target) {
    decision.stop = !require_stationarity || decision.stationary;
    return decision;
  }
  const bool early_cooling = !require_stationarity && have_previous &&
      (model_tradeoff || (data_progress_limited && model_weighted_g2 > 0. && total_g2 <= model_weighted_g2));
  if (!decision.stationary && !early_cooling) return decision;
  if (!early_cooling && !cooling_attribution(decision, total_g2, model_weighted_g2)) return decision;
  if (lambda <= floor) {
    decision.exhausted = true;
    return decision;
  }
  const double next = static_cast<double>(std::max(
      static_cast<long double>(floor), lambda*(target_phi/phi_d)));
  if (next < lambda) {
    decision.lambda = next;
    decision.restart = true;
  } else {
    // Excess above target is smaller than double precision can resolve for strict decrease.
    decision.exhausted = true;
  }
  return decision;
}

AdaptiveDecision adaptive_exact_regularization(
    double lambda, double phi_d, double phi_m, double phi_unit,
    int n_data, double numeric_phi, double total_metric, double data_metric,
    double previous_phi, bool have_previous, double total_g2, double model_weighted_g2, double data_reference_phi) {
  positive(lambda, "adaptive exact: lambda must be finite and positive");
  nonnegative(phi_d, "adaptive exact: phi_d must be finite and nonnegative");
  nonnegative(phi_m, "adaptive exact: phi_m must be finite and nonnegative");
  positive(phi_unit, "adaptive exact: phi_unit must be finite and positive");
  if (n_data <= 0) throw std::invalid_argument("adaptive exact: n_data must be positive");
  positive(numeric_phi, "adaptive exact: numeric_phi must be finite and positive");
  nonnegative(total_metric, "adaptive exact: total metric must be finite and nonnegative");
  nonnegative(data_metric, "adaptive exact: data metric must be finite and nonnegative");
  nonnegative(previous_phi, "adaptive exact: previous objective must be finite and nonnegative");
  nonnegative(data_reference_phi, "adaptive exact: initial data reference must be finite and nonnegative");
  nonnegative(total_g2, "adaptive exact: total gradient energy must be finite and nonnegative");
  nonnegative(model_weighted_g2, "adaptive exact: weighted model gradient energy must be finite and nonnegative");

  const long double objective = phi_d + static_cast<long double>(lambda)*phi_m;
  nonnegative(static_cast<double>(objective), "adaptive exact: unrepresentable objective");
  const long double scale = std::max(objective, static_cast<long double>(numeric_phi));
  const long double data_scale = std::max(phi_d, numeric_phi);
  const long double data_decrement = std::sqrt(data_metric/std::max(
      data_scale, static_cast<long double>(data_reference_phi)));
  const double floor = representable_positive(
      std::numeric_limits<double>::epsilon()*data_scale/phi_unit,
      "adaptive exact: unrepresentable numerical lambda floor");
  AdaptiveDecision decision{lambda};
  decision.decrement = static_cast<double>(total_metric/scale);
  decision.data_decrement = static_cast<double>(data_decrement);
  decision.relative_change = have_previous
      ? static_cast<double>(std::abs(objective-previous_phi)/scale) : 0;
  const double tolerance = std::sqrt(std::numeric_limits<float>::epsilon());
  decision.stationary = have_previous && decision.decrement <= tolerance &&
                        decision.relative_change <= tolerance;
  if (!decision.stationary) return decision;
  if (data_decrement <= tolerance) {
    decision.stop = true;
    return decision;
  }
  if (!cooling_attribution(decision, total_g2, model_weighted_g2)) return decision;
  if (lambda <= floor) {
    decision.exhausted = true;
    return decision;
  }
  const double next = static_cast<double>(std::max(
      static_cast<long double>(floor), lambda*(tolerance/data_decrement)));
  if (next < lambda) {
    decision.lambda = next;
    decision.restart = true;
  } else {
    decision.exhausted = true;
  }
  return decision;
}

}
