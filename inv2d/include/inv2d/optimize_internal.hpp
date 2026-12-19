// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

#include "inv2d/optimize.hpp"
#include <vector>

namespace inv2d {
namespace opt_internal {

struct Probe {
  std::vector<double> y;
  Eval ev;
  double slope = 0;
  double alpha = 0;
};

struct Pair {
  std::vector<double> s, y, yd, ym;
  double rho = 0;
  double lambda = 0;
  bool split = false;
};

double dot(const std::vector<double>& a, const std::vector<double>& b);
double inf_norm(const std::vector<double>& a);
void axpy(std::vector<double>& y, double a, const std::vector<double>& x);

Probe rodi_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, const Curvature& curvature);
Probe modem_cubic(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, double alpha0);
Probe wolfe_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                   const std::vector<double>& dir, double alpha);
Probe projected_armijo(const Objective& objective, const std::vector<double>& model, const Eval& base,
                       const std::vector<double>& direction, double lower, double upper,
                       std::vector<std::vector<double>>& rejected, OptimizeResult& counts,
                       bool optional_correction = false, int trial_limit = 20);

bool same_lambda(double a, double b);
bool apply_lambda(Pair& pair, double lambda);
void align_lambda(std::vector<Pair>& pairs, double lambda, bool drop_unsplit);
void lbfgs_direction(const std::vector<Pair>& pinned, const std::vector<Pair>& hist,
                     const std::vector<double>& grad, std::vector<double>& dir,
                     const Preconditioner& precondition, bool scale_base = true);

}  // namespace opt_internal
}  // namespace inv2d
