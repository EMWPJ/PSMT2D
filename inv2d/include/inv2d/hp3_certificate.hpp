// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace inv2d {
struct Mesh;
struct Hp3Bounds {
    double lower=0., upper=std::numeric_limits<double>::infinity();
};
struct Hp3ComplexBounds { Hp3Bounds real,imag; };
struct Hp3FrequencyCertificate {
    double frequency=0.;
    int mode=0;
    double residual_upper=std::numeric_limits<double>::infinity();
    double coercivity_lower=0.;
    bool available=false;
};
struct Hp3AdjointSystemCertificate {
    double frequency=0.;
    int mode=0;
    double residual_upper=std::numeric_limits<double>::infinity();
    double rhs_upper=std::numeric_limits<double>::infinity();
    bool available=false;
    // Full HP24 indices. Fixed rows have zero RHS and residual.
    std::vector<Hp3ComplexBounds> rhs,residual;
};
using Hp3AdjointObserver=std::function<void(const Hp3AdjointSystemCertificate&)>;
struct Hp3GradientCertificate {
    std::array<std::vector<Hp3Bounds>,2> gradient;
    std::vector<Hp3AdjointSystemCertificate> systems;
};
struct Hp3MisfitCertificate {
    std::array<Hp3Bounds,2> sum_squares;
    std::array<std::size_t,2> count{};
    std::vector<Hp3FrequencyCertificate> systems;
};
enum class Hp3Verdict { pass, fail, unresolved };
Hp3Bounds hp3_residual_square(Hp3ComplexBounds numerator,Hp3ComplexBounds denominator,
                             Hp3Bounds omega_mu0,bool phase,double observation,double error);
inline Hp3Bounds hp3_residual_square(Hp3ComplexBounds n,Hp3ComplexBounds d,double scale,
                                     bool phase,double observation,double error) {
    return hp3_residual_square(n,d,{scale,scale},phase,observation,error);
}
bool hp3_misfit_weight(Hp3ComplexBounds numerator,Hp3ComplexBounds denominator,
                       Hp3Bounds omega_mu0,bool phase,double observation,double error,
                       std::size_t count,double rms_target,Hp3ComplexBounds& weight);
struct Hp3KktBounds {
    double stationarity_upper=std::numeric_limits<double>::infinity();
    double complementarity_upper=std::numeric_limits<double>::infinity();
    bool available=false;
};
Hp3KktBounds hp3_kkt_bounds(const std::vector<double>& model,double lower,double upper,
    const std::vector<Hp3Bounds>& roughness_gradient,
    const std::array<std::vector<Hp3Bounds>,2>& modal_gradient,
    const Hp3MisfitCertificate&,double rms_target,const std::array<double,2>& multiplier);
Hp3Bounds hp3_conductivity(Hp3Bounds log10_rho);
double hp3_gradient_error(const std::vector<Hp3Bounds>&,const std::vector<double>&);
Hp3Bounds hp3_sum_squares(Hp3Bounds a,Hp3Bounds b);
Hp3Verdict hp3_budget(Hp3Bounds sum,std::size_t count,double rms_target);
Hp3Verdict hp3_accept_step(Hp3Verdict te,Hp3Verdict tm,Hp3Bounds roughness_change);
Hp3Verdict hp3_accept_step(Hp3Verdict te,Hp3Verdict tm,Hp3Bounds roughness_change,
                           double alpha,double margin,double roughness_unit);
std::array<Hp3Bounds,2> hp3_normalized_constraints(const Hp3MisfitCertificate&,double rms_target);
// A fixed box-trust proximal max-slope subproblem. A positive margin is
// returned only after certification against the full gradient intervals.
struct Hp3FeasibleDirection {
    std::vector<double> endpoint;
    double margin=0.;
    double margin_upper=std::numeric_limits<double>::infinity();
    std::array<double,2> multipliers{};
};
Hp3FeasibleDirection hp3_feasible_direction(const std::vector<double>& model,double lower,double upper,
    const std::array<const std::vector<Hp3Bounds>*,3>& gradients,
    const std::array<Hp3Bounds,2>& constraints);
// Signed maximum of the modal constraints. Retain its sign for searching
// across the target boundary; clip to zero only for excess reporting.
Hp3Bounds hp3_modal_max(const std::array<Hp3Bounds,2>& constraints);
Hp3Bounds hp3_common_excess(const std::array<Hp3Bounds,2>& constraints);
Hp3FeasibleDirection hp3_excess_direction(const std::vector<double>& model,double lower,double upper,
    const std::array<std::vector<Hp3Bounds>,2>& gradients,const std::array<Hp3Bounds,2>& constraints);
Hp3Verdict hp3_accept_excess(Hp3Bounds from,Hp3Bounds to,double alpha,double margin);
bool hp3_excess_precision(Hp3Bounds from,Hp3Bounds to,double width_target);
double hp3_trial_width_target(double alpha,double margin);
bool hp3_trial_precision(const Hp3MisfitCertificate&,double rms_target,
                         Hp3Bounds change,double roughness_unit,double width_target);


class PsRoughnessCertificate {
public:
    PsRoughnessCertificate(const Mesh&,double weight_y,double weight_z);
    std::vector<Hp3Bounds> gradient(const std::vector<double>& model,double unit) const;
    Hp3Bounds change(const std::vector<double>& from,const std::vector<double>& to) const;
private:
    struct Patch { double area; std::vector<std::size_t> columns;
        std::vector<std::array<Hp3Bounds,6>> gradient; };
    std::vector<Patch> patches_;
    std::size_t size_;
};
}
