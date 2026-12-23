// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/hessian.hpp"
#include "inv2d/regional_coarse_basis.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace inv2d {

// Strictly nested regional multiscale parameter space: m = m_ref + P_l * c_l.
// Fixed underlying earth mesh with strictly nested active basis sets A_0 subset ... subset A_L.
// Embedding a coarse solution into a finer level via prolong_coefficients preserves nodal values,
// PS spline field, forward responses, and physical roughness R(m) with zero transfer error.
class NestedRegionalSpace {
 public:
  using Vector = std::vector<double>;

  NestedRegionalSpace(const RegionalCoarseBasis& basis, std::vector<size_t> active)
      : basis_(&basis), active_(std::move(active)) {
    std::sort(active_.begin(), active_.end());
    active_.erase(std::unique(active_.begin(), active_.end()), active_.end());
    for (size_t id : active_) {
      if (id >= basis_->size()) throw std::out_of_range("nested regional mode id");
    }
  }

  static NestedRegionalSpace at_depth(const RegionalCoarseBasis& basis, size_t max_depth) {
    return NestedRegionalSpace(basis, basis.modes_up_to_depth(max_depth));
  }

  static NestedRegionalSpace with_details(const RegionalCoarseBasis& basis,
                                          const std::vector<size_t>& details) {
    std::vector<size_t> ids;
    ids.reserve(basis.background_count() + details.size());
    for (size_t k = 0; k < basis.background_count(); ++k) ids.push_back(k);
    ids.insert(ids.end(), details.begin(), details.end());
    return NestedRegionalSpace(basis, std::move(ids));
  }

  size_t dim() const { return active_.size(); }
  size_t node_count() const { return basis_->node_count(); }
  const std::vector<size_t>& active_modes() const { return active_; }
  const RegionalCoarseBasis& basis() const { return *basis_; }

  bool is_subset_of(const NestedRegionalSpace& fine) const {
    if (basis_ != fine.basis_) return false;
    return std::includes(fine.active_.begin(), fine.active_.end(), active_.begin(), active_.end());
  }

  // Matrix-free prolongation dm = P_l * dc via sparse accumulation.
  Vector expand_delta(const Vector& dc) const {
    if (dc.size() != active_.size()) throw std::invalid_argument("nested coefficient size");
    Vector delta(basis_->node_count(), 0.);
    for (size_t j = 0; j < active_.size(); ++j) {
      if (dc[j] != 0.) basis_->add_mode_scaled(active_[j], dc[j], delta);
    }
    return delta;
  }

  // m = prior + P_l * c.
  Vector expand(const Vector& prior, const Vector& c) const {
    if (prior.size() != basis_->node_count()) throw std::invalid_argument("nested prior size");
    Vector m = expand_delta(c);
    for (size_t i = 0; i < m.size(); ++i) m[i] += prior[i];
    return m;
  }

  // Exact adjoint g_c = P_l^T * g_m satisfying <P_l dc, g_m> == <dc, P_l^T g_m>.
  Vector restrict_covector(const Vector& grad_m) const {
    if (grad_m.size() != basis_->node_count()) throw std::invalid_argument("nested covector size");
    Vector out(active_.size(), 0.);
    for (size_t j = 0; j < active_.size(); ++j) out[j] = basis_->mode_dot(active_[j], grad_m);
    return out;
  }

  // Zero-error inter-level embedding (A_coarse subset A_fine): copies existing coefficients, zeros new ones.
  Vector prolong_coefficients(const Vector& c_coarse, const NestedRegionalSpace& fine) const {
    if (c_coarse.size() != active_.size()) throw std::invalid_argument("coarse coefficient size");
    if (!is_subset_of(fine)) throw std::invalid_argument("target regional space is not a superset");
    Vector c_fine(fine.dim(), 0.);
    size_t f = 0;
    for (size_t c = 0; c < active_.size(); ++c) {
      while (f < fine.active_.size() && fine.active_[f] < active_[c]) ++f;
      c_fine[f] = c_coarse[c];
    }
    return c_fine;
  }

  // Matrix-free pullback action (P_l^T H_m P_l) * dc.
  Vector apply_pullback_hessian(const ModelHessian& H_m, const Vector& dc) const {
    if (static_cast<size_t>(H_m.n) != basis_->node_count())
      throw std::invalid_argument("nested hessian dimension mismatch");
    const Vector dm = expand_delta(dc);
    Vector hdm(static_cast<size_t>(H_m.n), 0.);
    for (int i = 0; i < H_m.n; ++i) {
      double s = 0.;
      for (int k = H_m.row_ptr[static_cast<size_t>(i)];
           k < H_m.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
        s += H_m.value[static_cast<size_t>(k)] * dm[static_cast<size_t>(H_m.col[static_cast<size_t>(k)])];
      }
      hdm[static_cast<size_t>(i)] = s;
    }
    return restrict_covector(hdm);
  }

  // Assembles dense symmetric pullback matrix H_{R,l} = P_l^T H_m P_l (row-major, dim x dim).
  void pullback_hessian(const ModelHessian& H_m, Vector& dense_row_major) const {
    const size_t d = active_.size();
    dense_row_major.assign(d * d, 0.);
    if (d == 0) return;
    if (static_cast<size_t>(H_m.n) != basis_->node_count())
      throw std::invalid_argument("nested hessian dimension mismatch");
    Vector unit(d, 0.);
    for (size_t col = 0; col < d; ++col) {
      unit[col] = 1.;
      const Vector column = apply_pullback_hessian(H_m, unit);
      unit[col] = 0.;
      for (size_t row = 0; row < d; ++row) dense_row_major[row * d + col] = column[row];
    }
  }

  // Quadratic model energy R(m_ref + P_l c) = 0.5 * c^T (P_l^T H_m P_l) c.
  double quadratic_energy(const ModelHessian& H_m, const Vector& c) const {
    const Vector hc = apply_pullback_hessian(H_m, c);
    double sum = 0.;
    for (size_t i = 0; i < c.size(); ++i) sum += c[i] * hc[i];
    return 0.5 * sum;
  }

 private:
  const RegionalCoarseBasis* basis_ = nullptr;
  std::vector<size_t> active_;
};

}  // namespace inv2d
