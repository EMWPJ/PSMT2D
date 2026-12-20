// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

#include "inv2d/forward.hpp"
#include "inv2d/nested_mgopt_detail.hpp"
#include <vector>

namespace inv2d {

struct AmrMarkStats {
  size_t n_earth_tris = 0;
  size_t n_marked_dorfler = 0;
  size_t n_marked_skin = 0;
  size_t n_marked_total = 0;
};

struct AmrModelResStats {
  size_t n_illuminated_tris = 0;
  size_t n_coarse_jump_tris = 0;
  double dm_max = 0.0;
  double dm_p98 = 0.0;
};

// Evaluates illuminated-domain P1 model resolution: computes per-triangle nodal
// log10(rho) variation dm_T = max(|m_a-m_b|, |m_b-m_c|, |m_c-m_a|) over earth
// triangles with sensitivity s_T >= 0.08 * s_ref_core (s_gate >= 0.5).
// Dimensionless and invariant to spatial and resistivity scaling.
AmrModelResStats compute_amr_model_resolution(
    const ForwardMesh& mesh,
    const mgopt_detail::EarthMeshData& earth_data,
    const std::vector<double>& m_earth,
    const std::vector<double>& s_vert,
    double dm_thresh = 0.22);

// Marks earth triangles for goal-oriented C1 adaptive mesh refinement using:
//   1. Parameter-free Dorfler bulk marking (theta = 0.5) on sensitivity-gated,
//      residual-driven Dual-Weighted Residual (DWR) modulated C1 Powell-Sabin
//      local gradient/curvature energy indicator.
//   2. Residual-active station-localized skin-depth surface resolution criterion
//      (refining near stations only down to each station's highest unmodeled frequency).
// When `model_res_only` is true, skips skin-depth marks and refines illuminated
// triangles with high P1 nodal variation (dm_T >= 0.85 * dm_thresh) and curvature
// energy to eliminate coarse triangular faceting inside/around anomalies.
std::vector<char> mark_amr_triangles(
    const ForwardMesh& mesh,
    const mgopt_detail::EarthMeshData& earth_data,
    const std::vector<double>& m_earth,
    const std::vector<double>& s_vert,
    double max_freq_hz,
    double rho_bg,
    double dorfler_theta,
    double max_mark_frac,
    AmrMarkStats* stats = nullptr,
    const std::vector<double>& rho_dwr_vert = {},
    const std::vector<double>& station_active_fmax = {},
    bool model_res_only = false,
    double dm_thresh = 0.22);

// Performs strictly conforming Rivara longest-edge bisection (LEB) on `mesh`,
// refining all triangles with `marked_full_tri[t] != 0` plus minimal conforming
// closure across shared edges (including air-earth interface edges).
// Preserves CCW orientation, air/earth attributes, exact topography polylines,
// and exact original station vertex indices.
ForwardMesh refine_mesh_rivara_leb(
    const ForwardMesh& mesh,
    const std::vector<char>& marked_full_tri);

struct AutoL0MeshStats {
  size_t n_earth_verts = 0;
  size_t n_air_verts = 0;
  size_t n_earth_tris = 0;
  size_t n_air_tris = 0;
  double min_angle_deg = 180.0;
  double pad_m = 0.0;
  double air_height_m = 0.0;
  double h_surf_m = 0.0;
};

// Generates a physics-driven, strictly conforming L0 coarse triangulation directly
// from survey station coordinates (y_s, z_s), frequency band, and initial background
// resistivity (no manual mesh design required). Guarantees exact station vertices,
// exact air-earth topography polyline, >= 5*delta_max domain padding, >= 3*delta_max
// air layer, strictly positive CCW triangles, zero air-node contamination, and
// well-shaped angles (target min_angle >= 25 deg).
ForwardMesh generate_auto_l0_mesh(
    const std::vector<std::pair<double, double>>& stations,
    const std::vector<double>& freqs,
    double rho_init,
    AutoL0MeshStats* stats = nullptr);

// Robust residual scale estimate via MAD: 1.4826 * median(|r_i|) over finite residuals.
double residual_mad_sigma(const std::vector<double>& res);

// Detects unflagged heavy-tailed gross outliers (small minority 0.5%..max_out_frac of >5*sigma
// spikes inflating L2 RMS by >1.55x above the robust bulk MAD scale).
bool detect_heavy_tail_outliers(const std::vector<double>& res, double rms_target,
                                double& mad_out, double& rms_l2_out, double& out_frac_out,
                                double max_out_frac = 0.12);

// Exact Gaussian expectation E[rho_delta(Z)] for Z ~ N(0, 1) under the Huber loss
// rho_delta(r) = r^2 for |r| <= delta, and 2*delta*|r| - delta^2 for |r| > delta.
double huber_normal_expected_loss(double delta);

// Projected gradient for active box constraints [log_min, log_max]: zeroes components
// whose descent direction points outside an active bound.
std::vector<double> project_box_gradient(const std::vector<double>& m,
                                         const std::vector<double>& g,
                                         double log_min, double log_max);

// Computes Huber/L2 RMS over frequencies whose skin depth satisfies delta(f) >= 1.5 * h_surf.
// Returns false if fewer than 25% of observations fall in the resolved band.
bool compute_resolved_band_rms(const std::vector<double>& res,
                               const std::vector<double>& freqs,
                               const std::vector<size_t>& freq_index,
                               double rho_bg, double h_surf, double huber_delta,
                               double& rms_out);

// Extracts unique (y, z) station coordinates from a ModEM 2-D list file (columns 4 and 6),
// respecting ModEM data-block headers (skipping Impedance / Phase_Tensor / Interstation blocks)
// and reporting any elevation conflicts (|dz| > 1e-2 m) at the same horizontal coordinate.
bool read_modem_station_yz(const std::string& data_path,
                           std::vector<std::pair<double, double>>& out_stations,
                           std::string* warn_out = nullptr);

}  // namespace inv2d
