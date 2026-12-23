// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/cutcell.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/invert.hpp"
#include "inv2d/mesh.hpp"
#include <string>
#include <vector>
namespace inv2d {
// Three unshared log10(rho) values per earth triangle (linear per element, discontinuous across edges).
// EM fields remain continuous P2 integrated with the 25-point GaussTri(5) rule.
// Model penalty: squared intra-element gradient, saturated edge jumps, and smooth L1 prior deviation.
// Survey length cancels in the gradient term (leaving A |grad m|^2); jump weight is (A+ + A-)/(2 L^2),
// saturating at jump_s so large contrasts pay a bounded cost while fragmented jumps pay per edge.
// Turnover is below 1 decade so fragmented half-decade jumps cannot undercut sharp interfaces.
// After saturation derivatives vanish; on stop, merge off-background plateaus within 1 decade
// into constant blocks and perform a 1D line search in contrast amplitude,
// accepting only if the full objective decreases.
// Prior deviation per vertex is sqrt(jump_s^2 + d^2) - jump_s, reducing to (A/L^2) times that on constants.
// Quadratic near the prior and linear beyond jump_s so large anomalies are not over-penalized.
// Anisotropy weights weight_y, weight_z follow the nodal convention (default 1).
// phi_1 is the model penalty for a uniform +1 log10(rho) shift; initial lambda = phi_d / phi_1.
// Gradient term is exact quadratic; jump Hessian uses frozen SPD secants; prior secant is capped at 2.
// Optimizes directly in log10(rho) to avoid vanishing sigmoid derivatives at box bounds.
// Out-of-bounds forward calls clamp to the bound and add quadratic penalty (m - bound)^2.

// Barycentric coordinates for GaussTri(5) point q in [0, 24] (l0 + l1 + l2 = 1).
void dp1_barycentric(int q, double& l0, double& l1, double& l2);
// Element slopes dm/dy, dm/dz via signed area Delta (area = |Delta|/2; zero if degenerate).
void dp1_slope(double y0, double z0, double y1, double z1, double y2, double z2, double m0, double m1, double m2,
               double& dy, double& dz, double& area);
// Smallest-index earth triangle containing each vertex and its local corner index (air excluded).
bool dp1_station_dof(const std::vector<int>& tri, const std::vector<int>& attr, int node, int& tri_earth, int& local);
// Owner triangle per vertex (-1 if air-only; lowest earth triangle index wins).
bool dp1_owners(const std::vector<int>& tri, const std::vector<int>& attr, int nnode, std::vector<int>& earth_tri,
                std::vector<int>& local, std::string& error);
// Assigns block log10(rho) to all 3 element DOFs if centroid falls in block, else background.
bool dp1_paint(const ForwardMesh& mesh, const RectBlock* blocks, int nblock, double background_rho,
               std::vector<double>& m, std::string& error);
// Evaluates phi, gradient, and secant Hessian for earth-only DP1 vectors of length 3 * n_earth_tri.
// jump_s > 0 sets both edge-jump saturation scale and smooth-L1 prior radius in log10(rho).
// When m_ref = 0 and prior curvature cap is inactive, secant Hessian satisfies H * m = grad(phi).
void assemble_dp1(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double length_m,
                  double weight_y, double weight_z, double jump_s, double& phi, std::vector<double>& grad,
                  ModelHessian& out);
// Model penalty for a uniform +1 log10(rho) shift: (sqrt(jump_s^2 + 1) - jump_s) * sum(A_T / L^2).
double dp1_unit(const Mesh& mesh, double length_m, double jump_s);
// Groups off-background triangles within 1 decade into constant plateaus; skips spans <= jump_s.
// Returns false with out == m if no plateau can be merged.
bool dp1_flatten(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                 std::vector<double>& out);
// Grows plateaus from the largest anomaly outward, absorbing neighbors closer to the plateau than prior.
// Sorted by descending area-weighted |mean - ref|, up to 6 plateaus.
struct Dp1Component {
  std::vector<int> triangles;
  double mean = 0;
  double ref = 0;
  double area = 0;
};
int dp1_components(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                   std::vector<Dp1Component>& out);
// Largest connected block below depth gate with same-sign data gradient exceeding half peak.
// sign = +1 selects positive gradient (more conductive descent), -1 selects negative (z downward).
// Compares z_min against depth below local topography when below is provided, else centroid z.
// When include_offset is true, already-shifted triangles also participate in the half-peak threshold.
// Gradient, model, and prior have 3 DOFs per triangle; returns 0 if no qualifying block exists.
int dp1_half_peak(const Mesh& mesh, const std::vector<double>& grad, const std::vector<double>& m,
                  const std::vector<double>& prior, double jump_s, double z_min, int sign, std::vector<int>& triangles,
                  const std::vector<double>* below = nullptr, bool include_offset = false);
// Depth from each earth triangle centroid to the air-earth surface (z positive downward).
// depth covers earth triangles in order; returns false if no air-earth surface exists.
bool dp1_depth_below_ground(const ForwardMesh& mesh, std::vector<double>& depth, std::string& error);
// Clamps log10(rho) to [lo, hi] for forward calls and adds quadratic bound penalty outside.
void dp1_bound_map(double m, double lo, double hi, double& used, double& penalty, double& dpenalty);
// dquad aligns with all triangles x 25 quadrature points (including air); dvert aligns with vertices.
// Outputs dphi/dm (same length as m); station vertex sigma chains to its owner triangle DOF.
int dp1_chain_sigma(const std::vector<int>& tri, const std::vector<int>& attr, const std::vector<double>& m,
                    const std::vector<double>& dquad, const std::vector<double>& dvert, std::vector<double>& grad,
                    std::string& error);

int invert_dp1(const Control& control, const std::string& lib_path, InvertStatus& status);
}
