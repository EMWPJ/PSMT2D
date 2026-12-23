// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/forward.hpp"
#include "inv2d/invert.hpp"
#include <string>
#include <vector>
namespace inv2d {
// Fits linear plane phi = a*y + b*z + c to three vertex values.
bool fit_level_line(double y0, double z0, double p0, double y1, double z1, double p1, double y2, double z2, double p2,
                    double& a, double& b, double& c);
// Computes zero crossing (phi_j*v_i - phi_i*v_j)/(phi_j - phi_i) when endpoints have opposite signs.
bool level_zero_on_edge(double y0, double z0, double p0, double y1, double z1, double p1, double& y, double& z);

// Segment of a zero contour split by other level sets (positive side has phi >= 0).
struct LevelSegment {
  int tri = -1;
  int level = 0;
  int phase_pos = 0;
  int phase_neg = 0;
  double y0 = 0, z0 = 0, y1 = 0, z1 = 0;
  double gy = 0, gz = 0;
  int node[3] = {-1, -1, -1};
};
// Gauss quadrature point on a level-set interface (barycentric l0, l1, l2 and arc-length weight ds).
struct LevelGauss {
  int tri = -1;
  int level = 0;
  int phase_pos = 0;
  int phase_neg = 0;
  double l0 = 0, l1 = 0, l2 = 0;
  double ds = 0;
  double gy = 0, gz = 0;
  double y = 0, z = 0;
  int node[3] = {-1, -1, -1};
};
bool level_segments(const ForwardMesh& mesh, const double* phi, int nlevel, std::vector<LevelSegment>& segments,
                    std::string& error);
bool level_interface_gauss(const ForwardMesh& mesh, const std::vector<LevelSegment>& segments,
                           std::vector<LevelGauss>& gauss, std::string& error);
// g_te is dphi/dsigma surface density; g_tm is TM field contraction.
// Positive/negative side conductivities come from phase table; accumulates into dphi[level*nnode + node].
void accumulate_level_shape(const std::vector<LevelGauss>& gauss, const double* g_te, const double* g_tm,
                            const double* sigma_phase, int nphase, int nnode, std::vector<double>& dphi);

// Child triangle inherits log10(rho) from the parent containing its centroid (0 for air).
bool inherit_log10(const ForwardMesh& parent, const std::vector<double>& parent_m, const ForwardMesh& child,
                   std::vector<double>& child_m, std::string& error);
// 1-to-4 midpoint refinement; child triangles copy parent value.
bool refine_inherited(const ForwardMesh& src, const std::vector<double>& src_m, ForwardMesh& dst,
                      std::vector<double>& dst_m, std::string& error);
// Interior earth-edge jump penalty: phi_m = sum (edge_len / centroid_dist) * (m_i - m_j)^2.
// Unscaled by L^2 to avoid 1e10 diagonal preconditioning stiffness on fine core elements.
// edge_len / centroid_dist is dimensionless and matches nodal curvature energy scale.
void piecewise_jump(const ForwardMesh& mesh, const std::vector<double>& m, double length_m, double& phi_m,
                    std::vector<double>& grad, std::vector<double>* diag);
// Smooth edge TV: phi_m = sum (edge_len / centroid_dist) * sqrt((m_i - m_j)^2 + eps^2).
// eps ensures differentiability (flat-model diagonal ~ 1/eps; keep eps >= 0.01).
void piecewise_tv(const ForwardMesh& mesh, const std::vector<double>& m, double length_m, double eps, double& phi_m,
                  std::vector<double>& grad, std::vector<double>* diag);
// Sum of area-averaged |grad phi|^2 across all level-set functions over earth.
void level_dirichlet(const ForwardMesh& mesh, const double* phi, int nnode, int nlevel, double& energy,
                     std::vector<double>& grad, std::vector<double>* diag);

bool read_log10_table(const std::string& path, std::vector<double>& values, std::string& error);
bool write_log10_table(const std::string& path, const std::vector<double>& values, std::string& error);
// Header: nlevel nphase nnode, followed by nphase log10(rho) values and level-major nodal phi.
bool read_level_table(const std::string& path, int& nlevel, std::vector<double>& phase_log10, int nnode,
                      std::vector<double>& phi, std::string& error);
bool write_level_table(const std::string& path, int nlevel, const std::vector<double>& phase_log10, int nnode,
                       const std::vector<double>& phi, std::string& error);

// Quadrature samples for one earth triangle under the active request (air excluded).
bool earth_piece_samples(const ForwardMesh& mesh, const ForwardRequest& request, int tri,
                         std::vector<CutSample>& samples, std::string& error);
// Nodal conductivity and owning unknown slot (triangle index for piecewise, phase index for level-set).
struct VertexSigma {
  double sigma = 0;
  int slot = -1;
};
VertexSigma vertex_sigma_of(const ForwardMesh& mesh, const ForwardRequest& request, int node);

int invert_piecewise(const Control& control, const std::string& lib_path, InvertStatus& status);
int invert_levelset(const Control& control, const std::string& lib_path, InvertStatus& status);
}
