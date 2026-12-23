// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <string>
#include <vector>
namespace inv2d {
// Axis-aligned block: y along profile, z downward, resistivity in linear Ohm*m.
// Earlier blocks take precedence in overlaps; boundaries belong to the block.
struct RectBlock {
  double y0 = 0, y1 = 0, z0 = 0, z1 = 0, rho = 1;
};
// Quadrature sample on a parent triangle; weight is physical area weight (already includes element area).
struct CutSample {
  double y = 0, z = 0, weight = 0, sigma = 0;
  // Phase bitmask for level-set cuts; -1 for other paths.
  int phase = -1;
};
// 25-point GaussTri(5) rule on a triangle with constant conductivity sigma.
bool gauss_on_triangle(double y0, double z0, double y1, double z1, double y2, double z2, double sigma,
                       std::vector<CutSample>& samples, std::string& error);
// Subdivides quadrature only (no remeshing) when block edges cut a triangle.
// Sub-polygon weights sum to the parent triangle area.
// Continuous nodal unknowns remain log10(rho) (SIGQ v1); block resistivities parameterize this
// discontinuous conductivity directly and do not map back to nodal adjoints.
bool cut_triangle(double y0, double z0, double y1, double z1, double y2, double z2, const RectBlock* blocks,
                  int nblock, double background_rho, std::vector<CutSample>& samples, std::string& error);
// Point conductivity following cut_triangle precedence (earlier blocks win; boundary inclusive).
double block_sigma(double y, double z, const RectBlock* blocks, int nblock, double background_rho);
// Index of the owning block at (y, z), or -1 if background.
int owning_block(double y, double z, const RectBlock* blocks, int nblock);
// nline is 1 or 2; line k (a*y + b*z + c >= 0) sets bit k of the phase mask.
// abc has length 3*nline and sigma_of_phase length 2^nline; zero-gradient lines use the sign of c.
// Sample weights sum to triangle area; phase indexes sigma_of_phase.
bool cut_halfplanes(double y0, double z0, double y1, double z1, double y2, double z2, const double* abc, int nline,
                    const double* sigma_of_phase, std::vector<CutSample>& samples, std::string& error);
}
