// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/forward.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/mesh.hpp"
#include <string>
#include <vector>
namespace inv2d {
// Interpolates earth log10(rho) from source to target mesh via C1 Powell-Sabin splines.
// Updates only earth vertices on the target mesh; air vertices remain unchanged.
// Returns true on success; sets error and returns false if any evaluated value is non-finite.
bool imprint_log10(const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max, std::string& error);
// bounded_ps clamps transferred values to the source triangle's nodal min/max range.
// Modifies only out-of-range target vertices by the minimal change needed.
bool imprint_log10(const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max,
                   std::string& error, bool bounded_ps);

// Implicit P1 low-pass filter on earth log10(rho): (M + h^2 K) s = M m.
// h is the median earth edge length; K and M are P1 stiffness and mass matrices (air untouched).
// Preserves constant fields; filter scale depends solely on mesh geometry.
bool lowpass_log10(ForwardMesh& mesh, double rho_min, double rho_max, std::string& error);

// Cached Powell-Sabin transfer operator from model mesh to forward mesh.
// prepare locates hits once; apply writes target rho; adjoint pulls dphi/dlog10(rho) back to source.
struct Log10Pull {
  std::vector<int> src_full;
  Mesh src_earth;
  struct Hit {
    int node;
    int tri;
    double y, z;
  };
  std::vector<Hit> hits;
  std::vector<std::vector<GradientColumn>> jac;
};

bool prepare_log10_pull(const ForwardMesh& src, const ForwardMesh& dst, Log10Pull& pull, std::string& error);
bool apply_log10_pull(const Log10Pull& pull, const ForwardMesh& src, ForwardMesh& dst, double rho_min, double rho_max,
                      std::vector<char>& clipped, std::string& error);
bool adjoint_log10_pull(const Log10Pull& pull, const std::vector<double>& m_src, const std::vector<double>& w_dst,
                        const std::vector<char>& clipped, std::vector<double>& w_src, std::string& error);
}
