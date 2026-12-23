// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/mesh.hpp"
#include "inv2d/optimize.hpp"
#include <string>
#include <vector>
namespace inv2d {
// L-BFGS secant pairs from the previous mesh level (ordered by earth vertices).
// Secants are not copied raw: steps s are prolonged barycentrically and gradient diffs restricted then prolonged
// to preserve s.dg across grids. Split pairs carry dg_data and dg_model separately so that
// dg = dg_data + lambda * dg_model can be reweighted on lambda changes (legacy files have split=false).
bool write_curvature(const std::string& path, const Mesh& earth, const std::vector<SecantPair>& pairs,
                     std::string& error, bool log10_coordinates = false);
bool read_curvature(const std::string& path, Mesh& earth, std::vector<SecantPair>& pairs, std::string& error, bool log10_coordinates = false);
// Returns false on geometry mismatch; pairs losing positive curvature are dropped.
bool prolong_secants(const Mesh& src, const std::vector<SecantPair>& src_pairs, const Mesh& dst,
                     std::vector<SecantPair>& dst_pairs, std::string& error);
}
