// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/forward.hpp"
#include <string>
namespace inv2d {
// ASCII mesh format. Header: n_nodes n_triangles n_stations.
// Followed by (y, z, rho [Ohm*m]), (i, j, k, attr [-1 air / 1 earth], 0-based),
// and station vertex indices (one per line). Lines starting with '#' are comments.
bool read_mesh(const std::string& path, ForwardMesh& mesh, std::string& error);
bool write_mesh(const std::string& path, const ForwardMesh& mesh, std::string& error);
}
