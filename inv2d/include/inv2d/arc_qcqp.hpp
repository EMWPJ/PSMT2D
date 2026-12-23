// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <array>
#include <string>
#include <vector>
namespace inv2d {
// Row-major symmetric K (SPD), G (PSD). Origin must satisfy c<=0 and box_b>=0.
// min b'y + .5 y'K y, subject y'G y + 2h'y + c <= 0,
//                                      box_a[i]'y <= box_b[i].
struct ArcQCQP {
 std::array<double,4> K{{1,0,0,1}},G{{0,0,0,0}};
 std::array<double,2> b{{0,0}},h{{0,0}};
 double c=0;
 std::vector<std::array<double,2>> box_a;
 std::vector<double> box_b;
};
struct ArcQCQPResult {
 bool success=false;
 std::array<double,2> y{{0,0}};
 // Data-constraint multiplier for a nondegenerate candidate. Not an NLP certificate.
 double mu=0;
 std::string reason;
};
ArcQCQPResult solve_arc_qcqp(const ArcQCQP&);
}
