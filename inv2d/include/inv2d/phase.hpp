// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
namespace inv2d {
double fold_te(double deg);
double fold_tm(double deg);
// Signed difference between folded phases wrapped into (-90, 90] (180-deg periodic).
double phase_delta(double obs_deg, double pred_deg);
void apply_time_factor(double& phase_deg, double& tipper_imag, bool positive);
}
