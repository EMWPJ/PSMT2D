// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/control.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/survey.hpp"
#include <string>
#include <vector>
namespace inv2d {
struct Loaded {
  Control control;
  std::vector<Datum> data;
  SurveyStatus survey;
};
bool load_survey(const std::string& control_path,
                 const std::vector<double>& mesh_station_x_m,
                 Loaded& out, std::string& error);
}
