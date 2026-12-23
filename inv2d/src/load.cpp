// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/load.hpp"
#include "inv2d/modem.hpp"

namespace inv2d {

bool load_survey(const std::string& control_path,
                 const std::vector<double>& mesh_station_x_m,
                 Loaded& out, std::string& error) {
  if (!read_control(control_path, out.control, error)) return false;

  out.data = read_modem_list(out.control.data_path, error);
  if (!error.empty()) return false;

  out.survey = check_survey(out.data, mesh_station_x_m);
  if (!out.survey.ok) {
    error = out.survey.reason;
    return false;
  }

  error.clear();
  return true;
}

}  // namespace inv2d
