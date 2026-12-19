// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

#include "inv2d/dp1.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/piecewise.hpp"
#include "inv2d/survey.hpp"

#include <string>
#include <vector>

namespace inv2d {
namespace dp1_internal {

struct LogRow {
  int iter = 0;
  double rms = 0, lambda = 0, phi_d = 0, phi_m = 0, dlog = 0;
};

bool ensure_dir(const std::string& path);
void fail(InvertStatus& status, int code, const std::string& message);
bool same_y(const std::vector<double>& a, const std::vector<double>& b);
bool internal_value(const Prediction& p, Quantity q, double& v);
std::string component_name(const Datum& d);
bool write_rms_file(const std::string& path, const std::vector<Datum>& data,
                    const std::vector<double>& pred, std::string& error);
bool write_iteration_file(const std::string& path, const std::string& algorithm,
                          const std::vector<LogRow>& rows, const std::string& stop,
                          std::string& error);
double resistivity_log_sigma(const std::vector<Datum>& data);
bool load_survey(const Control& control, ForwardMesh& mesh, std::vector<Datum>& data,
                 SurveyStatus& survey, InvertStatus& status);
double dot(const std::vector<double>& a, const std::vector<double>& b);
double hessian_hmax(const ModelHessian& H);
bool same_topology(const ForwardMesh& a, const ForwardMesh& b);
bool earth_coefficients(const ForwardMesh& mesh, std::vector<double>& m, std::string& error);

}  // namespace dp1_internal
}  // namespace inv2d
