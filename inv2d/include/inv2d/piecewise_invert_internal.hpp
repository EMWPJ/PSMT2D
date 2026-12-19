// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#ifndef INV2D_PIECEWISE_INVERT_INTERNAL_HPP
#define INV2D_PIECEWISE_INVERT_INTERNAL_HPP

#include "inv2d/piecewise.hpp"
#include "inv2d/survey.hpp"
#include <string>
#include <vector>

namespace inv2d {
namespace piecewise_detail {

extern const char* const kStopRms;
extern const char* const kStopIter;
extern const char* const kStopModel;
extern const char* const kStopDelta;
extern const char* const kMiss;

struct LogRow {
  int iter = 0;
  double rms = 0, lambda = 0, phi_d = 0, phi_m = 0, dlog = 0;
};

void fail(InvertStatus& status, int code, const std::string& message);
bool same_y(const std::vector<double>& a, const std::vector<double>& b);
bool internal_value(const Prediction& p, Quantity q, double& v);
bool write_rms_file(const std::string& path, const std::vector<Datum>& data,
                    const std::vector<double>& pred, std::string& error);
bool write_iteration_file(const std::string& path, const std::string& algorithm,
                          const std::vector<LogRow>& rows, const std::string& stop,
                          std::string& error);
bool load_survey(const Control& control, ForwardMesh& mesh, std::vector<Datum>& data,
                 SurveyStatus& survey, InvertStatus& status);

}  // namespace piecewise_detail
}  // namespace inv2d

#endif
