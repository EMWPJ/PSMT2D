// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/survey.hpp"
#include <cmath>
#include <unordered_map>
namespace inv2d {
SurveyStatus check_survey(const std::vector<Datum>& data, const std::vector<double>& mesh_station_x_m) {
  SurveyStatus st{};
  st.ok = false;
  if (data.empty()) {
    st.reason = "no valid observations remain after filtering missing/TX entries";
    st.length_m = 0;
    st.n_station = 0;
    st.n_data = 0;
    return st;
  }
  for (const Datum& d : data) {
    if (d.sigma <= 0) {
      st.reason = "data error must be positive";
      return st;
    }
  }
  struct StaAgg {
    double sum_x = 0;
    int n = 0;
  };
  std::unordered_map<std::string, std::size_t> site_idx;
  std::vector<StaAgg> stas;
  for (const Datum& d : data) {
    const auto it = site_idx.find(d.site);
    if (it == site_idx.end()) {
      site_idx[d.site] = stas.size();
      StaAgg a{};
      a.sum_x = d.x_m;
      a.n = 1;
      stas.push_back(a);
    } else {
      stas[it->second].sum_x += d.x_m;
      stas[it->second].n += 1;
    }
  }
  st.n_data = static_cast<int>(data.size());
  st.n_station = static_cast<int>(stas.size());
  if (st.n_station < 4) {
    st.reason = "fewer than 4 stations";
    return st;
  }
  if (st.n_data < 20) {
    st.reason = "fewer than 20 valid observations";
    return st;
  }
  double min_x = 0;
  double max_x = 0;
  bool first = true;
  for (const StaAgg& a : stas) {
    const double mx = a.sum_x / a.n;
    if (first) {
      min_x = max_x = mx;
      first = false;
    } else {
      if (mx < min_x) min_x = mx;
      if (mx > max_x) max_x = mx;
    }
  }
  st.length_m = max_x - min_x;
  if (st.length_m < 1.0) {
    st.reason = "outermost station span is less than 1 m";
    return st;
  }
  for (const StaAgg& a : stas) {
    const double mx = a.sum_x / a.n;
    double best = 0;
    bool mesh_first = true;
    for (double gx : mesh_station_x_m) {
      const double dist = std::abs(mx - gx);
      if (mesh_first || dist < best) {
        best = dist;
        mesh_first = false;
      }
    }
    if (mesh_station_x_m.empty() || best > 1.0) {
      st.reason = "station horizontal coordinate differs from mesh vertex by > 1 m";
      return st;
    }
  }
  st.ok = true;
  st.reason.clear();
  return st;
}
}
