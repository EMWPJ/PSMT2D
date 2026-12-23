// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <string>
namespace inv2d {
enum class Quantity { Log10RhoTe, PhaseTe, Log10RhoTm, PhaseTm, TipperRe, TipperIm };
struct Datum {
  double x_m;
  double freq_hz;
  Quantity q;
  double value;
  double sigma;
  std::string site;
  std::string component;
  bool time_positive = true;
};
}
