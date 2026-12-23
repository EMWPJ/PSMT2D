// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/modem.hpp"
#include "inv2d/phase.hpp"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace inv2d {
namespace {

enum class Block { None, Rho, Tipper, Skip };

std::string strip_cr(std::string s) {
  if (!s.empty() && s.back() == '\r') s.pop_back();
  return s;
}

void trim_inplace(std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  s.assign(s.substr(b, e - b));
}

std::vector<std::string> split_tokens(const std::string& line) {
  std::istringstream iss(line);
  std::vector<std::string> tok;
  std::string t;
  while (iss >> t) tok.push_back(t);
  return tok;
}

bool is_type_line(const std::string& body, Block& block) {
  if (body.find("Off_Diagonal_Rho_Phase") != std::string::npos) {
    block = Block::Rho;
    return true;
  }
  if (body.find("Full_Vertical_Components") != std::string::npos) {
    block = Block::Tipper;
    return true;
  }
  if (body.find("Impedance") != std::string::npos ||
      body.find("Phase_Tensor") != std::string::npos ||
      body.find("Interstation") != std::string::npos) {
    block = Block::Skip;
    return true;
  }
  return false;
}

double parse_double(const std::string& s) {
  size_t idx = 0;
  const double v = std::stod(s, &idx);
  if (idx != s.size()) throw std::invalid_argument("trailing");
  return v;
}

}  // namespace

std::vector<Datum> read_modem_list(const std::string& path, std::string& error) {
  error.clear();
  std::ifstream in(path);
  if (!in) {
    error = "failed to open observation file";
    return {};
  }

  std::vector<Datum> out;
  Block block = Block::None;
  bool positive = true;
  bool sign_pending = false;
  const double ln10 = std::log(10.0);
  int line_no = 0;

  auto fail = [&](const std::string& msg) {
    error = msg;
    out.clear();
  };

  std::string line;
  while (std::getline(in, line)) {
    line = strip_cr(line);
    trim_inplace(line);
    if (line.empty() || line[0] == '#') continue;
    ++line_no;

    if (line[0] == '>') {
      std::string body = line.substr(1);
      trim_inplace(body);
      Block new_block = Block::None;
      if (is_type_line(body, new_block)) {
        block = new_block;
        positive = true;
        sign_pending = true;
      } else if (sign_pending) {
        positive = (body.find('-') == std::string::npos);
        sign_pending = false;
      }
      continue;
    }

    if (sign_pending) {
      positive = true;
      sign_pending = false;
    }

    if (block == Block::Skip) continue;
    if (block == Block::None) {
      fail("Line " + std::to_string(line_no) + ": line appears before data type header");
      return {};
    }

    const auto tok = split_tokens(line);
    const size_t need = (block == Block::Rho) ? 10 : 11;
    if (tok.size() != need) {
      fail("Line " + std::to_string(line_no) + ": invalid column count");
      return {};
    }

    double period = 0;
    try {
      period = parse_double(tok[0]);
    } catch (...) {
      fail("Line " + std::to_string(line_no) + ": failed to parse line");
      return {};
    }
    if (period <= 0.0) {
      fail("Line " + std::to_string(line_no) + ": period must be positive");
      return {};
    }

    double x_m = 0;
    try {
      x_m = parse_double(tok[4]);
    } catch (...) {
      fail("Line " + std::to_string(line_no) + ": failed to parse line");
      return {};
    }

    const double freq_hz = 1.0 / period;
    const std::string& site = tok[1];
    const std::string& comp = tok[7];

    if (block == Block::Rho) {
      double value = 0;
      double sigma = 0;
      try {
        value = parse_double(tok[8]);
        sigma = parse_double(tok[9]);
      } catch (...) {
        fail("Line " + std::to_string(line_no) + ": failed to parse line");
        return {};
      }

      if (comp == "RHOXY" || comp == "RHOYX") {
        if (value <= 0.0) {
          fail("Line " + std::to_string(line_no) + ": apparent resistivity must be positive");
          return {};
        }
        Datum d{};
        d.x_m = x_m;
        d.freq_hz = freq_hz;
        d.site = site;
        d.component = comp;
        d.time_positive = positive;
        d.value = std::log10(value);
        d.sigma = sigma / (value * ln10);
        d.q = (comp == "RHOXY") ? Quantity::Log10RhoTe : Quantity::Log10RhoTm;
        out.push_back(d);
      } else if (comp == "PHSXY" || comp == "PHSYX") {
        double phase = value;
        double dummy = 0.0;
        apply_time_factor(phase, dummy, positive);
        if (comp == "PHSXY")
          phase = fold_te(phase);
        else
          phase = fold_tm(phase);
        Datum d{};
        d.x_m = x_m;
        d.freq_hz = freq_hz;
        d.site = site;
        d.component = comp;
        d.time_positive = positive;
        d.value = phase;
        d.sigma = sigma;
        d.q = (comp == "PHSXY") ? Quantity::PhaseTe : Quantity::PhaseTm;
        out.push_back(d);
      } else {
        fail("Line " + std::to_string(line_no) + ": unrecognized data component");
        return {};
      }
    } else {
      if (comp == "TX") continue;
      if (comp != "TY") {
        fail("Line " + std::to_string(line_no) + ": unrecognized data component");
        return {};
      }
      double re = 0;
      double im = 0;
      double sigma = 0;
      try {
        re = parse_double(tok[8]);
        im = parse_double(tok[9]);
        sigma = parse_double(tok[10]);
      } catch (...) {
        fail("Line " + std::to_string(line_no) + ": failed to parse line");
        return {};
      }
      double dummy = 0.0;
      apply_time_factor(dummy, im, positive);
      Datum dr{};
      dr.x_m = x_m;
      dr.freq_hz = freq_hz;
      dr.site = site;
      dr.component = "TY_R";
      dr.time_positive = positive;
      dr.q = Quantity::TipperRe;
      dr.value = re;
      dr.sigma = sigma;
      out.push_back(dr);
      Datum di{};
      di.x_m = x_m;
      di.freq_hz = freq_hz;
      di.site = site;
      di.component = "TY_I";
      di.time_positive = positive;
      di.q = Quantity::TipperIm;
      di.value = im;
      di.sigma = sigma;
      out.push_back(di);
    }
  }

  return out;
}

namespace {

std::string format_value(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.10g", v);
  return buf;
}

std::string join_tokens(const std::vector<std::string>& tok) {
  std::string line;
  for (size_t i = 0; i < tok.size(); ++i) {
    if (i > 0) line.push_back(' ');
    line += tok[i];
  }
  return line;
}

}  // namespace

bool write_predicted_list(const std::string& observation_path, const std::vector<Prediction>& predicted,
                          const std::string& output_path, std::string& error) {
  error.clear();
  std::ifstream in(observation_path);
  if (!in) {
    error = "failed to open observation file";
    return false;
  }
  std::ostringstream out;
  Block block = Block::None;
  bool positive = true;
  bool sign_pending = false;
  int line_no = 0;
  std::string line;
  while (std::getline(in, line)) {
    line = strip_cr(line);
    std::string body = line;
    trim_inplace(body);
    if (body.empty() || body[0] == '#') {
      out << line << '\n';
      continue;
    }
    ++line_no;
    if (body[0] == '>') {
      std::string text = body.substr(1);
      trim_inplace(text);
      Block new_block = Block::None;
      if (is_type_line(text, new_block)) {
        block = new_block;
        positive = true;
        sign_pending = true;
      } else if (sign_pending) {
        positive = (text.find('-') == std::string::npos);
        sign_pending = false;
      }
      out << line << '\n';
      continue;
    }
    if (sign_pending) {
      positive = true;
      sign_pending = false;
    }
    if (block == Block::Skip || block == Block::None) {
      out << line << '\n';
      continue;
    }
    auto tok = split_tokens(body);
    const size_t need = (block == Block::Rho) ? 10 : 11;
    if (tok.size() != need) {
      error = "Line " + std::to_string(line_no) + ": invalid column count";
      return false;
    }
    const std::string& comp = tok[7];
    if (block == Block::Tipper && comp == "TX") {
      out << line << '\n';
      continue;
    }
    double period = 0;
    double x_m = 0;
    try {
      period = parse_double(tok[0]);
      x_m = parse_double(tok[4]);
    } catch (...) {
      error = "Line " + std::to_string(line_no) + ": failed to parse line";
      return false;
    }
    const Prediction* pred = match_prediction(predicted, x_m, 1.0 / period);
    if (pred == nullptr) {
      error = "Line " + std::to_string(line_no) + ": predicted entry does not match station";
      return false;
    }
    if (block == Block::Rho) {
      double file_v = 0;
      if (comp == "RHOXY") file_v = pred->rho_te;
      else if (comp == "RHOYX") file_v = pred->rho_tm;
      else if (comp == "PHSXY") file_v = positive ? pred->phase_te : -pred->phase_te;
      else if (comp == "PHSYX") file_v = positive ? pred->phase_tm : -pred->phase_tm;
      else {
        error = "Line " + std::to_string(line_no) + ": unrecognized data component";
        return false;
      }
      tok[8] = format_value(file_v);
    } else if (comp == "TY") {
      tok[8] = format_value(pred->tipper_re);
      tok[9] = format_value(positive ? pred->tipper_im : -pred->tipper_im);
    } else {
      error = "Line " + std::to_string(line_no) + ": unrecognized data component";
      return false;
    }
    out << join_tokens(tok) << '\n';
  }
  std::ofstream file(output_path);
  if (!file) {
    error = "failed to write predicted data file";
    return false;
  }
  file << out.str();
  return true;
}

}  // namespace inv2d
