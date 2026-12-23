// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/cutcell.hpp"
#include <algorithm>
#include <cmath>
namespace inv2d {
namespace {
const double kGauss[5] = {-0.906179845939, -0.538469310106, 0.0, 0.538469310106, 0.906179845939};
const double kGaussW[5] = {0.236926885056, 0.478628670499, 0.568888888889, 0.478628670499, 0.236926885056};
const int kMaxVert = 48;
// A parameter lattice can split one large triangle into hundreds of sub-polygons.
const int kMaxPiece = 8192;
struct P2 {
  double y, z;
};
struct Poly {
  P2 v[kMaxVert];
  int n = 0;
};
struct Piece {
  Poly poly;
  double sigma = 0;
  bool fixed = false;
};
struct Box {
  double y0, y1, z0, z1, sigma;
};
double signed_area(const P2& a, const P2& b, const P2& c) {
  return 0.5 * ((b.y - a.y) * (c.z - a.z) - (c.y - a.y) * (b.z - a.z));
}
double poly_area(const Poly& p) {
  double a = 0;
  for (int i = 0; i < p.n; ++i) {
    const P2& u = p.v[i];
    const P2& v = p.v[(i + 1) % p.n];
    a += u.y * v.z - v.y * u.z;
  }
  return 0.5 * a;
}
double dist2(const P2& a, const P2& b) {
  const double dy = a.y - b.y;
  const double dz = a.z - b.z;
  return dy * dy + dz * dz;
}
bool push_pt(Poly& p, const P2& q) {
  if (p.n >= kMaxVert) return false;
  p.v[p.n++] = q;
  return true;
}
void dedup(Poly& p, double tol2) {
  if (p.n < 2) return;
  Poly out;
  for (int i = 0; i < p.n; ++i) {
    if (out.n > 0 && dist2(out.v[out.n - 1], p.v[i]) <= tol2) continue;
    if (!push_pt(out, p.v[i])) return;
  }
  if (out.n > 1 && dist2(out.v[0], out.v[out.n - 1]) <= tol2) --out.n;
  p = out;
}
bool split_half(const Poly& in, double a, double b, double c, double tol, Poly& inside, Poly& outside) {
  inside.n = 0;
  outside.n = 0;
  if (in.n < 3) return true;
  for (int i = 0; i < in.n; ++i) {
    const P2& p = in.v[i];
    const P2& q = in.v[(i + 1) % in.n];
    const double sp = a * p.y + b * p.z + c;
    const double sq = a * q.y + b * q.z + c;
    const int cp = sp > tol ? 1 : (sp < -tol ? -1 : 0);
    const int cq = sq > tol ? 1 : (sq < -tol ? -1 : 0);
    if (cp >= 0 && !push_pt(inside, p)) return false;
    if (cp <= 0 && !push_pt(outside, p)) return false;
    if (cp * cq < 0) {
      double t = sp / (sp - sq);
      if (t < 0.0) t = 0.0;
      if (t > 1.0) t = 1.0;
      const P2 r{p.y + t * (q.y - p.y), p.z + t * (q.z - p.z)};
      if (!push_pt(inside, r) || !push_pt(outside, r)) return false;
    }
  }
  const double tol2 = tol * tol;
  dedup(inside, tol2);
  dedup(outside, tol2);
  return true;
}
bool make_box(const RectBlock& block, Box& box, std::string& error) {
  if (!(block.rho > 0.0) || !std::isfinite(block.rho)) {
    error = "block resistivity must be positive";
    return false;
  }
  box.y0 = std::min(block.y0, block.y1);
  box.y1 = std::max(block.y0, block.y1);
  box.z0 = std::min(block.z0, block.z1);
  box.z1 = std::max(block.z0, block.z1);
  if (!(box.y1 > box.y0) || !(box.z1 > box.z0)) {
    error = "block has zero area";
    return false;
  }
  box.sigma = 1.0 / block.rho;
  return true;
}
bool bbox_hit(const Poly& poly, const Box& box) {
  double y0 = poly.v[0].y, y1 = y0, z0 = poly.v[0].z, z1 = z0;
  for (int i = 1; i < poly.n; ++i) {
    y0 = std::min(y0, poly.v[i].y);
    y1 = std::max(y1, poly.v[i].y);
    z0 = std::min(z0, poly.v[i].z);
    z1 = std::max(z1, poly.v[i].z);
  }
  return y1 >= box.y0 && y0 <= box.y1 && z1 >= box.z0 && z0 <= box.z1;
}
void append_gauss(const P2& a, const P2& b, const P2& c, double sigma, std::vector<CutSample>& samples) {
  const double area = std::abs(signed_area(a, b, c));
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      const double l0 = (1.0 + kGauss[i]) * (1.0 + kGauss[j]) * 0.25;
      const double l1 = (1.0 + kGauss[i]) * (1.0 - kGauss[j]) * 0.25;
      const double l2 = 1.0 - l0 - l1;
      const double qw = (1.0 + kGauss[i]) * kGaussW[i] * kGaussW[j] * 0.25;
      CutSample s;
      s.y = l0 * a.y + l1 * b.y + l2 * c.y;
      s.z = l0 * a.z + l1 * b.z + l2 * c.z;
      s.weight = qw * area;
      s.sigma = sigma;
      samples.push_back(s);
    }
  }
}
bool emit_poly(const Poly& poly, double sigma, double min_area, std::vector<CutSample>& samples, std::string& error) {
  if (poly.n < 3) return true;
  if (poly.n > kMaxVert) {
    error = "clipped polygon has too many vertices";
    return false;
  }
  for (int i = 1; i + 1 < poly.n; ++i) {
    if (std::abs(signed_area(poly.v[0], poly.v[i], poly.v[i + 1])) <= min_area) continue;
    append_gauss(poly.v[0], poly.v[i], poly.v[i + 1], sigma, samples);
  }
  return true;
}
}
bool gauss_on_triangle(double y0, double z0, double y1, double z1, double y2, double z2, double sigma,
                       std::vector<CutSample>& samples, std::string& error) {
  samples.clear();
  if (!(sigma > 0.0) || !std::isfinite(sigma)) {
    error = "conductivity must be positive";
    return false;
  }
  const P2 a{y0, z0}, b{y1, z1}, c{y2, z2};
  if (!(std::abs(signed_area(a, b, c)) > 0.0)) {
    error = "zero-area triangle";
    return false;
  }
  append_gauss(a, b, c, sigma, samples);
  return samples.size() == 25;
}
int owning_block(double y, double z, const RectBlock* blocks, int nblock) {
  if (blocks == nullptr || nblock <= 0) return -1;
  for (int i = 0; i < nblock; ++i) {
    const RectBlock& block = blocks[i];
    if (!(block.rho > 0.0) || !std::isfinite(block.rho)) continue;
    const double y0 = std::min(block.y0, block.y1);
    const double y1 = std::max(block.y0, block.y1);
    const double z0 = std::min(block.z0, block.z1);
    const double z1 = std::max(block.z0, block.z1);
    if (y >= y0 && y <= y1 && z >= z0 && z <= z1) return i;
  }
  return -1;
}
double block_sigma(double y, double z, const RectBlock* blocks, int nblock, double background_rho) {
  const int id = owning_block(y, z, blocks, nblock);
  if (id >= 0) return 1.0 / blocks[id].rho;
  return background_rho > 0.0 ? 1.0 / background_rho : 0.0;
}
bool cut_triangle(double y0, double z0, double y1, double z1, double y2, double z2, const RectBlock* blocks,
                  int nblock, double background_rho, std::vector<CutSample>& samples, std::string& error) {
  samples.clear();
  if (!(background_rho > 0.0) || !std::isfinite(background_rho)) {
    error = "background resistivity must be positive";
    return false;
  }
  if (nblock < 0 || (nblock > 0 && blocks == nullptr)) {
    error = "no blocks provided";
    return false;
  }
  const P2 a{y0, z0}, b{y1, z1}, c{y2, z2};
  const double parent = std::abs(signed_area(a, b, c));
  if (!(parent > 0.0)) {
    error = "zero-area triangle";
    return false;
  }
  const double background = 1.0 / background_rho;
  if (nblock == 0) return gauss_on_triangle(y0, z0, y1, z1, y2, z2, background, samples, error);
  std::vector<Box> boxes;
  boxes.reserve(static_cast<size_t>(nblock));
  for (int i = 0; i < nblock; ++i) {
    Box box;
    if (!make_box(blocks[i], box, error)) return false;
    boxes.push_back(box);
  }
  double scale = 1.0;
  scale = std::max(scale, std::abs(y0));
  scale = std::max(scale, std::abs(z0));
  scale = std::max(scale, std::abs(y1));
  scale = std::max(scale, std::abs(z1));
  scale = std::max(scale, std::abs(y2));
  scale = std::max(scale, std::abs(z2));
  const double tol = 1e-12 * scale;
  const double min_area = 1e-16 * std::max(parent, 1.0);
  Piece seed;
  seed.poly.n = 3;
  seed.poly.v[0] = a;
  seed.poly.v[1] = b;
  seed.poly.v[2] = c;
  seed.sigma = background;
  seed.fixed = false;
  std::vector<Piece> pieces(1, seed);
  const double half_a[4] = {1.0, -1.0, 0.0, 0.0};
  const double half_b[4] = {0.0, 0.0, 1.0, -1.0};
  for (size_t ib = 0; ib < boxes.size(); ++ib) {
    const Box& box = boxes[ib];
    const double half_c[4] = {-box.y0, box.y1, -box.z0, box.z1};
    std::vector<Piece> next;
    next.reserve(pieces.size());
    for (size_t ip = 0; ip < pieces.size(); ++ip) {
      const Piece& piece = pieces[ip];
      if (piece.fixed || !bbox_hit(piece.poly, box)) {
        next.push_back(piece);
        continue;
      }
      std::vector<Poly> rejected;
      Poly cur = piece.poly;
      bool alive = true;
      for (int h = 0; h < 4; ++h) {
        Poly inn, out;
        if (!split_half(cur, half_a[h], half_b[h], half_c[h], tol, inn, out)) {
          error = "clipped polygon has too many vertices";
          return false;
        }
        if (out.n >= 3 && std::abs(poly_area(out)) > min_area) rejected.push_back(out);
        cur = inn;
        if (cur.n < 3 || std::abs(poly_area(cur)) <= min_area) {
          alive = false;
          break;
        }
      }
      if (alive) {
        Piece kept;
        kept.poly = cur;
        kept.sigma = box.sigma;
        kept.fixed = true;
        next.push_back(kept);
      }
      for (size_t r = 0; r < rejected.size(); ++r) {
        Piece rest;
        rest.poly = rejected[r];
        rest.sigma = piece.sigma;
        rest.fixed = false;
        next.push_back(rest);
      }
      if (static_cast<int>(next.size()) > kMaxPiece) {
        error = "block cuts triangle into too many fragments";
        return false;
      }
    }
    pieces.swap(next);
  }
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (!emit_poly(pieces[i].poly, pieces[i].sigma, min_area, samples, error)) return false;
    if (samples.size() > 200000) {
      error = "block cuts triangle into too many fragments";
      return false;
    }
  }
  if (samples.empty()) {
    error = "triangle has no quadrature points";
    return false;
  }
  return true;
}
bool cut_halfplanes(double y0, double z0, double y1, double z1, double y2, double z2, const double* abc, int nline,
                    const double* sigma_of_phase, std::vector<CutSample>& samples, std::string& error) {
  samples.clear();
  if (nline < 1 || nline > 2 || abc == nullptr || sigma_of_phase == nullptr) {
    error = "level-set line not provided";
    return false;
  }
  const int nphase = 1 << nline;
  for (int p = 0; p < nphase; ++p) {
    if (!(sigma_of_phase[p] > 0.0) || !std::isfinite(sigma_of_phase[p])) {
      error = "phase conductivity must be positive";
      return false;
    }
  }
  const P2 a{y0, z0}, b{y1, z1}, c{y2, z2};
  const double parent = std::abs(signed_area(a, b, c));
  if (!(parent > 0.0)) {
    error = "zero-area triangle";
    return false;
  }
  double scale = 1.0;
  scale = std::max(scale, std::abs(y0));
  scale = std::max(scale, std::abs(z0));
  scale = std::max(scale, std::abs(y1));
  scale = std::max(scale, std::abs(z1));
  scale = std::max(scale, std::abs(y2));
  scale = std::max(scale, std::abs(z2));
  const double tol = 1e-12 * scale;
  const double min_area = 1e-16 * std::max(parent, 1.0);
  std::vector<Piece> pieces(1);
  pieces[0].poly.n = 3;
  pieces[0].poly.v[0] = a;
  pieces[0].poly.v[1] = b;
  pieces[0].poly.v[2] = c;
  pieces[0].sigma = sigma_of_phase[0];
  pieces[0].fixed = false;
  std::vector<int> phase(1, 0);
  for (int line = 0; line < nline; ++line) {
    const double la = abc[3 * line];
    const double lb = abc[3 * line + 1];
    const double lc = abc[3 * line + 2];
    const int bit = 1 << line;
    if (std::hypot(la, lb) <= tol) {
      if (lc >= 0.0) {
        for (size_t ip = 0; ip < pieces.size(); ++ip) phase[ip] |= bit;
      }
      continue;
    }
    std::vector<Piece> next;
    std::vector<int> next_phase;
    for (size_t ip = 0; ip < pieces.size(); ++ip) {
      Poly inn, out;
      if (!split_half(pieces[ip].poly, la, lb, lc, tol, inn, out)) {
        error = "clipped polygon has too many vertices";
        return false;
      }
      if (inn.n >= 3 && std::abs(poly_area(inn)) > min_area) {
        Piece kept;
        kept.poly = inn;
        kept.fixed = false;
        next.push_back(kept);
        next_phase.push_back(phase[ip] | bit);
      }
      if (out.n >= 3 && std::abs(poly_area(out)) > min_area) {
        Piece rest;
        rest.poly = out;
        rest.fixed = false;
        next.push_back(rest);
        next_phase.push_back(phase[ip]);
      }
    }
    if (next.empty()) {
      error = "level set produced empty triangle partition";
      return false;
    }
    pieces.swap(next);
    phase.swap(next_phase);
  }
  for (size_t ip = 0; ip < pieces.size(); ++ip) {
    const int id = phase[ip];
    if (id < 0 || id >= nphase) {
      error = "phase index out of bounds";
      return false;
    }
    const size_t before = samples.size();
    if (!emit_poly(pieces[ip].poly, sigma_of_phase[id], min_area, samples, error)) return false;
    for (size_t s = before; s < samples.size(); ++s) samples[s].phase = id;
  }
  if (samples.empty()) {
    error = "triangle has no quadrature points";
    return false;
  }
  return true;
}
}
