// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

// Alternative parameterization data-gradient drivers:
//   - block_data_gradient     (geometric axis-aligned blocks / lattice)
//   - piecewise_data_gradient (per-element constant or nodal level-set)
//   - dp1_data_gradient       (discontinuous P1 per-element conductivity)

#include "inv2d/forward_internal.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/piecewise.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace inv2d {
using namespace fwd_internal;

int block_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                        const ForwardRequest& request, std::vector<double>& dphi_dlog10, double& phi, std::string& error,
                        std::vector<Prediction>* predictions, bool with_gradient) {
  if (!request.geometric_sigma || request.nblock < 1 || request.blocks == nullptr) {
    error = "block gradient requires geometric conductivity";
    return 1;
  }
  ForwardRequest req = request;
  req.geometric_sigma = true;
  std::vector<Prediction> pred;
  std::vector<double> dquad, dvert;
  std::vector<int> mode_te, mode_tm;
  active_modes(data, freqs, mode_te, mode_tm);
  const int* te_mask = mode_te.empty() ? nullptr : mode_te.data();
  const int* tm_mask = mode_tm.empty() ? nullptr : mode_tm.data();
  bool fused = false;
  if (with_gradient) {
    FreqHookCtx ctx;
    ctx.data = &data;
    ctx.freqs = &freqs;
    ctx.error = &error;
    const int rc = run_forward(mesh, freqs, req, pred, error, nullptr, 0, &dquad, &dvert, inv2d_on_freq, &ctx, 0,
                               nullptr, nullptr, te_mask, tm_mask, false);
    if (rc == 0) fused = true;
    else if (rc != 9) return rc;
    else error.clear();
  }
  if (!fused) {
    const int rc0 = run_forward(mesh, freqs, req, pred, error, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc0 != 0) return rc0;
  }
  if (freqs.empty() || pred.size() % freqs.size() != 0) {
    error = "station count mismatch";
    return 1;
  }
  const int nfreq = static_cast<int>(freqs.size());
  const int nstat = static_cast<int>(pred.size() / freqs.size());
  std::vector<double> draw;
  double* draw_ptr = nullptr;
  if (!fused && with_gradient) {
    draw.assign(static_cast<size_t>(nfreq * nstat * 6), 0.0);
    draw_ptr = draw.data();
  }
  phi = 0.0;
  if (contribute_phi_draw(pred, nstat, freqs, data, draw_ptr, -1, phi, error) != 0) return 1;
  if (!with_gradient) {
    if (predictions != nullptr) *predictions = pred;
    dphi_dlog10.assign(static_cast<size_t>(req.nblock), 0.0);
    return 0;
  }
  if (!fused) {
    const int rc1 = run_forward(mesh, freqs, req, pred, error, draw.data(), nstat, &dquad, &dvert, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc1 != 0) return rc1;
  }
  if (predictions != nullptr) *predictions = pred;
  std::vector<GeoHit> hits;
  std::vector<std::uint32_t> counts;
  std::vector<float> sig_e;
  if (collect_geometric(mesh, req, hits, counts, sig_e, error) != 0) return 1;
  if (hits.size() != dquad.size()) {
    error = "quadrature samples and derivatives mismatch";
    return 1;
  }
  if (dvert.size() != mesh.y.size()) {
    error = "vertex derivatives do not match mesh";
    return 1;
  }
  std::vector<char> earth_node(mesh.y.size(), 0);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = mesh.tri[3 * t + static_cast<size_t>(k)];
      if (id >= 0 && id < static_cast<int>(earth_node.size())) earth_node[static_cast<size_t>(id)] = 1;
    }
  }
  dphi_dlog10.assign(static_cast<size_t>(req.nblock), 0.0);
  const double chain = -std::log(10.0);
  for (size_t s = 0; s < hits.size(); ++s) {
    const int b = hits[s].block;
    if (b < 0 || b >= req.nblock) continue;
    const double g = dquad[s] * chain * hits[s].sigma;
    if (!std::isfinite(g)) {
      error = "block gradient is non-finite";
      return 1;
    }
    dphi_dlog10[static_cast<size_t>(b)] += g;
  }
  Lattice grid;
  if (req.lattice_grid) {
    grid.y0 = req.lattice_y0;
    grid.y1 = req.lattice_y1;
    grid.z0 = req.lattice_z0;
    grid.z1 = req.lattice_z1;
    grid.ny = req.lattice_ny;
    grid.nz = req.lattice_nz;
  }
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    if (!earth_node[i] || mesh.rho[i] <= 0.0) continue;
    const double y = std::strtod(sci(mesh.y[i]).c_str(), nullptr);
    const double z = std::strtod(sci(mesh.z[i]).c_str(), nullptr);
    const int b = req.lattice_grid ? lattice_cell(grid, y, z) : owning_block(y, z, req.blocks, req.nblock);
    if (b < 0) continue;
    const double sigma = 1.0 / req.blocks[b].rho;
    const double g = dvert[i] * chain * sigma;
    if (!std::isfinite(g)) {
      error = "block gradient is non-finite";
      return 1;
    }
    dphi_dlog10[static_cast<size_t>(b)] += g;
  }
  return 0;
}
int piecewise_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                            const ForwardRequest& request, std::vector<double>& dlog10, std::vector<double>* dphi_level,
                            double& phi, std::string& error, std::vector<Prediction>* predictions, bool with_gradient) {
  const bool per_element = request.element_log10 != nullptr;
  const bool per_level = request.nlevel > 0;
  if (per_element == per_level) {
    error = per_element ? "element-constant and level-set modes cannot be combined" : "piecewise gradient requires element-constant or level-set mode";
    return 1;
  }
  ForwardRequest req = request;
  req.geometric_sigma = true;
  req.level_npoint = 0;
  req.level_elem = nullptr;
  req.level_l0 = nullptr;
  req.level_l1 = nullptr;
  req.level_gte = nullptr;
  req.level_gtm = nullptr;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  const int nslot = per_element ? ntri : req.nphase;
  std::vector<LevelGauss> gauss;
  std::vector<int> elem;
  std::vector<double> l0, l1, g_te, g_tm;
  if (with_gradient && per_level) {
    std::vector<LevelSegment> segments;
    if (!level_segments(mesh, req.level_phi, req.nlevel, segments, error)) return 1;
    if (!level_interface_gauss(mesh, segments, gauss, error)) return 1;
    elem.resize(gauss.size());
    l0.resize(gauss.size());
    l1.resize(gauss.size());
    g_te.assign(gauss.size(), 0.0);
    g_tm.assign(gauss.size(), 0.0);
    for (size_t s = 0; s < gauss.size(); ++s) {
      elem[s] = gauss[s].tri;
      l0[s] = gauss[s].l0;
      l1[s] = gauss[s].l1;
    }
    if (!gauss.empty()) {
      req.level_npoint = static_cast<int>(gauss.size());
      req.level_elem = elem.data();
      req.level_l0 = l0.data();
      req.level_l1 = l1.data();
      req.level_gte = g_te.data();
      req.level_gtm = g_tm.data();
    }
  }
  std::vector<Prediction> pred;
  std::vector<double> dquad, dvert;
  std::vector<int> mode_te, mode_tm;
  active_modes(data, freqs, mode_te, mode_tm);
  const int* te_mask = mode_te.empty() ? nullptr : mode_te.data();
  const int* tm_mask = mode_tm.empty() ? nullptr : mode_tm.data();
  bool fused = false;
  if (with_gradient) {
    FreqHookCtx ctx;
    ctx.data = &data;
    ctx.freqs = &freqs;
    ctx.error = &error;
    const int rc = run_forward(mesh, freqs, req, pred, error, nullptr, 0, &dquad, &dvert, inv2d_on_freq, &ctx, 0,
                               nullptr, nullptr, te_mask, tm_mask, false);
    if (rc == 0) fused = true;
    else if (rc != 9) return rc;
    else error.clear();
  }
  if (!fused) {
    const int rc0 = run_forward(mesh, freqs, req, pred, error, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc0 != 0) return rc0;
  }
  if (freqs.empty() || pred.size() % freqs.size() != 0) {
    error = "station count mismatch";
    return 1;
  }
  const int nfreq = static_cast<int>(freqs.size());
  const int nstat = static_cast<int>(pred.size() / freqs.size());
  std::vector<double> draw;
  double* draw_ptr = nullptr;
  if (!fused && with_gradient) {
    draw.assign(static_cast<size_t>(nfreq * nstat * 6), 0.0);
    draw_ptr = draw.data();
  }
  phi = 0.0;
  if (contribute_phi_draw(pred, nstat, freqs, data, draw_ptr, -1, phi, error) != 0) return 1;
  if (!with_gradient) {
    if (predictions != nullptr) *predictions = pred;
    dlog10.assign(static_cast<size_t>(nslot), 0.0);
    if (dphi_level != nullptr) dphi_level->assign(static_cast<size_t>(req.nlevel) * static_cast<size_t>(nnode), 0.0);
    return 0;
  }
  if (!fused) {
    const int rc1 = run_forward(mesh, freqs, req, pred, error, draw.data(), nstat, &dquad, &dvert, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc1 != 0) return rc1;
  }
  if (predictions != nullptr) *predictions = pred;
  std::vector<GeoHit> hits;
  std::vector<std::uint32_t> counts;
  std::vector<float> sig_e;
  if (collect_geometric(mesh, req, hits, counts, sig_e, error) != 0) return 1;
  if (hits.size() != dquad.size()) {
    error = "quadrature samples and derivatives mismatch";
    return 1;
  }
  if (dvert.size() != mesh.y.size()) {
    error = "vertex derivatives do not match mesh";
    return 1;
  }
  dlog10.assign(static_cast<size_t>(nslot), 0.0);
  const double chain = -std::log(10.0);
  for (size_t s = 0; s < hits.size(); ++s) {
    const int b = hits[s].block;
    if (b < 0 || b >= nslot) continue;
    const double g = dquad[s] * chain * hits[s].sigma;
    if (!std::isfinite(g)) {
      error = "piecewise gradient is non-finite";
      return 1;
    }
    dlog10[static_cast<size_t>(b)] += g;
  }
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    const VertexSigma owner = vertex_sigma_of(mesh, req, static_cast<int>(i));
    if (owner.slot < 0 || owner.slot >= nslot || !(owner.sigma > 0.0)) continue;
    const double g = dvert[i] * chain * owner.sigma;
    if (!std::isfinite(g)) {
      error = "piecewise gradient is non-finite";
      return 1;
    }
    dlog10[static_cast<size_t>(owner.slot)] += g;
  }
  if (per_level) {
    if (dphi_level == nullptr) {
      error = "level-set gradient output pointer is null";
      return 1;
    }
    dphi_level->assign(static_cast<size_t>(req.nlevel) * static_cast<size_t>(nnode), 0.0);
    std::vector<double> sigma(static_cast<size_t>(req.nphase));
    for (int p = 0; p < req.nphase; ++p) sigma[static_cast<size_t>(p)] = std::pow(10.0, -req.phase_log10[p]);
    if (g_te.size() != gauss.size()) {
      error = "level-set interface derivative not returned";
      return 1;
    }
    accumulate_level_shape(gauss, g_te.data(), g_tm.data(), sigma.data(), req.nphase, nnode, *dphi_level);
  }
  return 0;
}
int dp1_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                      const ForwardRequest& request, std::vector<double>& dphi_dm, double& phi, std::string& error,
                      std::vector<Prediction>* predictions, bool with_gradient) {
  if (request.dp1_log10 == nullptr || request.dp1_n < 3) {
    error = "DP1 gradient requires per-triangle log10(rho)";
    return 1;
  }
  if (request.geometric_sigma) {
    error = "DP1 does not support cut-cell meshes";
    return 1;
  }
  ForwardRequest req = request;
  req.geometric_sigma = false;
  req.element_log10 = nullptr;
  req.element_n = 0;
  req.nlevel = 0;
  req.level_phi = nullptr;
  req.phase_log10 = nullptr;
  req.nphase = 0;
  const int nunk = req.dp1_n;
  std::vector<Prediction> pred;
  std::vector<double> dquad, dvert;
  std::vector<int> mode_te, mode_tm;
  active_modes(data, freqs, mode_te, mode_tm);
  const int* te_mask = mode_te.empty() ? nullptr : mode_te.data();
  const int* tm_mask = mode_tm.empty() ? nullptr : mode_tm.data();
  bool fused = false;
  if (with_gradient) {
    FreqHookCtx ctx;
    ctx.data = &data;
    ctx.freqs = &freqs;
    ctx.error = &error;
    const int rc = run_forward(mesh, freqs, req, pred, error, nullptr, 0, &dquad, &dvert, inv2d_on_freq, &ctx, 0,
                               nullptr, nullptr, te_mask, tm_mask, false);
    if (rc == 0) fused = true;
    else if (rc != 9) return rc;
    else error.clear();
  }
  if (!fused) {
    const int rc0 = run_forward(mesh, freqs, req, pred, error, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc0 != 0) return rc0;
  }
  if (freqs.empty() || pred.size() % freqs.size() != 0) {
    error = "station count mismatch";
    return 1;
  }
  const int nfreq = static_cast<int>(freqs.size());
  const int nstat = static_cast<int>(pred.size() / freqs.size());
  std::vector<double> draw;
  double* draw_ptr = nullptr;
  if (!fused && with_gradient) {
    draw.assign(static_cast<size_t>(nfreq * nstat * 6), 0.0);
    draw_ptr = draw.data();
  }
  phi = 0.0;
  if (contribute_phi_draw(pred, nstat, freqs, data, draw_ptr, -1, phi, error) != 0) return 1;
  if (!with_gradient) {
    if (predictions != nullptr) *predictions = pred;
    dphi_dm.assign(static_cast<size_t>(nunk), 0.0);
    return 0;
  }
  if (!fused) {
    const int rc1 = run_forward(mesh, freqs, req, pred, error, draw.data(), nstat, &dquad, &dvert, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, false);
    if (rc1 != 0) return rc1;
  }
  if (predictions != nullptr) *predictions = pred;
  if (dvert.size() != mesh.y.size()) {
    error = "vertex derivatives do not match mesh";
    return 1;
  }
  std::vector<double> coeff(req.dp1_log10, req.dp1_log10 + nunk);
  if (dp1_chain_sigma(mesh.tri, mesh.attr, coeff, dquad, dvert, dphi_dm, error) != 0) return 1;
  return 0;
}

}  // namespace inv2d
