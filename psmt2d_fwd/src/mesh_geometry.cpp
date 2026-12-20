// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Mixed-order P2/P4 DOF numbering, station derivative stencils, and CSR sparsity/scatter construction.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <utility>

namespace psmt2d {

void SolverSession::build_csr_and_scatter(
    SparseSolverBank& ph, bool earth_only,
    std::vector<std::vector<ScatterEntry>>& upper_scatter,
    std::vector<std::vector<BcEntry>>& bc_entries) {
  ph.full_to_red.assign(ndof, -1);
  ph.red_to_full.clear();
  ph.n = 0;
  for (int i = 0; i < ndof; ++i) {
    const bool fixed = is_bc[i] || (earth_only && is_air_dof[i]);
    if (!fixed) {
      ph.full_to_red[i] = ph.n++;
      ph.red_to_full.push_back(i);
    }
  }
  // Thread-local RHS/solution buffers are allocated on demand during back-substitution.

  std::vector<std::vector<int>> adj(ph.n);
  for (int e = 0; e < nt; ++e) {
    const ElementData& el = elems[e];
    if (earth_only && el.attr < 0) continue;
    for (int k = 0; k < el.nloc; ++k) {
      const int rk = ph.full_to_red[el.gdof[k]];
      if (rk < 0) continue;
      for (int l = 0; l < el.nloc; ++l) {
        const int rl = ph.full_to_red[el.gdof[l]];
        if (rl >= rk) adj[rk].push_back(rl);
      }
    }
  }

  ph.row_ptr.assign(ph.n + 1, 0);
  ph.col_idx.clear();
  for (int r = 0; r < ph.n; ++r) {
    auto& row = adj[r];
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
    for (int c : row) ph.col_idx.push_back(c);
    ph.row_ptr[r + 1] = static_cast<int>(ph.col_idx.size());
  }
  ph.nnz_u = static_cast<int>(ph.col_idx.size());
  ph.pattern_bound = false;

  upper_scatter.assign(nt, {});
  bc_entries.assign(nt, {});
  for (int e = 0; e < nt; ++e) {
    const ElementData& el = elems[e];
    if (earth_only && el.attr < 0) continue;
    const int n = el.nloc;
    for (int k = 0; k < n; ++k) {
      const int rk = ph.full_to_red[el.gdof[k]];
      if (rk < 0) continue;
      const int row_beg = ph.row_ptr[rk];
      const int row_end = ph.row_ptr[rk + 1];
      for (int l = 0; l < n; ++l) {
        const int gl = el.gdof[l];
        const int rl = ph.full_to_red[gl];
        const int loc_idx = k * n + l;
        if (rl < 0) {
          bc_entries[e].push_back({rk, gl, loc_idx});
        } else if (rl >= rk) {
          const auto it = std::lower_bound(ph.col_idx.begin() + row_beg,
                                           ph.col_idx.begin() + row_end, rl);
          upper_scatter[e].push_back({loc_idx, static_cast<int>(it - ph.col_idx.begin())});
        }
      }
    }
  }
}

namespace {

struct EdgeInfo {
  int count = 0;
  int order = 4;
  int dof_base = -1;
};

bool build_edge_dofs_and_elements(SolverSession& sess,
                                  std::map<EdgeKey, EdgeInfo>& edges,
                                  size_t& mat_total) {
  sess.x0 = 1e300;
  sess.x1 = -1e300;
  sess.stations.clear();
  for (int i = 0; i < sess.nv; ++i) {
    if (!std::isfinite(sess.vy[i]) || !std::isfinite(sess.vz[i])) return false;
    sess.x0 = std::min(sess.x0, sess.vy[i]);
    sess.x1 = std::max(sess.x1, sess.vy[i]);
    if (sess.vmarker[i] == 99) sess.stations.push_back(i);
  }
  if (sess.stations.empty()) return false;

  // Assign conforming edge orders (minimum order across incident elements).
  edges.clear();
  for (int e = 0; e < sess.nt; ++e) {
    const int v[3] = {sess.tri_v_cache[3 * e], sess.tri_v_cache[3 * e + 1], sess.tri_v_cache[3 * e + 2]};
    for (int s = 0; s < 3; ++s) {
      EdgeInfo& ei = edges[make_edge(v[(s + 1) % 3], v[(s + 2) % 3])];
      ei.count++;
      ei.order = std::min(ei.order, sess.orders_cache[e]);
    }
  }

  sess.dof_y = sess.vy;
  sess.dof_z = sess.vz;
  for (auto& kv : edges) {
    const EdgeKey& ek = kv.first;
    EdgeInfo& ei = kv.second;
    ei.dof_base = static_cast<int>(sess.dof_y.size());
    if (ei.order == 2) {
      sess.dof_y.push_back(0.5 * (sess.vy[ek.a] + sess.vy[ek.b]));
      sess.dof_z.push_back(0.5 * (sess.vz[ek.a] + sess.vz[ek.b]));
    } else {
      for (int k = 1; k <= 3; ++k) {
        const double t = 0.25 * static_cast<double>(k);
        sess.dof_y.push_back((1.0 - t) * sess.vy[ek.a] + t * sess.vy[ek.b]);
        sess.dof_z.push_back((1.0 - t) * sess.vz[ek.a] + t * sess.vz[ek.b]);
      }
    }
  }

  // Build element connectivity, metric tensors, and P4-to-P2 edge transition constraints.
  sess.elems.assign(sess.nt, ElementData{});
  sess.p2_elems.clear();
  sess.p4u_elems.clear();
  sess.p4c_elems.clear();
  sess.earth_p2_elems.clear();
  sess.earth_p4u_elems.clear();
  sess.earth_p4c_elems.clear();

  mat_total = 0;
  for (int e = 0; e < sess.nt; ++e) {
    ElementData& el = sess.elems[e];
    el.v[0] = sess.tri_v_cache[3 * e];
    el.v[1] = sess.tri_v_cache[3 * e + 1];
    el.v[2] = sess.tri_v_cache[3 * e + 2];
    el.attr = sess.tri_attr_cache[e];
    el.order = sess.orders_cache[e];

    const double y0 = sess.vy[el.v[0]], z0 = sess.vz[el.v[0]];
    const double y1 = sess.vy[el.v[1]], z1 = sess.vz[el.v[1]];
    const double y2 = sess.vy[el.v[2]], z2 = sess.vz[el.v[2]];
    const double det = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0);
    el.area = 0.5 * std::abs(det);
    if (!(el.area > 0.0)) return false;

    el.gl[0][0] = (z1 - z2) / det; el.gl[0][1] = (y2 - y1) / det;
    el.gl[1][0] = (z2 - z0) / det; el.gl[1][1] = (y0 - y2) / det;
    el.gl[2][0] = (z0 - z1) / det; el.gl[2][1] = (y1 - y0) / det;
    el.g00 = el.gl[0][0] * el.gl[0][0] + el.gl[0][1] * el.gl[0][1];
    el.g01 = el.gl[0][0] * el.gl[1][0] + el.gl[0][1] * el.gl[1][1];
    el.g11 = el.gl[1][0] * el.gl[1][0] + el.gl[1][1] * el.gl[1][1];
    std::memset(el.T, 0, sizeof(el.T));
    el.p4_identity = false;
    el.t_nz.clear();

    if (el.order == 2) {
      el.nloc = 6;
      el.gdof[0] = el.v[0];
      el.gdof[1] = el.v[1];
      el.gdof[2] = el.v[2];
      for (int s = 0; s < 3; ++s) {
        el.gdof[3 + s] = edges.at(make_edge(el.v[(s + 1) % 3], el.v[(s + 2) % 3])).dof_base;
      }
      sess.p2_elems.push_back(e);
      if (el.attr >= 0) sess.earth_p2_elems.push_back(e);
    } else {
      int loc = 0;
      for (int k = 0; k < 3; ++k) {
        el.gdof[loc] = el.v[k];
        el.T[k][loc] = 1.0;
        ++loc;
      }
      bool all_p4 = true;
      for (int s = 0; s < 3; ++s) {
        const int u_loc = (s + 1) % 3, v_loc = (s + 2) % 3;
        const int u_id = el.v[u_loc], v_id = el.v[v_loc];
        const EdgeInfo& ei = edges.at(make_edge(u_id, v_id));
        const int p4_e0 = 3 + 3 * s;
        if (ei.order == 4) {
          for (int k = 0; k < 3; ++k) {
            const int idx = (u_id < v_id) ? (ei.dof_base + k) : (ei.dof_base + 2 - k);
            el.gdof[loc] = idx;
            el.T[p4_e0 + k][loc] = 1.0;
            ++loc;
          }
        } else {
          // Constrain quartic edge nodes to quadratic interpolation along shared P2 edge.
          all_p4 = false;
          const int mid_loc = loc;
          el.gdof[mid_loc] = ei.dof_base;
          ++loc;
          el.T[p4_e0 + 0][u_loc] = 0.375;
          el.T[p4_e0 + 0][v_loc] = -0.125;
          el.T[p4_e0 + 0][mid_loc] = 0.75;
          el.T[p4_e0 + 1][mid_loc] = 1.0;
          el.T[p4_e0 + 2][u_loc] = -0.125;
          el.T[p4_e0 + 2][v_loc] = 0.375;
          el.T[p4_e0 + 2][mid_loc] = 0.75;
        }
      }
      const double b_coords[3][3] = {{0.5, 0.25, 0.25}, {0.25, 0.5, 0.25}, {0.25, 0.25, 0.5}};
      for (int k = 0; k < 3; ++k) {
        const int id = static_cast<int>(sess.dof_y.size());
        sess.dof_y.push_back(b_coords[k][0] * y0 + b_coords[k][1] * y1 + b_coords[k][2] * y2);
        sess.dof_z.push_back(b_coords[k][0] * z0 + b_coords[k][1] * z1 + b_coords[k][2] * z2);
        el.gdof[loc] = id;
        el.T[12 + k][loc] = 1.0;
        ++loc;
      }
      el.nloc = loc;
      el.p4_identity = all_p4;
      if (all_p4) {
        sess.p4u_elems.push_back(e);
        if (el.attr >= 0) sess.earth_p4u_elems.push_back(e);
      } else {
        for (int k = 0; k < 15; ++k) {
          for (int j = 0; j < el.nloc; ++j) {
            if (el.T[k][j] != 0.0) el.t_nz.push_back({k, j, el.T[k][j]});
          }
        }
        sess.p4c_elems.push_back(e);
        if (el.attr >= 0) sess.earth_p4c_elems.push_back(e);
      }
    }
    el.mat_off = mat_total;
    mat_total += static_cast<size_t>(el.nloc) * el.nloc;
  }
  sess.ndof = static_cast<int>(sess.dof_y.size());

  sess.is_bc.assign(sess.ndof, 0);
  for (const auto& kv : edges) {
    if (kv.second.count != 1) continue;
    sess.is_bc[kv.first.a] = 1;
    sess.is_bc[kv.first.b] = 1;
    const int n_edge = (kv.second.order == 2) ? 1 : 3;
    for (int k = 0; k < n_edge; ++k) sess.is_bc[kv.second.dof_base + k] = 1;
  }
  sess.bc_dofs.clear();
  for (int i = 0; i < sess.ndof; ++i) {
    if (sess.is_bc[i]) sess.bc_dofs.push_back(i);
  }

  sess.is_air_dof.assign(sess.ndof, 0);
  for (int e = 0; e < sess.nt; ++e) {
    if (sess.elems[e].attr < 0) {
      for (int k = 0; k < sess.elems[e].nloc; ++k) sess.is_air_dof[sess.elems[e].gdof[k]] = 1;
    }
  }
  return true;
}

void build_reference_basis_and_elem_matrices(SolverSession& sess, size_t mat_total) {
  const int nq = sess.nq;
  sess.p2_N.resize(nq * 6); sess.p2_Dxi.resize(nq * 6); sess.p2_Deta.resize(nq * 6);
  sess.p2_N_T.resize(6 * nq); sess.p2_Dxi_T.resize(6 * nq); sess.p2_Deta_T.resize(6 * nq);
  sess.p2_NN.resize(21 * nq); sess.p2_G00.resize(21 * nq); sess.p2_G01.resize(21 * nq); sess.p2_G11.resize(21 * nq);
  sess.p4_N.resize(nq * 15); sess.p4_Dxi.resize(nq * 15); sess.p4_Deta.resize(nq * 15);
  sess.p4_N_T.resize(15 * nq); sess.p4_Dxi_T.resize(15 * nq); sess.p4_Deta_T.resize(15 * nq);
  sess.p4_NN.resize(120 * nq); sess.p4_G00.resize(120 * nq); sess.p4_G01.resize(120 * nq); sess.p4_G11.resize(120 * nq);
  sess.ref_N4.resize(nq * 15); sess.ref_dN4.resize(nq * 45);

  for (int q = 0; q < nq; ++q) {
    double n2[6], d2[6][3], n4[15], d4[15][3];
    p2_shape(&sess.bary[3 * q], n2, d2);
    p4_shape(&sess.bary[3 * q], n4, d4);
    const double w = sess.qweight[q];
    for (int k = 0; k < 6; ++k) {
      const double nv2 = n2[k], xv2 = d2[k][0] - d2[k][2], ev2 = d2[k][1] - d2[k][2];
      sess.p2_N[q * 6 + k] = nv2; sess.p2_Dxi[q * 6 + k] = xv2; sess.p2_Deta[q * 6 + k] = ev2;
      sess.p2_N_T[k * nq + q] = nv2; sess.p2_Dxi_T[k * nq + q] = xv2; sess.p2_Deta_T[k * nq + q] = ev2;
    }
    int s = 0;
    for (int k = 0; k < 6; ++k) {
      const double nk = sess.p2_N[q * 6 + k], xk = sess.p2_Dxi[q * 6 + k], ek = sess.p2_Deta[q * 6 + k];
      for (int l = k; l < 6; ++l, ++s) {
        const double nl = sess.p2_N[q * 6 + l], xl = sess.p2_Dxi[q * 6 + l], el = sess.p2_Deta[q * 6 + l];
        sess.p2_NN[s * nq + q] = w * nk * nl;
        sess.p2_G00[s * nq + q] = w * xk * xl;
        sess.p2_G01[s * nq + q] = w * (xk * el + ek * xl);
        sess.p2_G11[s * nq + q] = w * ek * el;
      }
    }
    for (int k = 0; k < 15; ++k) {
      sess.ref_N4[q * 15 + k] = n4[k];
      for (int d = 0; d < 3; ++d) sess.ref_dN4[(q * 15 + k) * 3 + d] = d4[k][d];
      const double nv4 = n4[k], xv4 = d4[k][0] - d4[k][2], ev4 = d4[k][1] - d4[k][2];
      sess.p4_N[q * 15 + k] = nv4; sess.p4_Dxi[q * 15 + k] = xv4; sess.p4_Deta[q * 15 + k] = ev4;
      sess.p4_N_T[k * nq + q] = nv4; sess.p4_Dxi_T[k * nq + q] = xv4; sess.p4_Deta_T[k * nq + q] = ev4;
    }
    s = 0;
    for (int k = 0; k < 15; ++k) {
      const double nk = sess.p4_N[q * 15 + k], xk = sess.p4_Dxi[q * 15 + k], ek = sess.p4_Deta[q * 15 + k];
      for (int l = k; l < 15; ++l, ++s) {
        const double nl = sess.p4_N[q * 15 + l], xl = sess.p4_Dxi[q * 15 + l], el = sess.p4_Deta[q * 15 + l];
        sess.p4_NN[s * nq + q] = w * nk * nl;
        sess.p4_G00[s * nq + q] = w * xk * xl;
        sess.p4_G01[s * nq + q] = w * (xk * el + ek * xl);
        sess.p4_G11[s * nq + q] = w * ek * el;
      }
    }
  }

  sess.p2_G_stacked.resize(3 * 21 * nq);
  std::memcpy(sess.p2_G_stacked.data(), sess.p2_G00.data(), 21 * nq * sizeof(double));
  std::memcpy(sess.p2_G_stacked.data() + 21 * nq, sess.p2_G01.data(), 21 * nq * sizeof(double));
  std::memcpy(sess.p2_G_stacked.data() + 2 * 21 * nq, sess.p2_G11.data(), 21 * nq * sizeof(double));
  sess.p4_G_stacked.resize(3 * 120 * nq);
  std::memcpy(sess.p4_G_stacked.data(), sess.p4_G00.data(), 120 * nq * sizeof(double));
  std::memcpy(sess.p4_G_stacked.data() + 120 * nq, sess.p4_G01.data(), 120 * nq * sizeof(double));
  std::memcpy(sess.p4_G_stacked.data() + 2 * 120 * nq, sess.p4_G11.data(), 120 * nq * sizeof(double));

  // Geometry-only element stiffness S and mass M matrices (independent of conductivity).
  double ref_M2[21] = {}, ref_S00_2[21] = {}, ref_S01_2[21] = {}, ref_S11_2[21] = {};
  for (int s = 0; s < 21; ++s) {
    for (int q = 0; q < nq; ++q) {
      ref_M2[s] += sess.p2_NN[s * nq + q];
      ref_S00_2[s] += sess.p2_G00[s * nq + q];
      ref_S01_2[s] += sess.p2_G01[s * nq + q];
      ref_S11_2[s] += sess.p2_G11[s * nq + q];
    }
  }
  double ref_M4[120] = {}, ref_S00_4[120] = {}, ref_S01_4[120] = {}, ref_S11_4[120] = {};
  for (int s = 0; s < 120; ++s) {
    for (int q = 0; q < nq; ++q) {
      ref_M4[s] += sess.p4_NN[s * nq + q];
      ref_S00_4[s] += sess.p4_G00[s * nq + q];
      ref_S01_4[s] += sess.p4_G01[s * nq + q];
      ref_S11_4[s] += sess.p4_G11[s * nq + q];
    }
  }

  sess.elem_S.assign(mat_total, 0.0);
  sess.elem_M.assign(mat_total, 0.0);
  for (int e : sess.p2_elems) {
    const ElementData& el = sess.elems[e];
    double* S = &sess.elem_S[el.mat_off];
    double* M = &sess.elem_M[el.mat_off];
    int s = 0;
    for (int k = 0; k < 6; ++k) {
      for (int l = k; l < 6; ++l, ++s) {
        S[k * 6 + l] = S[l * 6 + k] =
            el.area * (el.g00 * ref_S00_2[s] + el.g01 * ref_S01_2[s] + el.g11 * ref_S11_2[s]);
        M[k * 6 + l] = M[l * 6 + k] = el.area * ref_M2[s];
      }
    }
  }
  for (int e : sess.p4u_elems) {
    const ElementData& el = sess.elems[e];
    double* S = &sess.elem_S[el.mat_off];
    double* M = &sess.elem_M[el.mat_off];
    int s = 0;
    for (int k = 0; k < 15; ++k) {
      for (int l = k; l < 15; ++l, ++s) {
        S[k * 15 + l] = S[l * 15 + k] =
            el.area * (el.g00 * ref_S00_4[s] + el.g01 * ref_S01_4[s] + el.g11 * ref_S11_4[s]);
        M[k * 15 + l] = M[l * 15 + k] = el.area * ref_M4[s];
      }
    }
  }
  for (int e : sess.p4c_elems) {
    const ElementData& el = sess.elems[e];
    const int n = el.nloc;
    double* S = &sess.elem_S[el.mat_off];
    double* M = &sess.elem_M[el.mat_off];
    for (int q = 0; q < nq; ++q) {
      double N[15] = {}, G[15][2] = {};
      sess.eval_p4c_basis(el, q, N, G);
      const double w = sess.qweight[q] * el.area;
      for (int k = 0; k < n; ++k) {
        for (int l = k; l < n; ++l) {
          S[k * n + l] += w * (G[k][0] * G[l][0] + G[k][1] * G[l][1]);
          M[k * n + l] += w * N[k] * N[l];
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      for (int l = 0; l < k; ++l) {
        S[k * n + l] = S[l * n + k];
        M[k * n + l] = M[l * n + k];
      }
    }
  }
}

void assemble_geometry_csr_arrays(SolverSession& sess) {
  sess.build_csr_and_scatter(sess.p_te, false, sess.elem_upper_scatter_te, sess.elem_bc_entries_te);
  sess.build_csr_and_scatter(sess.p_tm, true, sess.elem_upper_scatter_tm, sess.elem_bc_entries_tm);

  sess.csr_S_te.assign(static_cast<size_t>(sess.p_te.nnz_u), 0.0);
  sess.bc_elems_te.clear();
  for (int e = 0; e < sess.nt; ++e) {
    const double* S = &sess.elem_S[sess.elems[e].mat_off];
    for (const auto& sc : sess.elem_upper_scatter_te[e]) sess.csr_S_te[sc.csr_pos] += S[sc.loc_idx];
    if (!sess.elem_bc_entries_te[e].empty()) sess.bc_elems_te.push_back(e);
  }
  sess.csr_M_tm.assign(static_cast<size_t>(sess.p_tm.nnz_u), 0.0);
  sess.bc_elems_tm.clear();
  for (int e = 0; e < sess.nt; ++e) {
    if (sess.elems[e].attr < 0) continue;
    const double* M = &sess.elem_M[sess.elems[e].mat_off];
    for (const auto& sc : sess.elem_upper_scatter_tm[e]) sess.csr_M_tm[sc.csr_pos] += M[sc.loc_idx];
    if (!sess.elem_bc_entries_tm[e].empty()) sess.bc_elems_tm.push_back(e);
  }
}

bool build_interface_and_station_stencils(SolverSession& sess) {
  // Detect air-earth interface edges (shared by one air element attr<0 and one earth element attr>=0)
  // to determine (i) lateral surface elevations side_dL / side_dR when not overridden via env, and
  // (ii) downward-pointing unit surface normals n_s = (ny_s, nz_s) at each station vertex for
  // topographic tangential fields H_t = (i*omega*mu0)^-1 dE_x/dn and E_t = sigma^-1 dH_x/dn.
  std::map<EdgeKey, int> iface_flags;  // bit 0: earth, bit 1: air
  for (int e = 0; e < sess.nt; ++e) {
    const int bit = (sess.elems[e].attr < 0) ? 2 : 1;
    const int v[3] = {sess.elems[e].v[0], sess.elems[e].v[1], sess.elems[e].v[2]};
    for (int s = 0; s < 3; ++s) {
      iface_flags[make_edge(v[(s + 1) % 3], v[(s + 2) % 3])] |= bit;
    }
  }

  const int nstat = static_cast<int>(sess.stations.size());
  sess.station_dz.assign(nstat, {});
  std::vector<int> v_to_stat(sess.nv, -1);
  for (int s = 0; s < nstat; ++s) v_to_stat[sess.stations[s]] = s;

  std::vector<double> stat_ty(nstat, 0.0), stat_tz(nstat, 0.0);
  double min_iface_y = 1e300, max_iface_y = -1e300;
  double detected_dL = 0.0, detected_dR = 0.0;
  bool found_iface = false;
  for (const auto& kv : iface_flags) {
    if (kv.second != 3) continue;
    found_iface = true;
    int a = kv.first.a, b = kv.first.b;
    if (sess.vy[a] > sess.vy[b]) std::swap(a, b);
    if (sess.vy[a] < min_iface_y) { min_iface_y = sess.vy[a]; detected_dL = sess.vz[a]; }
    if (sess.vy[b] > max_iface_y) { max_iface_y = sess.vy[b]; detected_dR = sess.vz[b]; }
    const double dy = sess.vy[b] - sess.vy[a];
    const double dz = sess.vz[b] - sess.vz[a];
    const int sa = v_to_stat[a], sb = v_to_stat[b];
    if (sa >= 0) { stat_ty[sa] += dy; stat_tz[sa] += dz; }
    if (sb >= 0) { stat_ty[sb] += dy; stat_tz[sb] += dz; }
  }
  sess.has_auto_side_d = found_iface;
  if (found_iface) {
    sess.auto_dL = detected_dL;
    sess.auto_dR = detected_dR;
    if (!sess.has_explicit_side_dL) sess.side_dL = sess.auto_dL;
    if (!sess.has_explicit_side_dR) sess.side_dR = sess.auto_dR;
  }

  // Area-weighted downward-normal derivative stencils (d/dn = ny*d/dy + nz*d/dz)
  // on underground P4 station stars; reduces identically to d/dz on flat z=0 surfaces.
  std::vector<double> area_sum(nstat, 0.0);
  std::vector<std::vector<std::pair<int, int>>> touch(nstat);
  for (int e = 0; e < sess.nt; ++e) {
    if (sess.elems[e].attr < 0) continue;
    for (int j = 0; j < 3; ++j) {
      const int s = v_to_stat[sess.elems[e].v[j]];
      if (s >= 0) {
        if (sess.elems[e].order != 4) return false;
        touch[s].push_back({e, j});
        area_sum[s] += sess.elems[e].area;
      }
    }
  }
  for (int s = 0; s < nstat; ++s) {
    if (!(area_sum[s] > 0.0)) return false;
    double ny_s = 0.0, nz_s = 1.0;
    const double tnorm = std::hypot(stat_ty[s], stat_tz[s]);
    if (tnorm > 0.0) {
      ny_s = -stat_tz[s] / tnorm;
      nz_s = stat_ty[s] / tnorm;
      if (nz_s < 0.0) { ny_s = -ny_s; nz_s = -nz_s; }
    }
    for (const auto& ej : touch[s]) {
      const int e = ej.first, local_v = ej.second;
      const ElementData& el = sess.elems[e];
      const double w_tri = el.area / area_sum[s];
      double L[3] = {0.0, 0.0, 0.0};
      L[local_v] = 1.0;
      double n4[15], d4[15][3];
      p4_shape(L, n4, d4);
      double gn4[15];
      for (int k = 0; k < 15; ++k) {
        const double gy = d4[k][0] * el.gl[0][0] + d4[k][1] * el.gl[1][0] + d4[k][2] * el.gl[2][0];
        const double gz = d4[k][0] * el.gl[0][1] + d4[k][1] * el.gl[1][1] + d4[k][2] * el.gl[2][1];
        gn4[k] = ny_s * gy + nz_s * gz;
      }
      for (int j = 0; j < el.nloc; ++j) {
        double dn = 0.0;
        for (int k = 0; k < 15; ++k) {
          if (el.T[k][j] != 0.0) dn += el.T[k][j] * gn4[k];
        }
        if (dn != 0.0) sess.station_dz[s].push_back({e, el.gdof[j], w_tri * dn});
      }
    }
  }
  return true;
}

}  // namespace

bool SolverSession::build_geometry() {
  std::map<EdgeKey, EdgeInfo> edges;
  size_t mat_total = 0;
  if (!build_edge_dofs_and_elements(*this, edges, mat_total)) return false;
  build_reference_basis_and_elem_matrices(*this, mat_total);
  assemble_geometry_csr_arrays(*this);
  return build_interface_and_station_stencils(*this);
}

}  // namespace psmt2d
