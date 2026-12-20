// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

// Internal helpers for the FMG-Nested-MG/Opt 2D MT inversion driver.
//
// Separating earth-mesh extraction, Powell-Sabin inter-grid transfer operators,
// the matrix-free preconditioned Gauss-Newton-CG inner solver, and output
// serialization keeps nested_mgopt_invert.cpp focused on the three-phase
// multilevel optimization workflow.

#include "inv2d/forward.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/modem.hpp"
#include <cstddef>
#include <string>
#include <vector>

namespace inv2d {
namespace mgopt_detail {

using Vector = std::vector<double>;

// Earth-only submesh extracted from an air+earth ForwardMesh (attr >= 0).
// Model optimization operates strictly on earth vertices; air vertices remain
// fixed at their input resistivity.
struct EarthMeshData {
  Mesh earth;                 // Earth-only triangulation (0 .. ne-1).
  std::vector<int> full_idx;  // earth vertex index -> full-mesh vertex index.
  std::vector<int> remap;     // full-mesh vertex index -> earth index (-1 for air).
  Vector prior;               // Prior log10(rho) at earth vertices.
  double hmax = 0.0;          // Maximum diagonal entry of the smooth Hessian.
};

// One row of fine-grid outer-iteration telemetry written to iteration.txt.
struct MgoptLogRow {
  int iter = 0;
  double rms = 0.0;
  double lambda = 0.0;
  double phi_d = 0.0;
  double phi_m = 0.0;
  double dlog = 0.0;
};

// Summary counters and final metrics serialized to mgopt_state.json.
struct MgoptStateSummary {
  bool converged = false;
  double final_rms = 0.0;
  double final_phi_d = 0.0;
  double final_phi_m = 0.0;
  double lambda_final = 0.0;
  double transpose_rel = 0.0;
  size_t fine_fwd = 0;
  size_t fine_adj = 0;
  size_t fine_jvp = 0;
  size_t coarse_fwd = 0;
  size_t coarse_adj = 0;
  size_t coarse_jvp = 0;
  bool handed_off_to_fine = false;
  double wall_s = 0.0;
  // Optional AMR v4 diagnostics (omitted from JSON when < 0 to preserve v3.2 byte-exact output).
  double final_rms_l2 = -1.0;
  double huber_delta_final = 0.0;
  double kappa_final = -1.0;
  double kappa_local_final = -1.0;
};

// Euclidean inner product of two equal-length vectors.
double dot(const Vector& a, const Vector& b);

// Recursively creates a directory path if it does not already exist.
bool ensure_dir(const std::string& path);

// Sparse matrix-vector product y = H * x for the CSR model Hessian.
void hessian_times(const ModelHessian& H, const Vector& x, Vector& y);

// Quadratic model energy 0.5 * (m - prior)^T H (m - prior).
double quad_energy(const ModelHessian& H, const Vector& m, const Vector& prior);

// Maximum diagonal entry of a CSR model Hessian.
double diag_max_of(const ModelHessian& H);

// Extracts the earth-only submesh (attr >= 0) and index mappings from mesh.
EarthMeshData extract_earth(const ForwardMesh& mesh);

// Lifts an earth-only log10(rho) vector back into the full air+earth vertex ordering.
Vector build_full_log10(const ForwardMesh& mesh,
                        const std::vector<int>& earth_full_idx,
                        const Vector& m_earth);

// Assigns P4 only to earth triangles touching a coarse-grid station and P2 elsewhere.
std::vector<int> build_coarse_station_p4_orders(const ForwardMesh& coarse_mesh);

// Linear Powell-Sabin C1 prolongation P * u_coarse onto fine earth vertices.
Vector prolong_linear_ps(const Log10Pull& pull_c2f,
                         const std::vector<int>& fine_remap,
                         size_t ne_fine,
                         const Vector& u_coarse);

// Exact discrete adjoint restriction P^T * v_fine satisfying <P u, v> = <u, P^T v>.
Vector restrict_linear_ps_transpose(const Log10Pull& pull_c2f,
                                    const std::vector<int>& fine_full,
                                    size_t n_fine_total,
                                    const Vector& v_fine);

// Matrix-free preconditioned inexact Gauss-Newton-CG solver for the bound-constrained
// regularized subproblem:
//   (2 J^T W J + lambda H_m) p = -grad_m   on free variables,  ||p||_inf <= 2.
// Uses active-set projection for box bounds [log_min, log_max], optional Huber IRLS
// weights, optional frequency-importance JVP sampling, and Steihaug l_inf truncation.
Vector solve_gncg(const ModelHessian& H_m,
                  const FactoredModelPreconditioner& prec,
                  double lambda,
                  const Vector& m_earth,
                  const Vector& grad_m,
                  double log_min,
                  double log_max,
                  const Vector& full_model,
                  const std::vector<int>& full_idx,
                  const std::vector<size_t>& freq_index,
                  const std::vector<int>& freq_weights,
                  const Vector& irls_weights,
                  HP3DataSession& session,
                  int max_cg,
                  double cg_tol,
                  std::string& error);

// Extracts the scalar predicted quantity corresponding to Datum::q.
bool internal_value(const Prediction& p, Quantity q, double& v);

// Writes per-site, per-frequency, per-component, and per-datum RMS diagnostics.
bool write_rms_file(const std::string& path,
                    const std::vector<Datum>& data,
                    const Vector& pred,
                    std::string& error);

// Writes the fine-grid outer iteration history and stopping reason.
bool write_iteration_file(const std::string& path,
                          const std::vector<MgoptLogRow>& rows,
                          const std::string& stop,
                          std::string& error);

// Writes machine-readable run summary (mgopt_state.json).
bool write_state_json(const std::string& path, const MgoptStateSummary& summary);

}  // namespace mgopt_detail
}  // namespace inv2d
