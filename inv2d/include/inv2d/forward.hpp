// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

// Forward modeling, discrete adjoint, and retained-factor session interfaces
// bridging inv2d to the shared FEM solver library (libpsmt2d_fwd).

#include "inv2d/cutcell.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/hp3_certificate.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace inv2d {

struct RectCells;
struct RectQ1;
class PSControlBasis;
struct PSControlModel;

// Forward triangular mesh including air and earth domains.
// Resistivity rho is stored in linear Ohm*m; attr is -1 (air) or >= 0 (earth).
// station holds surface observation vertex indices.
struct ForwardMesh {
  std::vector<double> y, z, rho;
  std::vector<int> tri;
  std::vector<int> attr;
  std::vector<int> station;
};

// Predicted MT responses at one (station, frequency) pair.
struct Prediction {
  double y_m = 0.0, freq_hz = 0.0;
  double rho_te = 0.0, phase_te = 0.0, rho_tm = 0.0, phase_tm = 0.0;
  double tipper_re = 0.0, tipper_im = 0.0;
};

// Configuration for one forward/adjoint call or a retained HP3DataSession.
struct ForwardRequest {
  // "p2" uses uniform P2 with 25-point quadrature; "hp3" uses mixed P4/P2
  // (station star + 2 rings by default), 100-point composite quadrature, and
  // double-precision station conductivity.
  std::string forward_discretization = "p2";
  std::string lib_path;
  std::string work_dir;
  double side_sigma = 0.01;
  double side_depth_left = 0.0;
  double side_depth_right = 0.0;

  // When true, earth conductivity is defined by a background plus axis-aligned
  // blocks; triangles intersecting block edges are split for quadrature without
  // remeshing. Adjoint derivatives are returned per sample rather than per node.
  bool geometric_sigma = false;
  double background_rho = 100.0;
  const RectBlock* blocks = nullptr;
  int nblock = 0;

  // When true, blocks form a structured parameter lattice indexed as
  // iz * lattice_ny + iy over [lattice_y0, lattice_y1] x [lattice_z0, lattice_z1].
  bool lattice_grid = false;
  int lattice_ny = 0;
  int lattice_nz = 0;
  double lattice_y0 = 0.0, lattice_y1 = 0.0, lattice_z0 = 0.0, lattice_z1 = 0.0;

  // Optional piecewise-constant log10(rho) per triangle (air triangles ignored).
  // Mutually exclusive with level-set parameterization.
  const double* element_log10 = nullptr;
  int element_n = 0;

  // Optional discontinuous P1 log10(rho) (3 values per earth triangle, unshared
  // across edges) evaluated on the 25-point quadrature rule with continuous P2 fields.
  const double* dp1_log10 = nullptr;
  int dp1_n = 0;

  // Optional nodal level-set fields laid out as phi[level * nvert + node]
  // (nlevel = 1 or 2). Phase log10(rho) has length 2^nlevel indexed by sign bitmask.
  const double* level_phi = nullptr;
  int nlevel = 0;
  const double* phase_log10 = nullptr;
  int nphase = 0;

  // Optional interface-sampling buffers accumulated during adjoint passes.
  // Set level_npoint = 0 to disable; g_te and g_tm must be zeroed by the caller.
  const int* level_elem = nullptr;
  const double* level_l0 = nullptr;
  const double* level_l1 = nullptr;
  double* level_gte = nullptr;
  double* level_gtm = nullptr;
  int level_npoint = 0;

  // Optional independent piecewise-constant rectangular-cell material (hp3 only).
  const RectCells* cell_model = nullptr;

  // Optional continuous bilinear log10(rho) on an independent immutable grid (hp3 only).
  const RectQ1* q1_model = nullptr;

  // Optional full Powell-Sabin control-value parameterization (3 controls per earth node).
  const PSControlModel* ps_control_model = nullptr;

  // Optional interface-conforming SIGQ3 cut-cell quadrature for RectCells (hp3 only).
  bool cell_cut_quadrature = false;

  // Optional per-triangle polynomial order override (2 or 4 for every triangle).
  // Empty retains the default station-star + two-ring P4 policy. Exact station
  // extraction requires P4 on every earth triangle touching a station.
  std::vector<int> element_orders;
};

// Runs one forward solve (and optional adjoint / probe solves) via the shared library.
// Returns 0 on success.
int run_forward(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                std::vector<Prediction>& out, std::string& error, const double* draw = nullptr, int nstat = 0,
                std::vector<double>* dquad = nullptr, std::vector<double>* dvert = nullptr,
                int (*freq_draw)(int ifreq, int nstat, double* draw, void* user) = nullptr,
                void* freq_user = nullptr, int nprobe = 0,
                int (*freq_probe)(int ifreq, int iprobe, int nstat, double* draw, void* user) = nullptr,
                int (*probe_accum)(int ifreq, int iprobe, const double* dquad, int nquad, const double* dvert,
                                   int nvert, void* user) = nullptr,
                const int* mode_te = nullptr, const int* mode_tm = nullptr, bool keep_factors = false);

// Determines which polarizations (TE: rho_xy, phase_xy, tipper; TM: rho_yx, phase_yx)
// are needed at each frequency. If neither is present for a frequency, both are solved.
void active_modes(const std::vector<Datum>& data, const std::vector<double>& freqs, std::vector<int>& te,
                  std::vector<int>& tm);

// Extracts the sorted list of distinct observation frequencies.
std::vector<double> frequencies_of(const std::vector<Datum>& data);

// Finds the closest prediction within 1e-6 relative frequency tolerance and 1 m horizontal distance.
const Prediction* match_prediction(const std::vector<Prediction>& predicted, double x_m, double freq_hz);

// Evaluates data misfit phi and nodal gradient dphi/dy (air nodes set to 0).
// When nprobe > 0, runs randomized +/-1 data-space adjoint probes on the same factors
// to estimate the Gauss-Newton diagonal (node_diag) or return raw probe columns.
int data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                  const ForwardRequest& request, double rho_min, double rho_max, std::vector<double>& dphi_dy,
                  double& phi, std::string& error, std::vector<Prediction>* predictions = nullptr,
                  bool with_gradient = true, int nprobe = 0, std::vector<double>* node_diag = nullptr,
                  bool keep_factors = false, const std::vector<double>* y_mesh = nullptr,
                  std::vector<std::vector<double>>* node_probes = nullptr,
                  std::vector<double>* raw_log10_gradient = nullptr,
                  std::vector<std::vector<double>>* raw_node_probes = nullptr);

// Retained-factor HP3 session for a single model at a time.
// All model/gradient/direction vectors use full-mesh nodal indexing (air entries ignored).
// Residuals are (prediction - observation) / sigma with wrapped phases; jvp returns
// d(prediction) / sigma. An external run_forward call invalidates the retained factor bank.
class HP3DataSession {
 public:
  HP3DataSession(ForwardMesh geometry, std::vector<Datum> data, std::vector<double> freqs, ForwardRequest request);
  ~HP3DataSession();
  HP3DataSession(const HP3DataSession&) = delete;
  HP3DataSession& operator=(const HP3DataSession&) = delete;

  int evaluate(const std::vector<double>& full_log10rho, bool with_gradient, double& phi,
               std::vector<double>& raw_gradient, std::vector<double>& weighted_residuals,
               std::vector<Prediction>& predictions, std::string& error);

  // Interval-certified misfit and gradient enclosures on the retained session.
  int certify_misfit(const std::vector<double>& at_full_log10rho,
                     Hp3MisfitCertificate& certificate, std::string& error, bool refine = false);
  int certify_gradient(const std::vector<double>& at_full_log10rho, double rms_target,
                       Hp3MisfitCertificate&, Hp3GradientCertificate&, std::string& error,
                       const Hp3AdjointObserver& observer = {}, bool refine = false);

  // Tangent (Jacobian-vector product) across all frequencies or a selected subset.
  int jvp(const std::vector<double>& at_full_log10rho, const std::vector<double>& full_direction,
          std::vector<double>& weighted_jvp, std::string& error);
  bool supports_selected_jvp(std::string& error);
  int jvp_selected(const std::vector<double>& model, const std::vector<double>& direction,
                   const std::vector<int>& selected, std::vector<double>& out, std::string& error);

  // Adjoint (vector-Jacobian product) J_w^T applied to an arbitrary data covector.
  int vjp(const std::vector<double>& at_full_log10rho, const std::vector<double>& data_covector,
          std::vector<double>& raw_full_covector, std::string& error);

  // Frequency-banded VJP returning J_w^T z restricted to each contiguous band ID.
  int vjp_by_frequency_band(const std::vector<double>& model, const std::vector<double>& data_covector,
                            const std::vector<int>& bands, std::vector<std::vector<double>>& columns,
                            std::string& error);

  // Configures band retention for subsequent evaluate(..., with_gradient=true) calls.
  int set_gradient_frequency_bands(const std::vector<int>& bands, std::string& error);
  const std::vector<std::vector<double>>& gradient_frequency_bands() const;

  // Deterministic +/-1 Rademacher probe columns J_w^T z (unscaled).
  int probe_columns(const std::vector<double>& at_full_log10rho, int count,
                    std::vector<std::vector<double>>& raw_full_columns, std::string& error);

  // Operation counters excluding exact-model cache hits.
  std::size_t full_forward_calls() const;
  std::size_t adjoint_calls() const;
  std::size_t jvp_calls() const;

 private:
  int certify(const std::vector<double>&, Hp3MisfitCertificate&, double rms_target,
              Hp3GradientCertificate*, const Hp3AdjointObserver&, std::string&, bool refine);
  friend class HP3CellDataSession;
  friend class HP3Q1DataSession;
  friend class HP3PSControlDataSession;
  HP3DataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const RectCells&);
  HP3DataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const RectQ1&);
  HP3DataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const PSControlBasis&);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Retained HP3 session parameterized on an independent rectangular-cell grid.
class HP3CellDataSession {
 public:
  HP3CellDataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const RectCells&);
  ~HP3CellDataSession();
  HP3CellDataSession(const HP3CellDataSession&) = delete;
  HP3CellDataSession& operator=(const HP3CellDataSession&) = delete;
  int evaluate(const std::vector<double>& log10rho, bool with_gradient, double& phi,
               std::vector<double>& gradient, std::vector<double>& weighted_residuals,
               std::vector<Prediction>& predictions, std::string& error);
  int jvp(const std::vector<double>& at_log10rho, const std::vector<double>& direction,
          std::vector<double>& weighted_jvp, std::string& error);
  int vjp(const std::vector<double>& at_log10rho, const std::vector<double>& data_covector,
          std::vector<double>& cell_covector, std::string& error);
  int probe_columns(const std::vector<double>& at_log10rho, int count,
                    std::vector<std::vector<double>>& columns, std::string& error);
  std::size_t full_forward_calls() const;
  std::size_t adjoint_calls() const;
  std::size_t jvp_calls() const;

 private:
  std::unique_ptr<HP3DataSession> session_;
};

// Retained HP3 session parameterized on an independent bilinear Q1 grid.
class HP3Q1DataSession {
 public:
  HP3Q1DataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const RectQ1&);
  ~HP3Q1DataSession();
  HP3Q1DataSession(const HP3Q1DataSession&) = delete;
  HP3Q1DataSession& operator=(const HP3Q1DataSession&) = delete;
  int evaluate(const std::vector<double>& log10rho, bool with_gradient, double& phi,
               std::vector<double>& gradient, std::vector<double>& weighted_residuals,
               std::vector<Prediction>& predictions, std::string& error);
  int jvp(const std::vector<double>& at_log10rho, const std::vector<double>& direction,
          std::vector<double>& weighted_jvp, std::string& error);
  int vjp(const std::vector<double>& at_log10rho, const std::vector<double>& data_covector,
          std::vector<double>& q1_covector, std::string& error);
  int probe_columns(const std::vector<double>& at_log10rho, int count,
                    std::vector<std::vector<double>>& columns, std::string& error);
  std::size_t full_forward_calls() const;
  std::size_t adjoint_calls() const;
  std::size_t jvp_calls() const;

 private:
  std::unique_ptr<HP3DataSession> session_;
};

// Retained HP3 session parameterized on an immutable Powell-Sabin control basis (3 * ne controls).
class HP3PSControlDataSession {
 public:
  HP3PSControlDataSession(ForwardMesh, std::vector<Datum>, std::vector<double>, ForwardRequest, const PSControlBasis&);
  ~HP3PSControlDataSession();
  HP3PSControlDataSession(const HP3PSControlDataSession&) = delete;
  HP3PSControlDataSession& operator=(const HP3PSControlDataSession&) = delete;
  int evaluate(const std::vector<double>& log10rho, bool with_gradient, double& phi,
               std::vector<double>& gradient, std::vector<double>& weighted_residuals,
               std::vector<Prediction>& predictions, std::string& error);
  int jvp(const std::vector<double>& at_log10rho, const std::vector<double>& direction,
          std::vector<double>& weighted_jvp, std::string& error);
  int vjp(const std::vector<double>& at_log10rho, const std::vector<double>& data_covector,
          std::vector<double>& q1_covector, std::string& error);
  int probe_columns(const std::vector<double>& at_log10rho, int count,
                    std::vector<std::vector<double>>& columns, std::string& error);
  std::size_t full_forward_calls() const;
  std::size_t adjoint_calls() const;
  std::size_t jvp_calls() const;

 private:
  std::unique_ptr<HP3DataSession> session_;
};

// Data gradient with respect to axis-aligned block log10(rho) (geometric_sigma = true).
int block_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                        const ForwardRequest& request, std::vector<double>& dphi_dlog10, double& phi, std::string& error,
                        std::vector<Prediction>* predictions = nullptr, bool with_gradient = true);

// Data gradient for piecewise-constant element models or nodal level-set models.
int piecewise_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                            const ForwardRequest& request, std::vector<double>& dlog10, std::vector<double>* dphi_level,
                            double& phi, std::string& error, std::vector<Prediction>* predictions = nullptr,
                            bool with_gradient = true);

// Data gradient with respect to discontinuous P1 element log10(rho) (request.dp1_log10).
int dp1_data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                      const ForwardRequest& request, std::vector<double>& dphi_dm, double& phi, std::string& error,
                      std::vector<Prediction>* predictions = nullptr, bool with_gradient = true);

}  // namespace inv2d
