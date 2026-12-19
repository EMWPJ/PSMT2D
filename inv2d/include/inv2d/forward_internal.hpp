// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

// Internal declarations shared among forward.cpp, forward_session.cpp, and
// forward_gradients.cpp. Not part of the public inv2d API.

#include "inv2d/field.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/ps_control.hpp"
#include "inv2d/rect_cell_quadrature.hpp"
#include "inv2d/rect_cells.hpp"
#include "inv2d/rect_q1.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace inv2d {
namespace fwd_internal {

constexpr double kAir = 1e-10;

// Global epoch incremented whenever an external forward call mutates or invalidates
// the retained factor bank in the shared library.
extern std::size_t mt2d_wrapper_epoch;

// RAII guard for temporary working directory and environment variable overrides.
struct EnvGuard {
  std::vector<std::pair<std::string, std::string>> saved;
  std::vector<std::string> fresh;
  char cwd[4096];
  bool have_cwd = false;

  explicit EnvGuard(const std::string& dir) : have_cwd(getcwd(cwd, sizeof(cwd)) != nullptr) {
    if (chdir(dir.c_str()) != 0) throw std::runtime_error("workdir");
  }
  void set(const char* key, const std::string& value) {
    const char* old = std::getenv(key);
    if (old) saved.push_back(std::make_pair(std::string(key), std::string(old)));
    else fresh.push_back(key);
    setenv(key, value.c_str(), 1);
  }
  ~EnvGuard() {
    for (size_t i = 0; i < saved.size(); ++i) setenv(saved[i].first.c_str(), saved[i].second.c_str(), 1);
    for (size_t i = 0; i < fresh.size(); ++i) unsetenv(fresh[i].c_str());
    if (have_cwd) chdir(cwd);
  }
};

// Bilinear Q1 interpolation stencil (4 corner indices + weights).
struct Q1Stencil {
  std::array<int, 4> ids{{-1, -1, -1, -1}};
  std::array<double, 4> weights{{0.0, 0.0, 0.0, 0.0}};
};

// Precomputed Powell-Sabin control-basis weights for quadrature points and vertices.
struct PSControlCache {
  std::vector<int> qbase, qparent, vparent, eparent;
  std::vector<double> qw, vw, ew;
};

// Cached Powell-Sabin nodal-to-quadrature conductivity map and its Jacobian.
struct SigmaMap {
  Mesh earth;
  std::vector<int> remap;
  std::vector<double> m, sigma_quad;
  std::vector<double> gy, gz;
  std::vector<std::vector<GradientColumn>> jac;
  std::unique_ptr<Field> field;
  bool ps_quad_hp3 = false;
  std::vector<int> earth_tri_id;  // Maps earth triangle index et -> full mesh triangle index t.
  std::vector<double> ps_quad_w;  // Geometry-only PS basis weights: n_earth_tri * nq * 9.
};

// Worker count for inv2d-side quadrature/material kernels (mirrors PSMT2D_FREQ_THREADS).
int inv2d_worker_threads();
void parallel_for_range_impl(std::size_t count, int nthreads,
                             void (*fn)(std::size_t, std::size_t, void*), void* ctx);
template <typename Func>
inline void parallel_for_range(std::size_t count, int nthreads, Func&& fn) {
  if (count == 0) return;
  if (nthreads <= 1 || count < 256) {
    fn(0, count);
    return;
  }
  auto* fn_ptr = &fn;
  parallel_for_range_impl(
      count, nthreads,
      [](std::size_t beg, std::size_t end, void* ctx) {
        (*static_cast<decltype(fn_ptr)>(ctx))(beg, end);
      },
      static_cast<void*>(fn_ptr));
}

// Callback context for per-frequency adjoint and randomized probe evaluation.
struct FreqHookCtx {
  const std::vector<Datum>* data = nullptr;
  const std::vector<double>* freqs = nullptr;
  std::string* error = nullptr;
  std::vector<std::vector<double>>* probe_q = nullptr;
  std::vector<std::vector<double>>* probe_v = nullptr;
};

// Cut-cell quadrature hit for geometric-block conductivity models.
struct GeoHit {
  double y = 0.0, z = 0.0, weight = 0.0, sigma = 0.0;
  int block = -1;
};

// Path, formatting, and validation helpers.
void write_u32(std::ostream& out, std::uint32_t v);
std::string absolute_path(const std::string& path);
std::string sci(double v, bool precise = false);
bool cell_material_representable(double log10rho);
bool valid_element_orders(const ForwardMesh& mesh, const ForwardRequest& request, std::string& error);
std::vector<int> fixed_hp3_cut_orders(const ForwardMesh& mesh);
std::string order_hash(const std::vector<int>& orders);
std::string cut_mesh_hash(const ForwardMesh& mesh);
std::string cut_model_hash(const RectCells& cells);
bool execution_number(const std::string& json, const std::string& key, double& value);
int load_station_file(const std::string& dir, double freq, std::vector<Prediction>& rows,
                      std::string& error, bool hp3);
double frequency_distance(double a, double b);

// Quadrature and material-mapping helpers.
void hp3_rule(int q, double& a, double& b, double& c, double* weight = nullptr);
void material_point(double y0, double z0, double y1, double z1, double y2, double z2,
                    int q, bool hp3, double& y, double& z);
Q1Stencil q1_stencil(const RectQ1& grid, double y, double z);
double q1_stencil_value(const Q1Stencil& s, const std::vector<double>& m, double background);
bool q1_preflight(const ForwardMesh& mesh, const std::vector<double>& freqs,
                  const ForwardRequest& r, std::string& error);
double ps_row_value(const PSControlBasis& basis, int parent, const double* w, const std::vector<double>& c);
bool ps_control_preflight(const ForwardMesh& mesh, const std::vector<double>& freqs,
                          const ForwardRequest& r, std::string& error);
bool prepare_ps_cache(const ForwardMesh& mesh, const PSControlModel& model,
                      PSControlCache& out, std::string& error);
bool valid_ps_samples(const PSControlModel& model, const PSControlCache& c, std::string& error);
void ps_row_scatter(const PSControlBasis& basis, int parent, const double* w,
                    double scale, std::vector<double>& out);

// Frequency matching, misfit/adjoint seeding, and sigma-derivative chain rule.
int nearest_frequency(const std::vector<double>& frequencies, double value);
int contribute_phi_draw(const std::vector<Prediction>& pred, int nstat, const std::vector<double>& freqs,
                        const std::vector<Datum>& data, double* draw, int only_freq, double& phi,
                        std::string& error, int probe = -1);
int prepare_sigma_map(const ForwardMesh& mesh, SigmaMap& out, std::string& error, bool hp3 = false);
int apply_sigma_deriv(const SigmaMap& map, const ForwardMesh& mesh, double rho_min, double rho_max,
                      const std::vector<double>& dquad, const std::vector<double>& dvert,
                      std::vector<double>& dphi_dy, std::string& error, const std::vector<double>* y_mesh,
                      std::vector<double>* raw_log10_gradient = nullptr, bool hp3 = false, bool raw_only = false);

// Dynamic loader for libpsmt2d_fwd.
void* open_mt2d(const std::string& path, std::string& error);

// Geometric-block quadrature collection.
int collect_geometric(const ForwardMesh& mesh, const ForwardRequest& request, std::vector<GeoHit>& hits,
                      std::vector<std::uint32_t>& counts, std::vector<float>& sig_e, std::string& error);

// Prepared disk/in-memory packet metadata passed from prepare_forward_packet to run_forward_impl.
struct ForwardPacketInfo {
  std::string work;
  std::string base;
  std::string model_hash;
  std::string mesh_hash;
  bool hp3 = false;
  bool cut = false;
  int n = 0;
  int ntri = 0;
  int cached_n2 = 0;
  int cached_n4 = 0;
  std::size_t nquad_written = 0;
  bool mem_material_ready = false;
  std::array<double, 300> mem_bary{};
  std::array<double, 100> mem_qweight{};
  const double* mem_qsigma_ptr = nullptr;
  std::vector<double> mem_qsigma_owned;
  std::vector<double> mem_station_sigma;
};

int prepare_forward_packet(const ForwardMesh& mesh, const std::vector<double>& freqs,
                           const ForwardRequest& request, const std::vector<int>* cell_quad,
                           const std::vector<int>* cell_vertex,
                           const RectCellQuadrature* cached_cut,
                           const std::vector<int>* cached_orders,
                           const std::vector<Q1Stencil>* q1_quad,
                           const std::vector<Q1Stencil>* q1_vertex,
                           const PSControlCache* ps_cache, SigmaMap* retained_material,
                           ForwardPacketInfo& pkt, std::string& error,
                           bool skip_material_disk_io = false);

// Core forward/adjoint execution engine shared by run_forward and HP3DataSession.
int run_forward_impl(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                     std::vector<Prediction>& out, std::string& error, const double* draw, int nstat,
                     std::vector<double>* dquad, std::vector<double>* dvert,
                     int (*freq_draw)(int ifreq, int nstat, double* draw, void* user), void* freq_user, int nprobe,
                     int (*freq_probe)(int ifreq, int iprobe, int nstat, double* draw, void* user),
                     int (*probe_accum)(int ifreq, int iprobe, const double* dquad, int nquad, const double* dvert,
                                        int nvert, void* user),
                     const int* mode_te, const int* mode_tm, bool keep_factors,
                     const std::vector<int>* cell_quad, const std::vector<int>* cell_vertex,
                     const RectCellQuadrature* cached_cut = nullptr, const std::vector<int>* cached_orders = nullptr,
                     const std::vector<Q1Stencil>* q1_quad = nullptr, const std::vector<Q1Stencil>* q1_vertex = nullptr,
                     const PSControlCache* ps_cache = nullptr, SigmaMap* retained_material = nullptr);

// C callbacks passed to the shared library for per-frequency adjoint & probe accumulation.
extern "C" int inv2d_on_freq(int ifreq, int nstat, double* draw, void* user);
extern "C" int inv2d_on_probe(int ifreq, int iprobe, int nstat, double* draw, void* user);
extern "C" int inv2d_on_probe_accum(int ifreq, int iprobe, const double* dquad, int nquad,
                                    const double* dvert, int nvert, void* user);

}  // namespace fwd_internal
}  // namespace inv2d
