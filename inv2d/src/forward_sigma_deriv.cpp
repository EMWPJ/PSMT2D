// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/bounds.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/field.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/forward_internal.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/piecewise.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace inv2d {
namespace fwd_internal {

namespace {

class Inv2dThreadPool {
 public:
  Inv2dThreadPool() = default;
  ~Inv2dThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++gen_;
    }
    cv_work_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  void run(std::size_t count, int nthreads, void (*fn)(std::size_t, std::size_t, void*), void* ctx) {
    if (count == 0) return;
    const int nworkers = static_cast<int>(std::min<std::size_t>(count, static_cast<std::size_t>(std::max(1, nthreads))));
    if (nworkers <= 1) {
      fn(0, count, ctx);
      return;
    }
    std::lock_guard<std::mutex> call_lk(dispatch_mtx_);
    const int need_bg = nworkers - 1;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      while (static_cast<int>(workers_.size()) < need_bg) {
        const int wid = static_cast<int>(workers_.size());
        workers_.emplace_back(&Inv2dThreadPool::worker_loop, this, wid);
      }
      fn_ = fn;
      ctx_ = ctx;
      count_ = count;
      nworkers_ = nworkers;
      active_bg_ = need_bg;
      first_err_ = nullptr;
      remaining_bg_.store(need_bg, std::memory_order_relaxed);
      ++gen_;
    }
    cv_work_.notify_all();
    run_slice(0);
    if (remaining_bg_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_done_.wait(lk, [&]() { return remaining_bg_.load(std::memory_order_acquire) == 0; });
    }
    if (first_err_) {
      std::exception_ptr err = first_err_;
      first_err_ = nullptr;
      std::rethrow_exception(err);
    }
  }

 private:
  void run_slice(int slot) {
    const std::size_t beg = (count_ * static_cast<std::size_t>(slot)) / static_cast<std::size_t>(nworkers_);
    const std::size_t end = (count_ * static_cast<std::size_t>(slot + 1)) / static_cast<std::size_t>(nworkers_);
    if (beg >= end) return;
    try {
      fn_(beg, end, ctx_);
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mtx_);
      if (!first_err_) first_err_ = std::current_exception();
    }
  }

  void worker_loop(int wid) {
    std::size_t seen = 0;
    for (;;) {
      bool participate = false;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        participate = (wid < active_bg_);
      }
      if (participate) {
        run_slice(wid + 1);
        if (remaining_bg_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(mtx_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex dispatch_mtx_;
  std::mutex mtx_;
  std::mutex err_mtx_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  void (*fn_)(std::size_t, std::size_t, void*) = nullptr;
  void* ctx_ = nullptr;
  std::size_t count_ = 0;
  int nworkers_ = 1;
  int active_bg_ = 0;
  std::size_t gen_ = 0;
  bool stop_ = false;
  std::atomic<int> remaining_bg_{0};
  std::exception_ptr first_err_ = nullptr;
};

Inv2dThreadPool& inv2d_pool() {
  static Inv2dThreadPool pool;
  return pool;
}

}  // namespace

int inv2d_worker_threads() {
  if (const char* s = std::getenv("PSMT2D_FREQ_THREADS")) {
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
      const unsigned hc = std::thread::hardware_concurrency();
      return (hc > 0) ? static_cast<int>(hc) : 1;
    }
    const int v = std::atoi(s);
    return (v > 0) ? v : 1;
  }
  if (const char* inv_th = std::getenv("INV2D_THREADS")) {
    const int v = std::atoi(inv_th);
    return (v > 0) ? v : 1;
  }
  const unsigned hc = std::thread::hardware_concurrency();
  return (hc > 0) ? std::min(static_cast<int>(hc), 12) : 1;
}

void parallel_for_range_impl(std::size_t count, int nthreads,
                             void (*fn)(std::size_t, std::size_t, void*), void* ctx) {
  inv2d_pool().run(count, nthreads, fn, ctx);
}

int prepare_sigma_map(const ForwardMesh& mesh, SigmaMap& out, std::string& error, bool hp3) {
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  if (mesh.z.size() != mesh.y.size() || mesh.rho.size() != mesh.y.size() || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3) {
    error = "mesh size mismatch";
    return 1;
  }
  out.remap.assign(static_cast<size_t>(n), -1);
  std::vector<int> used(static_cast<size_t>(n), 0);
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int id = mesh.tri[static_cast<size_t>(3 * t + k)];
      if (id < 0 || id >= n) {
        error = "triangle node index out of bounds";
        return 1;
      }
      used[static_cast<size_t>(id)] = 1;
    }
  }
  int ne = 0;
  for (int i = 0; i < n; ++i)
    if (used[static_cast<size_t>(i)]) out.remap[static_cast<size_t>(i)] = ne++;
  out.earth = Mesh();
  out.earth.y.resize(static_cast<size_t>(ne));
  out.earth.z.resize(static_cast<size_t>(ne));
  out.m.resize(static_cast<size_t>(ne));
  for (int i = 0; i < n; ++i) {
    const int r = out.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    out.earth.y[static_cast<size_t>(r)] = std::strtod(sci(mesh.y[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    out.earth.z[static_cast<size_t>(r)] = std::strtod(sci(mesh.z[static_cast<size_t>(i)], hp3).c_str(), nullptr);
    out.m[static_cast<size_t>(r)] = std::log10(mesh.rho[static_cast<size_t>(i)]);
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k)
      out.earth.tri.push_back(out.remap[static_cast<size_t>(mesh.tri[static_cast<size_t>(3 * t + k)])]);
  }
  vertex_gradients(out.earth, out.m, out.gy, out.gz);
  out.field.reset(new Field(out.earth, out.m, out.gy, out.gz));
  gradient_jacobian(out.earth, out.jac);
  return 0;
}

int apply_sigma_deriv(const SigmaMap& map, const ForwardMesh& mesh, double rho_min, double rho_max,
                      const std::vector<double>& dquad, const std::vector<double>& dvert, std::vector<double>& dphi_dy,
                      std::string& error, const std::vector<double>* y_mesh, std::vector<double>* raw_log10_gradient, bool hp3, bool raw_only) {
  const int nq = hp3 ? 100 : 25;
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  const double ln10 = std::log(10.0);
  if (static_cast<int>(dquad.size()) != ntri * nq || static_cast<int>(dvert.size()) != n || map.field == nullptr) {
    error = "conductivity derivative size mismatch";
    return 1;
  }
  const int ne = static_cast<int>(map.m.size());
  std::vector<double> dphi_dm(static_cast<size_t>(ne), 0.0);
  const size_t n_earth_tri = map.earth.tri.size() / 3;
  const bool use_cached_ps = !map.ps_quad_w.empty() && map.ps_quad_hp3 == hp3 &&
                             !map.sigma_quad.empty() &&
                             map.ps_quad_w.size() == n_earth_tri * static_cast<size_t>(nq) * 9;
  if (use_cached_ps) {
    thread_local std::vector<double> dgy;
    thread_local std::vector<double> dgz;
    thread_local std::vector<double> tri_acc;
    thread_local std::vector<int> local_et_id;
    dgy.assign(static_cast<size_t>(ne), 0.0);
    dgz.assign(static_cast<size_t>(ne), 0.0);
    const std::vector<int>* et_id_ptr = &map.earth_tri_id;
    if (map.earth_tri_id.size() != n_earth_tri) {
      local_et_id.clear();
      local_et_id.reserve(n_earth_tri);
      for (int t = 0; t < ntri; ++t) {
        if (mesh.attr[static_cast<size_t>(t)] >= 0) local_et_id.push_back(t);
      }
      et_id_ptr = &local_et_id;
    }
    const int* et_to_t = et_id_ptr->data();
    const size_t need_acc = n_earth_tri * 9;
    if (tri_acc.size() < need_acc) tri_acc.resize(need_acc);

    const double* dq_p = dquad.data();
    const double* sq_p = map.sigma_quad.data();
    const double* pw_p = map.ps_quad_w.data();
    double* acc_p = tri_acc.data();
    const size_t stride_w = static_cast<size_t>(nq) * 9;
    const int nworkers = std::min(inv2d_worker_threads(), 8);

    parallel_for_range(n_earth_tri, nworkers, [&](size_t beg, size_t end) {
      for (size_t et = beg; et < end; ++et) {
        const size_t kbase = static_cast<size_t>(et_to_t[et]) * static_cast<size_t>(nq);
        const double* w = pw_p + et * stride_w;
        const double* dqk = dq_p + kbase;
        const double* sqk = sq_p + kbase;
        double dm0 = 0.0, dm1 = 0.0, dm2 = 0.0;
        double gy0 = 0.0, gz0 = 0.0, gy1 = 0.0, gz1 = 0.0, gy2 = 0.0, gz2 = 0.0;
        for (int q = 0; q < nq; ++q, w += 9) {
          const double s = dqk[q] * (-ln10 * sqk[q]);
          dm0 += s * w[0]; dm1 += s * w[1]; dm2 += s * w[2];
          gy0 += s * w[3]; gz0 += s * w[4];
          gy1 += s * w[5]; gz1 += s * w[6];
          gy2 += s * w[7]; gz2 += s * w[8];
        }
        double* dst = acc_p + et * 9;
        dst[0] = dm0; dst[1] = dm1; dst[2] = dm2;
        dst[3] = gy0; dst[4] = gz0;
        dst[5] = gy1; dst[6] = gz1;
        dst[7] = gy2; dst[8] = gz2;
      }
    });

    // Deterministic serial scatter in exact triangle order preserves bit-for-bit parity.
    for (size_t et = 0; et < n_earth_tri; ++et) {
      const int v0 = map.earth.tri[3 * et];
      const int v1 = map.earth.tri[3 * et + 1];
      const int v2 = map.earth.tri[3 * et + 2];
      const double* a = acc_p + et * 9;
      dphi_dm[static_cast<size_t>(v0)] += a[0];
      dphi_dm[static_cast<size_t>(v1)] += a[1];
      dphi_dm[static_cast<size_t>(v2)] += a[2];
      dgy[static_cast<size_t>(v0)] += a[3]; dgz[static_cast<size_t>(v0)] += a[4];
      dgy[static_cast<size_t>(v1)] += a[5]; dgz[static_cast<size_t>(v1)] += a[6];
      dgy[static_cast<size_t>(v2)] += a[7]; dgz[static_cast<size_t>(v2)] += a[8];
    }
    for (int node = 0; node < ne; ++node) {
      const double gy_w = dgy[static_cast<size_t>(node)];
      const double gz_w = dgz[static_cast<size_t>(node)];
      if (gy_w == 0.0 && gz_w == 0.0) continue;
      const std::vector<GradientColumn>& cols = map.jac[static_cast<size_t>(node)];
      for (size_t c = 0; c < cols.size(); ++c) {
        dphi_dm[static_cast<size_t>(cols[c].index)] += gy_w * cols[c].dgy + gz_w * cols[c].dgz;
      }
    }
  } else {
    std::vector<double> dgy(static_cast<size_t>(ne), 0.0);
    std::vector<double> dgz(static_cast<size_t>(ne), 0.0);
    int earth_tri = 0;
    for (int t = 0; t < ntri; ++t) {
      if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
      const int v0 = map.earth.tri[static_cast<size_t>(3 * earth_tri)];
      const int v1 = map.earth.tri[static_cast<size_t>(3 * earth_tri + 1)];
      const int v2 = map.earth.tri[static_cast<size_t>(3 * earth_tri + 2)];
      const double y0 = map.earth.y[static_cast<size_t>(v0)], z0 = map.earth.z[static_cast<size_t>(v0)];
      const double y1 = map.earth.y[static_cast<size_t>(v1)], z1 = map.earth.z[static_cast<size_t>(v1)];
      const double y2 = map.earth.y[static_cast<size_t>(v2)], z2 = map.earth.z[static_cast<size_t>(v2)];
      double dm0 = 0.0, dm1 = 0.0, dm2 = 0.0;
      double gy0 = 0.0, gz0 = 0.0, gy1 = 0.0, gz1 = 0.0, gy2 = 0.0, gz2 = 0.0;
      for (int q = 0; q < nq; ++q) {
        double y, z;
        material_point(y0, z0, y1, z1, y2, z2, q, hp3, y, z);
        const size_t k = static_cast<size_t>(t) * nq + static_cast<size_t>(q);
        double sig;
        if (!map.sigma_quad.empty()) {
          sig = map.sigma_quad[k];
        } else {
          double mv;
          if (!map.field->value_in_triangle(earth_tri, y, z, mv)) {
            error = "quadrature point outside interpolation triangle";
            return 1;
          }
          sig = std::pow(10.0, -mv);
        }
        double dv[9];
        if (!map.field->eval_partials_in_triangle(earth_tri, y, z, dv)) {
          error = "quadrature-point derivative failed";
          return 1;
        }
        const double s = dquad[k] * (-ln10 * sig);
        dm0 += s * dv[0]; dm1 += s * dv[1]; dm2 += s * dv[2];
        gy0 += s * dv[3]; gz0 += s * dv[4];
        gy1 += s * dv[5]; gz1 += s * dv[6];
        gy2 += s * dv[7]; gz2 += s * dv[8];
      }
      dphi_dm[static_cast<size_t>(v0)] += dm0;
      dphi_dm[static_cast<size_t>(v1)] += dm1;
      dphi_dm[static_cast<size_t>(v2)] += dm2;
      dgy[static_cast<size_t>(v0)] += gy0; dgz[static_cast<size_t>(v0)] += gz0;
      dgy[static_cast<size_t>(v1)] += gy1; dgz[static_cast<size_t>(v1)] += gz1;
      dgy[static_cast<size_t>(v2)] += gy2; dgz[static_cast<size_t>(v2)] += gz2;
      ++earth_tri;
    }
    for (int node = 0; node < ne; ++node) {
      const double gy_w = dgy[static_cast<size_t>(node)];
      const double gz_w = dgz[static_cast<size_t>(node)];
      if (gy_w == 0.0 && gz_w == 0.0) continue;
      const std::vector<GradientColumn>& cols = map.jac[static_cast<size_t>(node)];
      for (size_t c = 0; c < cols.size(); ++c) {
        dphi_dm[static_cast<size_t>(cols[c].index)] += gy_w * cols[c].dgy + gz_w * cols[c].dgz;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    const int r = map.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    const double sigv = 1.0 / mesh.rho[static_cast<size_t>(i)];
    dphi_dm[static_cast<size_t>(r)] += dvert[static_cast<size_t>(i)] * (-ln10 * sigv);
  }
  dphi_dy.assign(static_cast<size_t>(n), 0.0);
  if(raw_log10_gradient)raw_log10_gradient->assign(static_cast<size_t>(n),0.0);
  for (int i = 0; i < n; ++i) {
    const int r = map.remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    if(raw_log10_gradient)(*raw_log10_gradient)[static_cast<size_t>(i)]=dphi_dm[static_cast<size_t>(r)];
    if(raw_only)continue; // Native session callers request no bounded-coordinate derivative.
    const double rho = mesh.rho[static_cast<size_t>(i)];
    double chain = 0;
    if (y_mesh != nullptr && static_cast<int>(y_mesh->size()) == n) {
      chain = dm_dy((*y_mesh)[static_cast<size_t>(i)], rho, rho_min, rho_max);
    } else {
      const double yb = y_from_rho(rho, rho_min, rho_max);
      const double e = std::exp(yb);
      const double drho = e * (rho_max - rho_min) / ((1.0 + e) * (1.0 + e));
      chain = drho / (rho * ln10);
    }
    dphi_dy[static_cast<size_t>(i)] = dphi_dm[static_cast<size_t>(r)] * chain;
  }
  return 0;
}

extern "C" int inv2d_on_freq(int ifreq, int nstat, double* draw, void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->data == nullptr || ctx->freqs == nullptr || ctx->error == nullptr || draw == nullptr) return 1;
  if (ifreq < 0 || ifreq >= static_cast<int>(ctx->freqs->size())) {
    *ctx->error = "Frequency index out of range";
    return 1;
  }
  const char* dir = std::getenv("MT2D_OUT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    *ctx->error = "Missing MT2D_OUT_DIR";
    return 1;
  }
  std::vector<Prediction> rows;
  if (load_station_file(dir, (*ctx->freqs)[static_cast<size_t>(ifreq)], rows, *ctx->error, std::getenv("MT2D_HP24_ORDERS") && std::getenv("MT2D_HP24_ORDERS")[0]) != 0) return 1;
  if (static_cast<int>(rows.size()) != nstat) {
    *ctx->error = "Station count mismatch";
    return 1;
  }
  double phi = 0;
  return contribute_phi_draw(rows, nstat, *ctx->freqs, *ctx->data, draw, ifreq, phi, *ctx->error);
}

extern "C" int inv2d_on_probe(int ifreq, int iprobe, int nstat, double* draw, void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->data == nullptr || ctx->freqs == nullptr || ctx->error == nullptr || draw == nullptr) return 1;
  if (ifreq < 0 || ifreq >= static_cast<int>(ctx->freqs->size()) || iprobe < 0) {
    *ctx->error = "Frequency or probe index out of range";
    return 1;
  }
  const char* dir = std::getenv("MT2D_OUT_DIR");
  if (dir == nullptr || dir[0] == '\0') {
    *ctx->error = "Missing MT2D_OUT_DIR";
    return 1;
  }
  std::vector<Prediction> rows;
  if (load_station_file(dir, (*ctx->freqs)[static_cast<size_t>(ifreq)], rows, *ctx->error, std::getenv("MT2D_HP24_ORDERS") && std::getenv("MT2D_HP24_ORDERS")[0]) != 0) return 1;
  if (static_cast<int>(rows.size()) != nstat) {
    *ctx->error = "Station count mismatch";
    return 1;
  }
  double phi = 0;
  return contribute_phi_draw(rows, nstat, *ctx->freqs, *ctx->data, draw, ifreq, phi, *ctx->error, iprobe);
}

extern "C" int inv2d_on_probe_accum(int, int iprobe, const double* dquad, int nquad, const double* dvert, int nvert,
                                   void* user) {
  FreqHookCtx* ctx = static_cast<FreqHookCtx*>(user);
  if (ctx == nullptr || ctx->probe_q == nullptr || ctx->probe_v == nullptr || ctx->error == nullptr || dquad == nullptr ||
      dvert == nullptr || nquad < 1 || nvert < 1 || iprobe < 0 ||
      iprobe >= static_cast<int>(ctx->probe_q->size())) {
    if (ctx != nullptr && ctx->error != nullptr) *ctx->error = "Curvature probe returned no derivatives";
    return 1;
  }
  std::vector<double>& q = (*ctx->probe_q)[static_cast<size_t>(iprobe)];
  std::vector<double>& v = (*ctx->probe_v)[static_cast<size_t>(iprobe)];
  if (q.empty()) {
    q.assign(dquad, dquad + nquad);
    v.assign(dvert, dvert + nvert);
    return 0;
  }
  if (static_cast<int>(q.size()) != nquad || static_cast<int>(v.size()) != nvert) {
    *ctx->error = "Curvature probe derivative size mismatch";
    return 1;
  }
  for (int i = 0; i < nquad; ++i) q[static_cast<size_t>(i)] += dquad[i];
  for (int i = 0; i < nvert; ++i) v[static_cast<size_t>(i)] += dvert[i];
  return 0;
}

int collect_geometric(const ForwardMesh& mesh, const ForwardRequest& request, std::vector<GeoHit>& hits,
                      std::vector<std::uint32_t>& counts, std::vector<float>& sig_e, std::string& error) {
  hits.clear();
  const int ntri = static_cast<int>(mesh.attr.size());
  counts.assign(static_cast<size_t>(ntri), 0);
  sig_e.assign(static_cast<size_t>(ntri), 0.f);
  const bool per_element = request.element_log10 != nullptr;
  const bool per_level = request.nlevel > 0;
  if (per_element && per_level) {
    error = "element-constant and level-set modes cannot be combined";
    return 1;
  }
  if (per_element && request.element_n != ntri) {
    error = "triangle resistivity count mismatch";
    return 1;
  }
  if (per_level && (request.level_phi == nullptr || request.phase_log10 == nullptr ||
                    (request.nlevel != 1 && request.nlevel != 2) || request.nphase != (1 << request.nlevel))) {
    error = "phase resistivity count mismatch";
    return 1;
  }
  if (!per_element && !per_level && !(request.background_rho > 0.0)) {
    error = "background resistivity must be positive";
    return 1;
  }
  if (!per_element && !per_level && (request.nblock < 0 || (request.nblock > 0 && request.blocks == nullptr))) {
    error = "no blocks provided";
    return 1;
  }
  if (mesh.y.size() != mesh.z.size()) {
    error = "mesh size mismatch";
    return 1;
  }
  std::vector<double> yr(mesh.y.size()), zr(mesh.z.size());
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    yr[i] = std::strtod(sci(mesh.y[i]).c_str(), nullptr);
    zr[i] = std::strtod(sci(mesh.z[i]).c_str(), nullptr);
  }
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    if (id[0] < 0 || id[1] < 0 || id[2] < 0 || id[0] >= static_cast<int>(yr.size()) ||
        id[1] >= static_cast<int>(yr.size()) || id[2] >= static_cast<int>(yr.size())) {
      error = "triangle node index out of bounds";
      return 1;
    }
    const bool air = mesh.attr[static_cast<size_t>(t)] < 0;
    std::vector<CutSample> one;
    Lattice grid;
    const bool on_grid = request.lattice_grid && !air;
    if (on_grid) {
      if (request.nblock != request.lattice_ny * request.lattice_nz) {
        error = "lattice and block specification mismatch";
        return 1;
      }
      grid.y0 = request.lattice_y0;
      grid.y1 = request.lattice_y1;
      grid.z0 = request.lattice_z0;
      grid.z1 = request.lattice_z1;
      grid.ny = request.lattice_ny;
      grid.nz = request.lattice_nz;
      grid.background_rho = request.background_rho;
    }
    if (air) {
      if (!gauss_on_triangle(yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                             yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                             yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], kAir, one, error))
        return 1;
    } else if (per_element || per_level) {
      if (!earth_piece_samples(mesh, request, t, one, error)) return 1;
    } else if (on_grid) {
      if (!cut_lattice_triangle(grid, request.blocks, yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                                yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                                yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], one, error))
        return 1;
    } else if (!cut_triangle(yr[static_cast<size_t>(id[0])], zr[static_cast<size_t>(id[0])],
                             yr[static_cast<size_t>(id[1])], zr[static_cast<size_t>(id[1])],
                             yr[static_cast<size_t>(id[2])], zr[static_cast<size_t>(id[2])], request.blocks,
                             request.nblock, request.background_rho, one, error)) {
      return 1;
    }
    counts[static_cast<size_t>(t)] = static_cast<std::uint32_t>(one.size());
    double wsum = 0, acc = 0;
    for (size_t s = 0; s < one.size(); ++s) {
      GeoHit hit;
      hit.y = one[s].y;
      hit.z = one[s].z;
      hit.weight = one[s].weight;
      hit.sigma = one[s].sigma;
      int block = -1;
      if (!air && (per_element || per_level)) block = one[s].phase;
      else if (!air) {
        block = on_grid ? lattice_cell(grid, one[s].y, one[s].z)
                        : owning_block(one[s].y, one[s].z, request.blocks, request.nblock);
      }
      hit.block = block;
      hits.push_back(hit);
      wsum += one[s].weight;
      acc += one[s].weight * one[s].sigma;
    }
    sig_e[static_cast<size_t>(t)] =
        static_cast<float>(wsum > 0.0 ? acc / wsum : (air ? kAir : 1.0 / request.background_rho));
  }
  return 0;
}

}  // namespace fwd_internal
}  // namespace inv2d
