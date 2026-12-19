// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/hp3_interval.h"
#include "inv2d/probe_random.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/field.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/forward_internal.hpp"
#include "inv2d/rect_cells.hpp"
#include "inv2d/rect_q1.hpp"
#include "inv2d/ps_control.hpp"
#include "inv2d/rect_cell_quadrature.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/piecewise.hpp"
#include <algorithm>
#include <array>
#include <regex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <cerrno>
#include <fstream>
#include <map>
#include <memory>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <stdexcept>
#include <unistd.h>
#include <utility>
#include <vector>
namespace inv2d {
using namespace fwd_internal;
void active_modes(const std::vector<Datum>& data, const std::vector<double>& freqs, std::vector<int>& te,
                  std::vector<int>& tm) {
  te.assign(freqs.size(), 0);
  tm.assign(freqs.size(), 0);
  for (size_t d = 0; d < data.size(); ++d) {
    const Datum& one = data[d];
    const int f = nearest_frequency(freqs,one.freq_hz);
    if (f < 0) continue;
    if (one.q == Quantity::Log10RhoTe || one.q == Quantity::PhaseTe || one.q == Quantity::TipperRe ||
        one.q == Quantity::TipperIm) {
      te[static_cast<size_t>(f)] = 1;
    } else if (one.q == Quantity::Log10RhoTm || one.q == Quantity::PhaseTm) {
      tm[static_cast<size_t>(f)] = 1;
    }
  }
}
namespace fwd_internal {
std::size_t mt2d_wrapper_epoch=0;
struct Mt2dModule {
  void* handle = nullptr;
  std::string path;
};
Mt2dModule& mt2d_module() {
  static Mt2dModule module;
  return module;
}
bool execution_true(const std::string& json, const std::string& key) {
  const std::string needle = std::string("\"") + key + "\"";
  std::size_t pos = json.find(needle);
  while (pos != std::string::npos) {
    std::size_t p = pos + needle.size();
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    if (p < json.size() && json[p] == ':') {
      ++p;
      while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
      return json.compare(p, 4, "true") == 0;
    }
    pos = json.find(needle, pos + 1);
  }
  return false;
}
void* open_mt2d(const std::string& path, std::string& error) {
  Mt2dModule& module = mt2d_module();
  if (module.handle != nullptr && module.path == path) return module.handle;
  if (module.handle != nullptr) {
    typedef void (*CloseFn)();
    CloseFn close = reinterpret_cast<CloseFn>(dlsym(module.handle, "mt2d_session_close"));
    if (close != nullptr) close();
    dlclose(module.handle);
    module.handle = nullptr;
    module.path.clear();
  }
  module.handle = dlopen(path.c_str(), RTLD_NOW);
  if (module.handle == nullptr) {
    error = dlerror() ? dlerror() : "failed to open forward shared library";
    return nullptr;
  }
  module.path = path;
  return module.handle;
}
int run_forward_impl(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                std::vector<Prediction>& out, std::string& error, const double* draw, int nstat,
                std::vector<double>* dquad, std::vector<double>* dvert,
                int (*freq_draw)(int ifreq, int nstat, double* draw, void* user), void* freq_user, int nprobe,
                int (*freq_probe)(int ifreq, int iprobe, int nstat, double* draw, void* user),
                int (*probe_accum)(int ifreq, int iprobe, const double* dquad, int nquad, const double* dvert,
                                   int nvert, void* user),
                const int* mode_te, const int* mode_tm, bool keep_factors,
                const std::vector<int>* cell_quad, const std::vector<int>* cell_vertex,
                const RectCellQuadrature* cached_cut, const std::vector<int>* cached_orders,
                const std::vector<Q1Stencil>* q1_quad, const std::vector<Q1Stencil>* q1_vertex,
                const PSControlCache* ps_cache, SigmaMap* retained_material) {
  out.clear();
  typedef void (*SetMaterialMem)(const double*, const double*, const double*, int, int, const double*, int);
  void* lib = nullptr;
  SetMaterialMem set_mat = nullptr;
  if (request.forward_discretization == "hp3" && !request.cell_cut_quadrature && !request.geometric_sigma) {
    lib = open_mt2d(request.lib_path, error);
    if (!lib) return 1;
    set_mat = reinterpret_cast<SetMaterialMem>(dlsym(lib, "mt2d_set_material_mem"));
  }
  ForwardPacketInfo pkt;
  if (prepare_forward_packet(mesh, freqs, request, cell_quad, cell_vertex, cached_cut,
                             cached_orders, q1_quad, q1_vertex, ps_cache, retained_material,
                             pkt, error, set_mat != nullptr) != 0) {
    return 1;
  }
  const std::string& work = pkt.work;
  const std::string& base = pkt.base;
  const std::string& model_hash = pkt.model_hash;
  const std::string& mesh_hash = pkt.mesh_hash;
  const bool hp3 = pkt.hp3;
  const bool cut = pkt.cut;
  const int n = pkt.n;
  const int ntri = pkt.ntri;
  const int cached_n2 = pkt.cached_n2;
  const int cached_n4 = pkt.cached_n4;
  const std::size_t nquad_written = pkt.nquad_written;
  if (!lib) {
    lib = open_mt2d(request.lib_path, error);
    if (!lib) return 1;
  }
  typedef void (*SetRespMem)(int);
  typedef int (*GetRespMem)(double*, int, int*, int*, int*, int*, int*, int*);
  SetRespMem set_resp_mem = reinterpret_cast<SetRespMem>(dlsym(lib, "mt2d_set_response_mem_only"));
  GetRespMem get_resp_mem = reinterpret_cast<GetRespMem>(dlsym(lib, "mt2d_get_station_responses"));
  const bool use_mem_resp = hp3 && freq_draw == nullptr && set_resp_mem != nullptr && get_resp_mem != nullptr;
  const std::string out_dir = work + "/out";
  if (mkdir(out_dir.c_str(), 0755) != 0 && errno != EEXIST) {
    error = "failed to create output directory";
    return 1;
  }
  if(hp3 && !use_mem_resp)for(size_t f=0;f<freqs.size();++f){
    std::string dir=out_dir;if(freqs.size()>1){char sub[32];std::snprintf(sub,sizeof(sub),"/f%03zu",f);dir+=sub;}
    std::remove((dir+"/2dmt_discretization").c_str());std::remove((dir+"/2dmt_solver_execution.json").c_str());
    std::remove((dir+"/2dmt_tipper").c_str());
  }
  if(hp3){typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(lib,"mt2d_hp3_adjoint_version"));if(!cap || (cap()!=1 && cap()!=2) || (cut && cap()!=2)){error="HP3 adjoint capability unavailable";return 1;}}

  typedef int (*RunFreqs)(const char*, const double*, int);
  RunFreqs run = reinterpret_cast<RunFreqs>(dlsym(lib, "mt2d_run_freqs"));
  if (!run) {
    error = "forward library missing mt2d_run_freqs";
    return 1;
  }
  int rc = 1;
  bool missing_hook = false;
  {
    EnvGuard env(work);
    char side[64];
    std::snprintf(side, sizeof(side), "%.16g", request.side_sigma);
    char dl[64], dr[64];
    std::snprintf(dl, sizeof(dl), "%.16g", request.side_depth_left);
    std::snprintf(dr, sizeof(dr), "%.16g", request.side_depth_right);
    typedef int (*SolverAvail)(const char*);
    SolverAvail avail = reinterpret_cast<SolverAvail>(dlsym(lib, "mt2d_solver_available"));
    std::string chosen_solver;
    if (avail) {
      if (const char* req = std::getenv("MT2D_SOLVER")) {
        if (req[0] != '\0' && avail(req)) chosen_solver = req;
      }
      if (chosen_solver.empty()) {
        static const char* kOrder[] = {"pardiso", "mumps", "umfpack", "eigen", "auto"};
        for (const char* cand : kOrder) {
          if (avail(cand)) { chosen_solver = cand; break; }
        }
      }
    }
    if (chosen_solver.empty()) {
      error = "forward library has no available sparse solver backend";
      return 1;
    }
    env.set("MT2D_SOLVER", chosen_solver);
    if(cut){env.set("MT2D_SIGQ3_MODEL_SHA256",model_hash);env.set("MT2D_SIGQ3_MESH_SHA256",mesh_hash);}
    env.set("MT2D_SIGMA_GP", "0");
    env.set("MT2D_VERTEX_SIGMA", "1");
    env.set("MT2D_PY_SIDE", "1");
    env.set("MT2D_PY_POST", "1");
    env.set("MT2D_DUMP_FIELDS", "0");
    env.set("MT2D_PROFILE", "0");
    env.set("MT2D_QUASI_STATIC", "1");
    env.set("MT2D_ORDER", hp3?"4":"2");
    if(!hp3)env.set("MT2D_HP24_ORDERS", "");
    if(hp3){env.set("MT2D_HP24_ORDERS",base+".orders");env.set("MT2D_PARDISO_MODE","c6");env.set("MT2D_PARDISO_FACTORS","2");env.set("MT2D_QUAD_SIGMA","1");env.set("MT2D_P2_EXTRACT","grad");env.set("MT2D_ACCURACY_DIAGNOSTICS","0");env.set("MT2D_ACCURACY_VERTICAL_EDGE","0");env.set("MT2D_ACCURACY_CONSISTENT_FLUX","0");env.set("MT2D_AIR_DTN","0");env.set("MT2D_HANGING_FILE","");}

    std::string threads = "1";
    if (const char* th = std::getenv("INV2D_THREADS")) {
      char* end = nullptr;
      const long n = std::strtol(th, &end, 10);
      if (end != th && end != nullptr && *end == '\0' && n > 0) threads = th;
    }
    env.set("OMP_NUM_THREADS", threads);
    env.set("OPENBLAS_NUM_THREADS", threads);
    env.set("MKL_NUM_THREADS", threads);
    env.set("VECLIB_MAXIMUM_THREADS", threads);
    env.set("MT2D_SIDE_SIG", side);
    env.set("MT2D_SIDE_DL", request.side_depth_left != 0.0 ? std::string(dl) : std::string());
    env.set("MT2D_SIDE_DR", request.side_depth_right != 0.0 ? std::string(dr) : std::string());
    env.set("MT2D_OUT_DIR", out_dir);
    env.set("BMT_SIGMA_LINEAR_CONTRAST", "0");
    typedef void (*SetMask)(const int*, const int*, int);
    SetMask set_mask = reinterpret_cast<SetMask>(dlsym(lib, "mt2d_set_mode_mask"));
    const int nfreq_mask = static_cast<int>(freqs.size());
    bool want_skip = false;
    if (mode_te != nullptr && mode_tm != nullptr) {
      for (int i = 0; i < nfreq_mask; ++i) {
        if (mode_te[i] == 0 || mode_tm[i] == 0) want_skip = true;
      }
    }
    if (want_skip && set_mask == nullptr) {
      error = "forward library does not support mode skipping";
      return 1;
    }
    if (set_mask != nullptr) {
      if (mode_te != nullptr && mode_tm != nullptr) set_mask(mode_te, mode_tm, nfreq_mask);
      else set_mask(nullptr, nullptr, 0);
    }
    {
      typedef void (*SetLevel)(int, const int*, const double*, const double*, double*, double*);
      SetLevel set_level = reinterpret_cast<SetLevel>(dlsym(lib, "mt2d_set_level_samples"));
      if (request.level_npoint > 0) {
        if (set_level == nullptr || request.level_elem == nullptr || request.level_l0 == nullptr ||
            request.level_l1 == nullptr || request.level_gte == nullptr || request.level_gtm == nullptr) {
          error = "forward library missing level-set interface derivative API";
          return 1;
        }
        set_level(request.level_npoint, request.level_elem, request.level_l0, request.level_l1, request.level_gte,
                  request.level_gtm);
      } else if (set_level != nullptr) {
        set_level(0, nullptr, nullptr, nullptr, nullptr, nullptr);
      }
    }
    typedef void (*SetKeep)(int);
    SetKeep set_keep = reinterpret_cast<SetKeep>(dlsym(lib, "mt2d_set_keep_factors"));
    if (keep_factors && set_keep == nullptr) {
      error = "forward library does not support factor retention";
      return 1;
    }
    if (set_keep != nullptr) set_keep(keep_factors ? 1 : 0);
    if (set_resp_mem != nullptr) set_resp_mem(use_mem_resp ? 1 : 0);
    if (set_mat != nullptr) {
      if (pkt.mem_material_ready) {
        set_mat(pkt.mem_bary.data(), pkt.mem_qweight.data(), pkt.mem_qsigma_ptr,
                ntri, 100, pkt.mem_station_sigma.data(), n);
      } else {
        set_mat(nullptr, nullptr, nullptr, 0, 0, nullptr, 0);
      }
    }
    if (freq_draw != nullptr) {
      typedef void (*SetFreq)(int (*)(int, int, double*, void*), void*);
      typedef void (*SetProbe)(int, int (*)(int, int, int, double*, void*),
                               int (*)(int, int, const double*, int, const double*, int, void*), void*);
      SetFreq set = reinterpret_cast<SetFreq>(dlsym(lib, "mt2d_set_freq_draw"));
      SetProbe set_probe = reinterpret_cast<SetProbe>(dlsym(lib, "mt2d_set_freq_probes"));
      if (!set) {
        missing_hook = true;
      } else if (nprobe > 0 && (freq_probe == nullptr || probe_accum == nullptr || !set_probe)) {
        error = "forward library missing curvature probe API";
        rc = 1;
      } else {
        set(freq_draw, freq_user);
        if (nprobe > 0) set_probe(nprobe, freq_probe, probe_accum, freq_user);
        rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
        if (nprobe > 0 && set_probe) set_probe(0, nullptr, nullptr, nullptr);
        set(nullptr, nullptr);
      }
    } else if (draw != nullptr) {
      typedef int (*SetDeriv)(const double*, int, int);
      SetDeriv set = reinterpret_cast<SetDeriv>(dlsym(lib, "mt2d_set_output_deriv"));
      if (!set || set(draw, static_cast<int>(freqs.size()), nstat) != 0) {
        error = "forward library does not accept data misfit derivatives";
        rc = 1;
      } else {
        rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
      }
    } else {
      rc = run("mesh.config", freqs.data(), static_cast<int>(freqs.size()));
    }
    if (set_resp_mem != nullptr) set_resp_mem(0);
    if (set_mat != nullptr) set_mat(nullptr, nullptr, nullptr, 0, 0, nullptr, 0);
    if (set_mask != nullptr) set_mask(nullptr, nullptr, 0);
  }
  if (rc == 0 && (dquad != nullptr || dvert != nullptr)) {
    typedef int (*TakeDeriv)(double*, int, double*, int);
    TakeDeriv take = reinterpret_cast<TakeDeriv>(dlsym(lib, "mt2d_take_sigma_deriv"));
    if (dquad == nullptr || dvert == nullptr || !take) {
      error = "conductivity derivative not available";
      rc = 2;
    } else {
      dquad->assign(static_cast<size_t>(nquad_written), 0.0);
      dvert->assign(static_cast<size_t>(n), 0.0);
      rc = take(dquad->data(), static_cast<int>(dquad->size()), dvert->data(), n);
      if (rc != 0) error = "conductivity derivative not available";
    }
  }
  if (missing_hook) {
    error = "forward library missing per-frequency adjoint API";
    return 9;
  }
  if (rc != 0) {
    error = error.empty() ? "forward solve failed" : error;
    return rc;
  }
  if (use_mem_resp) {
    int nf_r = 0, ns_r = 0, ndof_r = 0, n2_r = 0, n4_r = 0, fac_r = 0;
    if (get_resp_mem(nullptr, 0, &nf_r, &ns_r, &ndof_r, &n2_r, &n4_r, &fac_r) != 0 ||
        nf_r != static_cast<int>(freqs.size()) || ns_r <= 0 || ndof_r < 6 ||
        n2_r != cached_n2 || n4_r != cached_n4 || n2_r + n4_r != ntri ||
        fac_r < 2 || fac_r > 2 * nf_r) {
      error = "HP3 requires actual order24 selection and C6 dual-factor execution evidence";
      return 1;
    }
    std::vector<double> resp_buf(static_cast<size_t>(nf_r) * static_cast<size_t>(ns_r) * 5);
    if (get_resp_mem(resp_buf.data(), static_cast<int>(resp_buf.size()),
                     nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) != 0) {
      error = "no station responses returned";
      return 1;
    }
    out.reserve(static_cast<size_t>(nf_r) * static_cast<size_t>(ns_r));
    for (int f = 0; f < nf_r; ++f) {
      const double freq = freqs[static_cast<size_t>(f)];
      const double* src = resp_buf.data() + static_cast<size_t>(f) * static_cast<size_t>(ns_r) * 5;
      for (int s = 0; s < ns_r; ++s) {
        Prediction p;
        p.y_m = src[5 * s + 0];
        p.rho_te = src[5 * s + 1];
        p.rho_tm = src[5 * s + 2];
        p.phase_te = fold_te(-src[5 * s + 3]);
        p.phase_tm = fold_tm(-src[5 * s + 4]);
        p.freq_hz = freq;
        out.push_back(p);
      }
    }
    return 0;
  }
  for (size_t f = 0; f < freqs.size(); ++f) {
    std::string dir = out_dir;
    if (freqs.size() > 1) {
      char sub[16];
      std::snprintf(sub, sizeof(sub), "/f%03zu", f);
      dir += sub;
    }
    if(hp3){
      const int n2 = cached_n2, n4 = cached_n4;
      std::ifstream disc(dir+"/2dmt_discretization");int actual=0,ndof=0,p2=0,p4=0;disc>>actual>>ndof>>p2>>p4;
      std::ifstream evidence(dir+"/2dmt_solver_execution.json");std::string json((std::istreambuf_iterator<char>(evidence)),std::istreambuf_iterator<char>());
      double schema=0,frequency=0,mtype=0,factors=0,status=0;
      if(!disc || actual!=24 || ndof<6 || p2!=n2 || p4!=n4 || n2+n4!=ntri ||
         !execution_number(json,"schema",schema) || schema!=1 || !execution_number(json,"frequency",frequency) || std::abs(frequency-freqs[f])>1e-12*std::abs(freqs[f]) ||
         !execution_number(json,"mtype",mtype) || mtype!=6 || !execution_number(json,"factors",factors) ||
         !(factors==2*freqs.size() || (!keep_factors && factors>=2 && factors<=2*freqs.size())) ||
         !execution_number(json,"error",status) || status!=0 ||
         !(execution_true(json,"solver_executed") || execution_true(json,"pardiso_executed"))){ 
        error="HP3 requires actual order24 selection and C6 dual-factor execution evidence";return 1;
      }
    }
    std::vector<Prediction> rows;
    if (load_station_file(dir, freqs[f], rows, error, hp3) != 0) return 1;
    out.insert(out.end(), rows.begin(), rows.end());
  }
  return 0;
}

}  // namespace fwd_internal

using namespace fwd_internal;

int run_forward(const ForwardMesh& mesh, const std::vector<double>& freqs, const ForwardRequest& request,
                std::vector<Prediction>& out, std::string& error, const double* draw, int nstat,
                std::vector<double>* dquad, std::vector<double>* dvert,
                int (*freq_draw)(int,int,double*,void*), void* freq_user, int nprobe,
                int (*freq_probe)(int,int,int,double*,void*),
                int (*probe_accum)(int,int,const double*,int,const double*,int,void*),
                const int* mode_te, const int* mode_tm, bool keep_factors) {
  return run_forward_impl(mesh,freqs,request,out,error,draw,nstat,dquad,dvert,freq_draw,freq_user,nprobe,
                          freq_probe,probe_accum,mode_te,mode_tm,keep_factors,nullptr,nullptr);
}

std::vector<double> frequencies_of(const std::vector<Datum>& data) {
  std::vector<double> frequencies;
  frequencies.reserve(data.size());
  for (const Datum& row:data) frequencies.push_back(row.freq_hz);
  std::sort(frequencies.begin(),frequencies.end());
  frequencies.erase(std::unique(frequencies.begin(),frequencies.end()),frequencies.end());
  return frequencies;
}

const Prediction* match_prediction(const std::vector<Prediction>& predicted, double x_m, double freq_hz) {
  const Prediction* best = nullptr;
  double best_df = 1.e-6, best_dy = 1.;
  for (const Prediction& row:predicted) {
    const double df=frequency_distance(row.freq_hz,freq_hz);
    const double dy=std::abs(row.y_m-x_m);
    if (df<=best_df && dy<=1. && (!best || df<best_df || dy<best_dy)) {
      best=&row;
      best_df=df;
      best_dy=dy;
    }
  }
  return best;
}

int data_gradient(const ForwardMesh& mesh, const std::vector<Datum>& data, const std::vector<double>& freqs,
                  const ForwardRequest& request, double rho_min, double rho_max, std::vector<double>& dphi_dy,
                  double& phi, std::string& error, std::vector<Prediction>* predictions, bool with_gradient,
                  int nprobe, std::vector<double>* node_diag, bool keep_factors, const std::vector<double>* y_mesh,
                  std::vector<std::vector<double>>* node_probes, std::vector<double>* raw_log10_gradient,
                  std::vector<std::vector<double>>* raw_node_probes) {
  if((request.cell_model||request.q1_model||request.ps_control_model) && with_gradient){error="independent material gradients require the corresponding HP3 material session";return 1;}
  if(request.forward_discretization=="hp3")for(const auto& datum:data)if(datum.q==Quantity::TipperRe || datum.q==Quantity::TipperIm){error="HP3 tipper is not supported";return 1;}
  if(raw_log10_gradient)raw_log10_gradient->clear();
  if(node_probes)node_probes->clear();
  if(raw_node_probes)raw_node_probes->clear();
  if (nprobe > 0 && (!with_gradient || node_diag == nullptr)) {
    error = "curvature probe requires gradient";
    return 1;
  }
  if (request.geometric_sigma && with_gradient) {
    error = "geometric conductivity derivative is not nodal";
    return 1;
  }
  if (request.dp1_log10 != nullptr && with_gradient) {
    error = "DP1 derivative is not on shared vertices";
    return 1;
  }
  std::vector<Prediction> pred;
  std::vector<double> dquad, dvert;
  std::vector<int> mode_te, mode_tm;
  active_modes(data, freqs, mode_te, mode_tm);
  const int* te_mask = mode_te.empty() ? nullptr : mode_te.data();
  const int* tm_mask = mode_tm.empty() ? nullptr : mode_tm.data();
  std::vector<std::vector<double>> probe_q, probe_v;
  SigmaMap sigmap;
  bool fused = false;
  if (with_gradient) {
    FreqHookCtx ctx;
    ctx.data = &data;
    ctx.freqs = &freqs;
    ctx.error = &error;
    if (nprobe > 0) {
      probe_q.resize(static_cast<size_t>(nprobe));
      probe_v.resize(static_cast<size_t>(nprobe));
      ctx.probe_q = &probe_q;
      ctx.probe_v = &probe_v;
    }
    const int rc = run_forward(mesh, freqs, request, pred, error, nullptr, 0, &dquad, &dvert, inv2d_on_freq, &ctx,
                               nprobe, inv2d_on_probe, inv2d_on_probe_accum, te_mask, tm_mask, keep_factors);
    if (rc == 0) fused = true;
    else if (nprobe > 0 || rc != 9) return rc;
    else error.clear();
  }
  if (!fused) {
    const int rc0 = run_forward(mesh, freqs, request, pred, error, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                nullptr, nullptr, te_mask, tm_mask, keep_factors);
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
    dphi_dy.assign(mesh.y.size(), 0.0);
    return 0;
  }
  if (!fused) {
    const int rc1 = run_forward(mesh, freqs, request, pred, error, draw.data(), nstat, &dquad, &dvert, nullptr, nullptr,
                                0, nullptr, nullptr, te_mask, tm_mask, keep_factors);
    if (rc1 != 0) return rc1;
  }
  if (predictions != nullptr) *predictions = pred;
  if (sigmap.field == nullptr && prepare_sigma_map(mesh, sigmap, error, request.forward_discretization=="hp3") != 0) return 1;
  if (apply_sigma_deriv(sigmap, mesh, rho_min, rho_max, dquad, dvert, dphi_dy, error, y_mesh, raw_log10_gradient, request.forward_discretization=="hp3") != 0) return 1;
  if (nprobe > 0) {
    node_diag->assign(mesh.y.size(), 0.0);
    if(node_probes)node_probes->reserve(nprobe);
    if (static_cast<int>(probe_q.size()) != nprobe) {
      error = "curvature probe missing derivatives";
      return 1;
    }
    for (int p = 0; p < nprobe; ++p) {
      std::vector<double> dy,raw;
      if (apply_sigma_deriv(sigmap, mesh, rho_min, rho_max, probe_q[static_cast<size_t>(p)],
                            probe_v[static_cast<size_t>(p)], dy, error, y_mesh, raw_node_probes ? &raw : nullptr, request.forward_discretization=="hp3") != 0) {
        return 1;
      }
      for (size_t i = 0; i < dy.size(); ++i) {
        if (!std::isfinite(dy[i])) {
          error = "curvature probe is non-finite";
          return 1;
        }
        (*node_diag)[i] += dy[i] * dy[i];
      }
      if(node_probes)node_probes->push_back(std::move(dy));
      if(raw_node_probes)raw_node_probes->push_back(std::move(raw));
    }
    for (size_t i = 0; i < node_diag->size(); ++i) (*node_diag)[i] *= 2.0 / static_cast<double>(nprobe);
  }
  return 0;
}

}  // namespace inv2d
