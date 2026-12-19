// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// C ABI entrypoints forwarding to the process-wide SolverSession instance,
// with top-level exception-to-status guards and argument bounds checks.

#include "psmt2d/psmt2d_c_api.h"
#include "psmt2d/solver_session.hpp"

#include <cstring>
#include <new>
#include <vector>

namespace psmt2d {

SolverSession& session() {
  static SolverSession s;
  return s;
}

}  // namespace psmt2d

extern "C" {

int mt2d_hp3_adjoint_version(void) { return 2; }

int mt2d_solver_available(const char* name) {
  try {
    return psmt2d::sparse_solver_backend_available(name) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

void mt2d_set_mode_mask(const int* te, const int* tm, int nfreq) {
  try {
    auto& s = psmt2d::session();
    if (!te || !tm || nfreq <= 0) {
      s.mode_te.clear();
      s.mode_tm.clear();
    } else {
      s.mode_te.assign(te, te + nfreq);
      s.mode_tm.assign(tm, tm + nfreq);
    }
  } catch (...) {
  }
}

void mt2d_set_keep_factors(int on) {
  try {
    psmt2d::session().keep_factors = (on != 0);
  } catch (...) {
  }
}

void mt2d_set_freq_threads(int nthreads) {
  try {
    auto& s = psmt2d::session();
    s.freq_threads = (nthreads > 0) ? nthreads : 1;
  } catch (...) {
  }
}

void mt2d_session_close(void) {
  try {
    auto& s = psmt2d::session();
    s.release_pardiso();
    s.ext_bary = nullptr;
    s.ext_qweight = nullptr;
    s.ext_qsigma = nullptr;
    s.ext_station_sigma = nullptr;
    s.ext_nt = 0;
    s.ext_nq = 0;
    s.ext_nv = 0;
  } catch (...) {
  }
}

void mt2d_set_material_mem(const double* bary, const double* qweight,
                           const double* qsigma, int nt, int nq,
                           const double* station_sigma, int nv) {
  try {
    auto& s = psmt2d::session();
    if (!qsigma || !station_sigma || nt <= 0 || nq <= 0 || nv <= 0) {
      s.ext_bary = nullptr;
      s.ext_qweight = nullptr;
      s.ext_qsigma = nullptr;
      s.ext_station_sigma = nullptr;
      s.ext_nt = 0;
      s.ext_nq = 0;
      s.ext_nv = 0;
    } else {
      s.ext_bary = bary;
      s.ext_qweight = qweight;
      s.ext_qsigma = qsigma;
      s.ext_station_sigma = station_sigma;
      s.ext_nt = nt;
      s.ext_nq = nq;
      s.ext_nv = nv;
    }
  } catch (...) {
  }
}

void mt2d_set_response_mem_only(int on) {
  try {
    psmt2d::session().response_mem_only = (on != 0);
  } catch (...) {
  }
}

int mt2d_get_station_responses(double* out_resp, int max_doubles,
                               int* out_nfreq, int* out_nstat,
                               int* out_ndof, int* out_n2, int* out_n4, int* out_factors) {
  try {
    const auto& s = psmt2d::session();
    if (out_nfreq) *out_nfreq = s.last_nfreq;
    if (out_nstat) *out_nstat = s.last_nstat;
    if (out_ndof) *out_ndof = s.last_ndof;
    if (out_n2) *out_n2 = s.last_n2;
    if (out_n4) *out_n4 = s.last_n4;
    if (out_factors) *out_factors = s.last_factors;
    if (!out_resp) return 0;
    const size_t need = static_cast<size_t>(s.last_nfreq) * static_cast<size_t>(s.last_nstat) * 5;
    if (need == 0 || s.last_resp.size() < need || max_doubles < static_cast<int>(need)) return 1;
    std::memcpy(out_resp, s.last_resp.data(), need * sizeof(double));
    return 0;
  } catch (...) {
    return 1;
  }
}

int mt2d_run_freqs(const char* config_path, const double* freqs, int nfreq) {
  try {
    if (!config_path || !freqs || nfreq <= 0) return 1;
    return psmt2d::session().run_freqs(config_path, freqs, nfreq);
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_info(int* nfreq, int* nstat, int* nquad, int* nvert) {
  try {
    auto& s = psmt2d::session();
    if ((!s.p_te.any_ready() && !s.p_tm.any_ready()) || s.bank.empty()) return 1;
    if (nfreq) *nfreq = static_cast<int>(s.bank.size());
    if (nstat) *nstat = static_cast<int>(s.stations.size());
    if (nquad) *nquad = s.nt * s.nq;
    if (nvert) *nvert = s.nv;
    return 0;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_jt(int ifreq, const double* draw, int nstat,
                    double* dquad, int nquad, double* dvert, int nvert) {
  try {
    auto& s = psmt2d::session();
    if (!draw || !dquad || !dvert || nstat <= 0 || nquad < 0 || nvert < 0 ||
        ifreq < 0 || ifreq >= static_cast<int>(s.bank.size())) {
      return 1;
    }
    std::memset(dquad, 0, sizeof(double) * static_cast<size_t>(nquad));
    std::memset(dvert, 0, sizeof(double) * static_cast<size_t>(nvert));
    const int nfreq = static_cast<int>(s.bank.size());
    std::vector<double> full_draw(static_cast<size_t>(nfreq) * static_cast<size_t>(nstat) * 6, 0.0);
    std::memcpy(full_draw.data() + static_cast<size_t>(ifreq) * static_cast<size_t>(nstat) * 6,
                draw, sizeof(double) * static_cast<size_t>(nstat) * 6);
    double* qp[1] = {dquad};
    double* vp[1] = {dvert};
    return s.survey_adjoint_bands(full_draw.data(), nstat, nfreq, nullptr, 1, qp, nquad, vp, nvert) ? 0 : 1;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_jv(int ifreq, const double* dquad, int nquad,
                    const double* dvert, int nvert, double* draw, int nstat) {
  try {
    auto& s = psmt2d::session();
    if (!dquad || !dvert || !draw || nstat <= 0 || nquad < 0 || nvert < 0 ||
        ifreq < 0 || ifreq >= static_cast<int>(s.bank.size())) {
      return 1;
    }
    const int nfreq = static_cast<int>(s.bank.size());
    std::vector<int> sel(static_cast<size_t>(nfreq), 0);
    sel[static_cast<size_t>(ifreq)] = 1;
    std::vector<double> full_draw(static_cast<size_t>(nfreq) * static_cast<size_t>(nstat) * 6, 0.0);
    if (!s.survey_jvp_selected(dquad, nquad, dvert, nvert, full_draw.data(), nstat, nfreq, sel.data())) {
      return 1;
    }
    std::memcpy(draw, full_draw.data() + static_cast<size_t>(ifreq) * static_cast<size_t>(nstat) * 6,
                sizeof(double) * static_cast<size_t>(nstat) * 6);
    return 0;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_survey_jt(const double* draw, int nstat, int nfreq,
                           double* dquad, int nquad, double* dvert, int nvert) {
  try {
    if (!draw || !dquad || !dvert || nstat <= 0 || nfreq <= 0 || nquad < 0 || nvert < 0) return 1;
    std::memset(dquad, 0, sizeof(double) * static_cast<size_t>(nquad));
    std::memset(dvert, 0, sizeof(double) * static_cast<size_t>(nvert));
    double* qp[1] = {dquad};
    double* vp[1] = {dvert};
    return psmt2d::session().survey_adjoint_bands(draw, nstat, nfreq, nullptr, 1, qp, nquad, vp, nvert) ? 0 : 1;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_survey_jv(const double* dquad, int nquad,
                           const double* dvert, int nvert,
                           double* draw, int nstat, int nfreq) {
  try {
    if (!dquad || !dvert || !draw || nstat <= 0 || nfreq <= 0 || nquad < 0 || nvert < 0) return 1;
    return psmt2d::session().survey_jvp_selected(dquad, nquad, dvert, nvert, draw, nstat, nfreq, nullptr) ? 0 : 1;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_survey_jv_selected(const double* dquad, int nquad,
                                    const double* dvert, int nvert,
                                    double* draw, int nstat, int nfreq,
                                    const int* selected) {
  try {
    if (!dquad || !dvert || !draw || !selected || nstat <= 0 || nfreq <= 0 || nquad < 0 || nvert < 0) return 1;
    return psmt2d::session().survey_jvp_selected(dquad, nquad, dvert, nvert, draw, nstat, nfreq, selected) ? 0 : 1;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

int mt2d_session_survey_jt_bands(const double* draw, int nstat, int nfreq,
                                 const int* bands, int count,
                                 double* const* dquad, int nquad,
                                 double* const* dvert, int nvert) {
  try {
    if (!draw || !bands || !dquad || !dvert || count <= 0 ||
        nstat <= 0 || nfreq <= 0 || nquad < 0 || nvert < 0) {
      return 1;
    }
    for (int b = 0; b < count; ++b) {
      if (!dquad[b] || !dvert[b]) return 1;
      std::memset(dquad[b], 0, sizeof(double) * static_cast<size_t>(nquad));
      std::memset(dvert[b], 0, sizeof(double) * static_cast<size_t>(nvert));
    }
    return psmt2d::session().survey_adjoint_bands(draw, nstat, nfreq, bands, count, dquad, nquad, dvert, nvert) ? 0 : 1;
  } catch (const std::bad_alloc&) {
    return -2;
  } catch (...) {
    return -1;
  }
}

}  // extern "C"
