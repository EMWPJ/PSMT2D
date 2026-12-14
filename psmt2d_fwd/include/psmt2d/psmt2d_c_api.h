/* Copyright (c) 2026 Peijie Wang et al.
 * SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
 * See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
 */

#ifndef PSMT2D_C_API_H
#define PSMT2D_C_API_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * C ABI for the 2D MT mixed-order P2/P4 FEM forward, adjoint, and tangent library.
 * Loaded dynamically by inv2d via dlopen (INV2D_MT2D_LIB).
 */

/* Returns the supported adjoint/tangent ABI version (2). */
int mt2d_hp3_adjoint_version(void);

/* Returns 1 if the requested sparse solver backend (e.g., "pardiso") is available. */
int mt2d_solver_available(const char* name);

/* Optional per-frequency TE/TM active mask (length nfreq); pass NULL to solve both modes. */
void mt2d_set_mode_mask(const int* te, const int* tm, int nfreq);

/* Retain per-frequency PARDISO factors across adjoint/tangent calls when on != 0. */
void mt2d_set_keep_factors(int on);

/* Set frequency-level worker thread count (1 = strict serial; >1 = parallel over frequencies). */
void mt2d_set_freq_threads(int nthreads);

/* Release all retained PARDISO symbolic/numeric factors and cached session fields. */
void mt2d_session_close(void);

/*
 * Run forward modeling for nfreq frequencies using mesh/material files prefixed by
 * config_path (with optional ".config" suffix). Writes station responses to MT2D_OUT_DIR.
 * Returns 0 on success.
 */
int mt2d_run_freqs(const char* config_path, const double* freqs, int nfreq);

/* Query active retained session dimensions: frequencies, stations, quadrature points, vertices. */
int mt2d_session_info(int* nfreq, int* nstat, int* nquad, int* nvert);

/*
 * Station-response buffer layout (`draw`):
 *   Each frequency stores `6 * nstat` contiguous doubles in station-major order, with
 *   6 channels per station:
 *     [0] TE apparent resistivity (RHOXY, Ohm-m)
 *     [1] TE phase (PHSXY, degrees, raw exp(-i*omega*t) convention)
 *     [2] TM apparent resistivity (RHOYX, Ohm-m)
 *     [3] TM phase (PHSYX, degrees, raw exp(-i*omega*t) convention)
 *     [4..5] reserved channels (zero-padded / unused by TE/TM).
 *   Note: external callers using the standard exp(+i*omega*t) MT phase convention
 *   must negate both phase channels [1] and [3] (as in inv2d/src/forward_session.cpp).
 *   For single-frequency calls (`mt2d_session_jt`/`mt2d_session_jv`), `draw` has length `6 * nstat`.
 *   For full-survey calls (`mt2d_session_survey_*`), `draw` has length `6 * nstat * nfreq`
 *   (frequency-major blocks of `6 * nstat` doubles).
 */

/* Single-frequency discrete adjoint (J^T * draw) -> (dquad, dvert). */
int mt2d_session_jt(int ifreq, const double* draw, int nstat,
                    double* dquad, int nquad, double* dvert, int nvert);

/* Single-frequency tangent-linear operator (J * (dquad, dvert)) -> draw. */
int mt2d_session_jv(int ifreq, const double* dquad, int nquad,
                    const double* dvert, int nvert, double* draw, int nstat);

/* Full-survey discrete adjoint summed over all retained frequencies. */
int mt2d_session_survey_jt(const double* draw, int nstat, int nfreq,
                           double* dquad, int nquad, double* dvert, int nvert);

/* Full-survey tangent-linear operator across all retained frequencies. */
int mt2d_session_survey_jv(const double* dquad, int nquad,
                           const double* dvert, int nvert,
                           double* draw, int nstat, int nfreq);

/* Frequency-selected tangent-linear operator; frequencies with selected[f] == 0 are skipped. */
int mt2d_session_survey_jv_selected(const double* dquad, int nquad,
                                    const double* dvert, int nvert,
                                    double* draw, int nstat, int nfreq,
                                    const int* selected);

/* Band-grouped discrete adjoint accumulating into count separate output buffers. */
int mt2d_session_survey_jt_bands(const double* draw, int nstat, int nfreq,
                                 const int* bands, int count,
                                 double* const* dquad, int nquad,
                                 double* const* dvert, int nvert);

#ifdef __cplusplus
}
#endif

#endif /* PSMT2D_C_API_H */
