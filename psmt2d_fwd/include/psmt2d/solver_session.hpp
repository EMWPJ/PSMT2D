// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#ifndef PSMT2D_SOLVER_SESSION_HPP
#define PSMT2D_SOLVER_SESSION_HPP

#include "psmt2d/fem_basis.hpp"
#include "psmt2d/sparse_solver.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace psmt2d {

// Nonzero entry of the P4-to-P2 edge-constraint prolongation matrix T.
struct TEntry {
  int k;
  int j;
  double val;
};

// Geometric and local-to-global connectivity data for one triangular element.
struct ElementData {
  int v[3];
  int attr;
  int order;            // 2 (quadratic) or 4 (quartic)
  double area;
  double gl[3][2];      // Gradients of barycentric coordinates (grad L_i)
  double g00, g01, g11; // Reference metric tensor components
  int nloc;             // Active local DOFs (6 for P2; 9..15 for constrained/full P4)
  int gdof[15];
  bool p4_identity;     // True if all three edges of a P4 element are unconstrained P4
  double T[15][15];     // Constraint matrix mapping local DOFs to standard P4 lattice
  std::vector<TEntry> t_nz;
  size_t mat_off;       // Offset into flattened element stiffness/mass arrays
};

// Retained forward fields and assembled matrix values for a single frequency.
struct FreqSnapshot {
  double freq = 0.0;
  bool solve_mode[2] = {false, false}; // [0]: TE, [1]: TM
  int slot[2] = {-1, -1};              // 1-based PARDISO factor slot per mode
  std::vector<double> aval[2];         // Upper-triangular CSR values (interleaved complex)
  std::vector<Complex> u[2];           // Full nodal field vectors (size ndof)
};

// Cached forward fields evaluated at element quadrature points for the active session.
struct CachedGroupU {
  bool te_ready = false;
  bool tm_ready = false;
  int nfreq = 0;
  std::vector<double> u_te;    // ne * nfreq * 2 * nq
  std::vector<double> u_tm_xi; // ne * nfreq * 2 * nq
  std::vector<double> u_tm_et; // ne * nfreq * 2 * nq

  void invalidate() {
    te_ready = false;
    tm_ready = false;
    nfreq = 0;
  }

  void release() {
    te_ready = false;
    tm_ready = false;
    nfreq = 0;
    std::vector<double>().swap(u_te);
    std::vector<double>().swap(u_tm_xi);
    std::vector<double>().swap(u_tm_et);
  }
};

struct ScatterEntry {
  int loc_idx;
  int csr_pos;
};

struct BcEntry {
  int red_row;
  int bc_col;
  int loc_idx;
};

struct StationTerm {
  int elem_id;
  int gdof;
  double coeff;
};

// Stateful 2D MT FEM session managing mesh caching, TE/TM PARDISO factor banks,
// forward solves, discrete adjoint (VJP), and tangent (JVP) operators.
class SolverSession {
 public:
  int nv = 0, nt = 0, nq = 100, ndof = 0;
  std::vector<double> vy, vz;
  std::vector<int> vmarker, tri_v_cache, tri_attr_cache, orders_cache;
  std::vector<int> stations;
  std::vector<double> station_sigma;
  std::vector<double> bary, qweight, qsigma;

  // Optional non-owning in-memory HP3 material payload (bypasses SIGQ/SACC disk I/O).
  const double* ext_bary = nullptr;
  const double* ext_qweight = nullptr;
  const double* ext_qsigma = nullptr;
  const double* ext_station_sigma = nullptr;
  int ext_nt = 0, ext_nq = 0, ext_nv = 0;

  // Optional in-memory station response output buffer (bypasses per-freq disk writes).
  bool response_mem_only = false;
  std::vector<double> last_resp;
  int last_nfreq = 0, last_nstat = 0, last_ndof = 0, last_n2 = 0, last_n4 = 0, last_factors = 0;

  // Fast stat-based + raw-byte unchanged-mesh detection across inversion steps.
  struct FileSig {
    long long mtime_sec = 0;
    long long mtime_nsec = 0;
    long long size = -1;
    long long ino = -1;
    bool operator==(const FileSig& o) const {
      return size >= 0 && size == o.size && ino == o.ino &&
             mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec;
    }
  };
  std::string cached_base, cached_ord_path;
  FileSig sig_node, sig_ele, sig_ord;
  std::string raw_node, raw_ele, raw_ord;
  bool geom_cached = false;

  std::vector<double> dof_y, dof_z;
  std::vector<ElementData> elems;
  std::vector<int> p2_elems, p4u_elems, p4c_elems;
  std::vector<int> earth_p2_elems, earth_p4u_elems, earth_p4c_elems;
  std::vector<char> is_bc, is_air_dof;
  std::vector<int> bc_dofs;

  // Reference element basis tables (nq x nloc and transposed nloc x nq).
  std::vector<double> p2_N, p2_Dxi, p2_Deta;
  std::vector<double> p2_N_T, p2_Dxi_T, p2_Deta_T;
  std::vector<double> p2_NN, p2_G00, p2_G01, p2_G11;
  std::vector<double> p4_N, p4_Dxi, p4_Deta;
  std::vector<double> p4_N_T, p4_Dxi_T, p4_Deta_T;
  std::vector<double> p4_NN, p4_G00, p4_G01, p4_G11;
  std::vector<double> ref_N4, ref_dN4;

  // Precomputed element matrices: S (stiffness), Sinv (1/sigma stiffness), M (mass), Msig (sigma mass).
  std::vector<double> elem_S, elem_Sinv, elem_M, elem_Msig;

  // Frequency-independent real CSR value arrays (eliminates per-frequency element scatter):
  // TE: A(w) = csr_Msig_te + i/(w*mu0) * csr_S_te; TM: A(w) = csr_Sinv_tm - i*(w*mu0) * csr_M_tm.
  std::vector<double> csr_S_te, csr_M_tm, csr_Msig_te, csr_Sinv_tm;
  std::vector<int> bc_elems_te, bc_elems_tm;

  // Decoupled TE (all interior DOFs) and TM (earth-only interior DOFs) sparse solvers.
  SparseSolverBank p_te, p_tm;
  std::string solver_name;
  int opt_iparm1 = 2, opt_iparm7 = 0, opt_iparm20 = 1;

  std::vector<std::vector<ScatterEntry>> elem_upper_scatter_te, elem_upper_scatter_tm;
  std::vector<std::vector<BcEntry>> elem_bc_entries_te, elem_bc_entries_tm;
  std::vector<std::vector<StationTerm>> station_dz;

  std::vector<FreqSnapshot> bank;
  std::vector<int> mode_te, mode_tm;
  bool keep_factors = false;
  int freq_threads = 1;  // Frequency-level parallelism (PSMT2D_FREQ_THREADS; defaults to auto <= 12)

  // Reusable adjoint/JVP nodal workspaces and lazy forward-field cache.
  std::vector<std::vector<Complex>> ws_lam0, ws_lam1, ws_r0, ws_r1;
  std::vector<int> ws_jvp_nz_idx;
  std::vector<double> ws_jvp_k_te, ws_jvp_k_tm;
  CachedGroupU cache_p2, cache_p4u;
  int u_cache_uses = 0;
  bool allow_u_cache = true;

  std::string out_dir;
  double side_sig = 0.01, side_dL = 0.0, side_dR = 0.0;
  double auto_dL = 0.0, auto_dR = 0.0;
  bool has_auto_side_d = false;
  bool has_explicit_side_dL = false, has_explicit_side_dR = false;
  double x0 = 0.0, x1 = 0.0;

  // Optional per-stage timing accumulators (enabled when PSMT2D_PROFILE=1).
  bool profile_on = false;
  double prof_io = 0, prof_mat = 0, prof_asm = 0, prof_p11 = 0, prof_p23 = 0;
  double prof_adj_back = 0, prof_adj_elem = 0, prof_jvp_elem = 0, prof_jvp_back = 0;
  int cnt_p23 = 0, cnt_adj_back = 0, cnt_jvp_back = 0;

  SolverSession();
  ~SolverSession();

  static double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // Externally linked persistent thread-pool dispatcher (defined in forward_solve.cpp).
  static void parallel_for_index_impl(int count, int nthreads,
                                      void (*fn)(int, void*), void* ctx);

  // Dynamic work-stealing parallel-for over [0, count) backed by a persistent worker team.
  // When nthreads <= 1 or count <= 1, executes strictly serially on the calling thread.
  template <typename Func>
  static void parallel_for_index(int count, int nthreads, Func&& fn) {
    if (count <= 0) return;
    const int nworkers = std::min(count, std::max(1, nthreads));
    if (nworkers <= 1) {
      for (int i = 0; i < count; ++i) fn(i);
      return;
    }
    auto* fn_ptr = &fn;
    parallel_for_index_impl(
        count, nworkers,
        [](int idx, void* ctx) { (*static_cast<decltype(fn_ptr)>(ctx))(idx); },
        static_cast<void*>(fn_ptr));
  }

  void release_pardiso();
  void eval_p4c_basis(const ElementData& el, int q, double N[15], double G[15][2]) const;

  // Mesh & material loading (mesh_and_material.cpp)
  bool load_mesh_and_material(const std::string& base);
  bool build_geometry();
  void build_csr_and_scatter(SparseSolverBank& ph, bool earth_only,
                             std::vector<std::vector<ScatterEntry>>& upper_scatter,
                             std::vector<std::vector<BcEntry>>& bc_entries);
  void compute_material_matrices_eigen(const std::vector<int>& ids, int nloc, int nsym,
                                       const std::vector<double>& ref_NN,
                                       const std::vector<double>& ref_G00,
                                       const std::vector<double>& ref_G01,
                                       const std::vector<double>& ref_G11);

  // Forward assembly, solve, and station extraction (forward_solve.cpp)
  Complex eval_bc(double y, double z, double omega, bool is_te) const;
  int run_freqs(const char* config_path, const double* freqs, int nfreq);
  bool compute_station_outputs_mem(int f, double omega, bool do_te, bool do_tm,
                                   const std::vector<Complex>& u0,
                                   const std::vector<Complex>& u1);
  bool write_station_outputs(const std::string& dir, double freq, double omega,
                             bool do_te, bool do_tm,
                             const std::vector<Complex>& u0,
                             const std::vector<Complex>& u1,
                             int n2, int n4) const;
  bool solve_symmetric_back(int f, int mode, const std::vector<Complex>& rhs_full,
                            std::vector<Complex>& sol_full);

  // Discrete adjoint and tangent operators (adjoint_tangent.cpp)
  bool can_cache_u() const;
  void ensure_u_cache_te(const std::vector<int>& earth_ids, int nloc,
                         const std::vector<double>& ref_N_T, CachedGroupU& cache);
  void ensure_u_cache_tm(const std::vector<int>& earth_ids, int nloc,
                         const std::vector<double>& ref_Dxi_T,
                         const std::vector<double>& ref_Deta_T, CachedGroupU& cache);
  void adjoint_contract_eigen(const std::vector<int>& earth_ids, int nloc, int nsym,
                              const std::vector<double>& ref_NN,
                              const std::vector<double>& ref_G00,
                              const std::vector<double>& ref_G01,
                              const std::vector<double>& ref_G11,
                              const std::vector<int>& act0, const std::vector<int>& act1,
                              const std::vector<std::vector<Complex>>& lam0,
                              const std::vector<std::vector<Complex>>& lam1,
                              const int* bands, int count, double* const* dquad_out);
  bool survey_adjoint_bands(const double* draw, int nstat, int nfreq,
                            const int* bands, int count,
                            double* const* dquad_out, int nquad_in,
                            double* const* dvert_out, int nvert_in);
  void jvp_rhs_eigen(const std::vector<int>& earth_ids, int nloc, int nsym,
                     const std::vector<double>& ref_NN,
                     const std::vector<double>& ref_G00,
                     const std::vector<double>& ref_G01,
                     const std::vector<double>& ref_G11,
                     const double* dquad,
                     const std::vector<int>& act0, const std::vector<int>& act1,
                     std::vector<std::vector<Complex>>& r0,
                     std::vector<std::vector<Complex>>& r1);
  bool survey_jvp_selected(const double* dquad, int nquad_in,
                           const double* dvert, int nvert_in,
                           double* draw, int nstat, int nfreq,
                           const int* selected);
};

// Process-wide singleton session used by the C ABI.
SolverSession& session();

}  // namespace psmt2d

#endif  // PSMT2D_SOLVER_SESSION_HPP
