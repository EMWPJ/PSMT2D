// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#ifndef PSMT2D_PARDISO_HANDLE_HPP
#define PSMT2D_PARDISO_HANDLE_HPP

#include <algorithm>
#include <cstring>
#include <vector>

extern "C" {
void PARDISO(void* pt[], const int* maxfct, const int* mnum,
             const int* mtype, const int* phase, const int* n,
             const void* a, const int* ia, const int* ja,
             const int* perm, const int* nrhs, int* iparm,
             const int* msglvl, const void* b, void* x, int* error);
int MKL_Set_Num_Threads_Local(int nth);
}

namespace psmt2d {

// Independent PARDISO handle instance (safe to execute concurrently on separate threads
// when each worker uses its own PardisoSlot and MKL_Set_Num_Threads_Local(1)).
struct PardisoSlot {
  void* pt[64];
  int iparm[64];
  int maxfct = 0;
  bool ready = false;

  PardisoSlot() {
    std::memset(pt, 0, sizeof(pt));
    std::memset(iparm, 0, sizeof(iparm));
  }

  void init_iparm(int opt_iparm1, int opt_iparm7, int opt_iparm20) {
    std::memset(pt, 0, sizeof(pt));
    std::memset(iparm, 0, sizeof(iparm));
    iparm[0] = 1;
    iparm[1] = opt_iparm1;
    iparm[7] = opt_iparm7;
    iparm[9] = 8;
    iparm[10] = 0;
    iparm[12] = 0;
    iparm[17] = -1;
    iparm[18] = 0;
    iparm[20] = opt_iparm20;
  }

  int call(int phase, int mnum, int n, const int* ia, const int* ja,
           double* a, double* b, double* x) {
    int mtype = 6, nrhs = 1, msglvl = 0, perm = 0, err = 0;
    PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &n, a,
            ia, ja, &perm, &nrhs, iparm, &msglvl, b, x, &err);
    return err;
  }

  void release(int n, const int* ia, const int* ja) {
    if (!ready) return;
    int phase = -1, err = 0, mnum = 1, mtype = 6, nrhs = 1, msglvl = 0, perm = 0;
    double dummy = 0.0;
    PARDISO(pt, &maxfct, &mnum, &mtype, &phase, &n, &dummy,
            ia, ja, &perm, &nrhs, iparm, &msglvl, &dummy, &dummy, &err);
    std::memset(pt, 0, sizeof(pt));
    std::memset(iparm, 0, sizeof(iparm));
    ready = false;
    maxfct = 0;
  }
};

// Manages one complex-symmetric (mtype = 6) upper-triangular CSR system and its
// retained Intel MKL PARDISO symbolic/numeric factor bank. Supports:
//   - Serial shared-handle mode (1 PardisoSlot with maxfct = nfreq), and
//   - Worker-partitioned slot pool (min(nfreq, nworkers) independent PardisoSlots,
//     cyclic frequency assignment f -> slot (f % nslots), mnum = (f / nslots) + 1).
struct PardisoHandle {
  int n = 0;
  std::vector<int> ia;           // 1-based CSR row pointers (size n + 1)
  std::vector<int> ja;           // 1-based upper-triangular CSR column indices
  int nnz_u = 0;

  std::vector<int> full_to_red;  // Global DOF -> reduced unknown index (-1 if Dirichlet)
  std::vector<int> red_to_full;  // Reduced unknown index -> global DOF

  std::vector<PardisoSlot> slots;
  int nslots_active = 0;

  bool any_ready() const {
    for (const auto& s : slots) {
      if (s.ready) return true;
    }
    return false;
  }

  int num_slots() const {
    return nslots_active;
  }

  int total_factors() const {
    int tot = 0;
    for (const auto& s : slots) tot += s.maxfct;
    return tot;
  }

  // Configure worker-partitioned slot layout for the requested frequency count and
  // thread budget. Preserves existing symbolic factorizations whenever the slot
  // count matches and every slot has sufficient maxfct capacity.
  void configure_slots(int nfreq, bool keep_factors, int nworkers) {
    const int want_nslots = (nworkers > 1 && nfreq > 1) ? std::min(nfreq, nworkers) : 1;

    bool layout_matches = (nslots_active == want_nslots) &&
                          (static_cast<int>(slots.size()) == want_nslots);
    if (layout_matches) {
      for (int s = 0; s < want_nslots; ++s) {
        const int need_maxfct = keep_factors ? ((nfreq - 1 - s) / want_nslots + 1) : 1;
        if (slots[static_cast<size_t>(s)].maxfct < need_maxfct) {
          layout_matches = false;
          break;
        }
      }
    }
    if (layout_matches) return;

    release();
    nslots_active = want_nslots;
    slots.resize(static_cast<size_t>(want_nslots));
    for (int s = 0; s < want_nslots; ++s) {
      const int need_maxfct = keep_factors ? ((nfreq - 1 - s) / want_nslots + 1) : 1;
      slots[static_cast<size_t>(s)].maxfct = need_maxfct;
    }
  }

  int slot_idx(int f) const {
    return (nslots_active > 1) ? (f % nslots_active) : 0;
  }

  PardisoSlot& slot_for(int f) {
    return slots[static_cast<size_t>(slot_idx(f))];
  }

  const PardisoSlot& slot_for(int f) const {
    return slots[static_cast<size_t>(slot_idx(f))];
  }

  int mnum_for(int f, bool keep_factors) const {
    if (!keep_factors) return 1;
    return (nslots_active > 1) ? ((f / nslots_active) + 1) : (f + 1);
  }

  void release() {
    for (auto& s : slots) s.release(n, ia.data(), ja.data());
    slots.clear();
    nslots_active = 0;
  }
};

}  // namespace psmt2d

#endif  // PSMT2D_PARDISO_HANDLE_HPP
