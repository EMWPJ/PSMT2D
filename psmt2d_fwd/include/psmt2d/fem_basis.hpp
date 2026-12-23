// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#ifndef PSMT2D_FEM_BASIS_HPP
#define PSMT2D_FEM_BASIS_HPP

#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>

namespace psmt2d {

using Complex = std::complex<double>;
using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4.0 * kPi * 1e-7;
inline const Complex& imag_unit() {
  static const Complex i(0.0, 1.0);
  return i;
}

// Undirected mesh edge key with canonical vertex ordering (a < b).
struct EdgeKey {
  int a = 0;
  int b = 0;
  bool operator<(const EdgeKey& o) const {
    return a < o.a || (a == o.a && b < o.b);
  }
};

inline EdgeKey make_edge(int u, int v) {
  return u < v ? EdgeKey{u, v} : EdgeKey{v, u};
}

// Dense row-major product C = A * B (or C += A * B) via Eigen::Map.
inline void eigen_gemm(int M, int N, int K,
                       const double* A, const double* B, double* C,
                       bool add_to_c = false) {
  Eigen::Map<RowMatrix> Cmap(C, M, N);
  Eigen::Map<const RowMatrix> Amap(A, M, K);
  Eigen::Map<const RowMatrix> Bmap(B, K, N);
  if (add_to_c) Cmap.noalias() += Amap * Bmap;
  else          Cmap.noalias() = Amap * Bmap;
}

// Read an entire file into a raw byte buffer for fast unchanged-mesh checks.
inline bool read_file_bytes(const std::string& path, std::string& out) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  if (std::fseek(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    return false;
  }
  const long sz = std::ftell(fp);
  if (sz < 0) {
    std::fclose(fp);
    return false;
  }
  std::rewind(fp);
  out.resize(static_cast<size_t>(sz));
  const size_t nread = sz > 0 ? std::fread(&out[0], 1, static_cast<size_t>(sz), fp) : 0;
  std::fclose(fp);
  return nread == static_cast<size_t>(sz);
}

// Quadratic Lagrange (P2) shape functions and barycentric derivatives on a triangle.
// Node order: 3 vertices (0..2), 3 opposite-edge midpoints (3..5).
inline void p2_shape(const double L[3], double N[6], double dN[6][3]) {
  N[0] = L[0] * (2.0 * L[0] - 1.0);
  N[1] = L[1] * (2.0 * L[1] - 1.0);
  N[2] = L[2] * (2.0 * L[2] - 1.0);
  N[3] = 4.0 * L[1] * L[2];
  N[4] = 4.0 * L[2] * L[0];
  N[5] = 4.0 * L[0] * L[1];
  for (int i = 0; i < 6; ++i) dN[i][0] = dN[i][1] = dN[i][2] = 0.0;
  dN[0][0] = 4.0 * L[0] - 1.0;
  dN[1][1] = 4.0 * L[1] - 1.0;
  dN[2][2] = 4.0 * L[2] - 1.0;
  dN[3][1] = 4.0 * L[2];
  dN[3][2] = 4.0 * L[1];
  dN[4][2] = 4.0 * L[0];
  dN[4][0] = 4.0 * L[2];
  dN[5][0] = 4.0 * L[1];
  dN[5][1] = 4.0 * L[0];
}

// 1D Silvester-Lagrange factor of degree m (0 <= m <= 4) for quartic triangle basis.
inline void lagrange4_1d(int m, double L, double& val, double& dval) {
  if (m == 0) {
    val = 1.0;
    dval = 0.0;
    return;
  }
  double f[4], denom = 1.0;
  for (int r = 0; r < m; ++r) {
    f[r] = 4.0 * L - static_cast<double>(r);
    denom *= static_cast<double>(m - r);
  }
  val = 1.0;
  for (int r = 0; r < m; ++r) val *= f[r];
  val /= denom;
  dval = 0.0;
  for (int k = 0; k < m; ++k) {
    double prod = 4.0;
    for (int r = 0; r < m; ++r) {
      if (r != k) prod *= f[r];
    }
    dval += prod;
  }
  dval /= denom;
}

// Barycentric lattice indices (i, j, l) with i + j + l = 4 for the 15 P4 nodes:
// 3 vertices, 9 edge-interior nodes (3 per edge), and 3 interior bubble nodes.
static constexpr int kP4Lattice[15][3] = {
    {4, 0, 0}, {0, 4, 0}, {0, 0, 4},
    {0, 3, 1}, {0, 2, 2}, {0, 1, 3},
    {1, 0, 3}, {2, 0, 2}, {3, 0, 1},
    {3, 1, 0}, {2, 2, 0}, {1, 3, 0},
    {2, 1, 1}, {1, 2, 1}, {1, 1, 2}
};

// Quartic Lagrange (P4) shape functions and barycentric derivatives on a triangle.
inline void p4_shape(const double L[3], double N[15], double dN[15][3]) {
  double phi[3][5], dphi[3][5];
  for (int d = 0; d < 3; ++d) {
    for (int m = 0; m <= 4; ++m) lagrange4_1d(m, L[d], phi[d][m], dphi[d][m]);
  }
  for (int k = 0; k < 15; ++k) {
    const int i = kP4Lattice[k][0];
    const int j = kP4Lattice[k][1];
    const int l = kP4Lattice[k][2];
    N[k] = phi[0][i] * phi[1][j] * phi[2][l];
    dN[k][0] = dphi[0][i] * phi[1][j] * phi[2][l];
    dN[k][1] = phi[0][i] * dphi[1][j] * phi[2][l];
    dN[k][2] = phi[0][i] * phi[1][j] * dphi[2][l];
  }
}

// Analytic 1D homogeneous half-space Dirichlet field for lateral/top/bottom boundaries.
// z > d is earth (exponential decay); z <= d is air (linear ramp in TE, constant 1 in TM).
inline Complex halfspace_1d(double z, double d, double sig, double omega, bool is_te) {
  const Complex k = std::sqrt(-imag_unit() * omega * kMu0 * sig);
  if (z > d) return std::exp(-k * (z - d));
  if (is_te) return Complex(1.0, 0.0) + k * (d - z);
  return Complex(1.0, 0.0);
}

}  // namespace psmt2d

#endif  // PSMT2D_FEM_BASIS_HPP
