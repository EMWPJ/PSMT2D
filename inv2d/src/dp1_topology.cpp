// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/dp1.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace inv2d {

bool dp1_flatten(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                 std::vector<double>& out) {
  out = m;
  if (!(jump_s > 0.0) || mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return false;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(m.size()) != 3 * ntri || m_ref.size() != m.size()) return false;
  std::vector<double> mean(static_cast<size_t>(ntri), 0.0), ref(static_cast<size_t>(ntri), 0.0),
      area(static_cast<size_t>(ntri), 0.0);
  std::vector<char> hot(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= nnode) return false;
    const double twice = (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) -
                         (mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[0])]);
    area[static_cast<size_t>(t)] = 0.5 * std::abs(twice);
    for (int k = 0; k < 3; ++k) {
      mean[static_cast<size_t>(t)] += m[static_cast<size_t>(3 * t + k)];
      ref[static_cast<size_t>(t)] += m_ref[static_cast<size_t>(3 * t + k)];
    }
    mean[static_cast<size_t>(t)] /= 3.0;
    ref[static_cast<size_t>(t)] /= 3.0;
    if (area[static_cast<size_t>(t)] > 0.0 && std::abs(mean[static_cast<size_t>(t)] - ref[static_cast<size_t>(t)]) >= 1.0)
      hot[static_cast<size_t>(t)] = 1;
  }
  std::vector<int> parent(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) parent[static_cast<size_t>(t)] = t;
  auto find = [&](int t) {
    int p = t;
    while (parent[static_cast<size_t>(p)] != p) p = parent[static_cast<size_t>(p)];
    while (t != p) {
      const int next = parent[static_cast<size_t>(t)];
      parent[static_cast<size_t>(t)] = p;
      t = next;
    }
    return p;
  };
  std::map<std::pair<int, int>, int> open_edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      if (!hot[static_cast<size_t>(t)] || !hot[static_cast<size_t>(other)]) continue;
      if (std::abs(mean[static_cast<size_t>(t)] - mean[static_cast<size_t>(other)]) > 1.0) continue;
      const int a = find(t);
      const int b = find(other);
      if (a != b) parent[static_cast<size_t>(a)] = b;
    }
  }
  std::map<int, std::vector<int>> group;
  for (int t = 0; t < ntri; ++t) {
    if (!hot[static_cast<size_t>(t)]) continue;
    group[find(t)].push_back(t);
  }
  bool changed = false;
  for (std::map<int, std::vector<int>>::const_iterator it = group.begin(); it != group.end(); ++it) {
    const std::vector<int>& members = it->second;
    if (members.size() < 2) continue;
    double lo = mean[static_cast<size_t>(members[0])];
    double hi = lo;
    double wsum = 0, msum = 0;
    for (size_t i = 0; i < members.size(); ++i) {
      const double mu = mean[static_cast<size_t>(members[i])];
      lo = std::min(lo, mu);
      hi = std::max(hi, mu);
      const double w = area[static_cast<size_t>(members[i])];
      wsum += w;
      msum += w * mu;
    }
    if (!(hi - lo > jump_s) || !(wsum > 0.0)) continue;
    const double value = msum / wsum;
    for (size_t i = 0; i < members.size(); ++i) {
      for (int k = 0; k < 3; ++k) out[static_cast<size_t>(3 * members[i] + k)] = value;
    }
    changed = true;
  }
  return changed;
}

bool dp1_depth_below_ground(const ForwardMesh& mesh, std::vector<double>& depth, std::string& error) {
  depth.clear();
  error.clear();
  if (mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0 || mesh.attr.size() != mesh.tri.size() / 3) {
    error = "incomplete mesh file";
    return false;
  }
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  std::map<std::pair<int, int>, std::pair<int, int>> edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va < 0 || vb < 0 || va >= nnode || vb >= nnode || va == vb) {
        error = "triangle vertex index out of bounds";
        return false;
      }
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, std::pair<int, int>>::iterator it = edge.find(key);
      if (it == edge.end()) edge.insert(std::make_pair(key, std::make_pair(t, -1)));
      else if (it->second.second < 0) it->second.second = t;
    }
  }
  std::vector<char> on_ground(static_cast<size_t>(nnode), 0);
  for (std::map<std::pair<int, int>, std::pair<int, int>>::const_iterator it = edge.begin(); it != edge.end(); ++it) {
    if (it->second.second < 0) continue;
    const bool air_a = mesh.attr[static_cast<size_t>(it->second.first)] < 0;
    const bool air_b = mesh.attr[static_cast<size_t>(it->second.second)] < 0;
    if (air_a == air_b) continue;
    on_ground[static_cast<size_t>(it->first.first)] = 1;
    on_ground[static_cast<size_t>(it->first.second)] = 1;
  }
  std::vector<std::pair<double, double>> raw;
  for (int i = 0; i < nnode; ++i) {
    if (!on_ground[static_cast<size_t>(i)]) continue;
    raw.push_back(std::make_pair(mesh.y[static_cast<size_t>(i)], mesh.z[static_cast<size_t>(i)]));
  }
  std::sort(raw.begin(), raw.end());
  std::vector<double> ys, zs;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (!ys.empty() && std::abs(raw[i].first - ys.back()) <= 1.0e-3) {
      zs.back() = std::min(zs.back(), raw[i].second);
      continue;
    }
    ys.push_back(raw[i].first);
    zs.push_back(raw[i].second);
  }
  if (ys.size() < 2) {
    error = "mesh contains no surface interface";
    return false;
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    double cy = 0, cz = 0;
    for (int k = 0; k < 3; ++k) {
      cy += mesh.y[static_cast<size_t>(id[k])];
      cz += mesh.z[static_cast<size_t>(id[k])];
    }
    cy /= 3.0;
    cz /= 3.0;
    double gz = zs.front();
    if (cy >= ys.back()) gz = zs.back();
    else if (cy > ys.front()) {
      const std::vector<double>::iterator hi = std::upper_bound(ys.begin(), ys.end(), cy);
      const int b = static_cast<int>(hi - ys.begin());
      const int a = b - 1;
      const double span = ys[static_cast<size_t>(b)] - ys[static_cast<size_t>(a)];
      const double w = span > 0.0 ? (cy - ys[static_cast<size_t>(a)]) / span : 0.0;
      gz = zs[static_cast<size_t>(a)] + w * (zs[static_cast<size_t>(b)] - zs[static_cast<size_t>(a)]);
    }
    depth.push_back(cz - gz);
  }
  if (depth.empty()) {
    error = "mesh contains no earth triangles";
    return false;
  }
  return true;
}

int dp1_half_peak(const Mesh& mesh, const std::vector<double>& grad, const std::vector<double>& m,
                  const std::vector<double>& prior, double jump_s, double z_min, int sign, std::vector<int>& triangles,
                  const std::vector<double>* below, bool include_offset) {
  triangles.clear();
  if ((sign != 1 && sign != -1) || !(jump_s > 0.0)) return 0;
  if (mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return 0;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(grad.size()) != 3 * ntri || m.size() != grad.size() || prior.size() != m.size()) return 0;
  if (below != nullptr && static_cast<int>(below->size()) != ntri) return 0;
  std::vector<std::vector<int>> nbr(static_cast<size_t>(ntri));
  std::map<std::pair<int, int>, int> open_edge;
  std::vector<double> directed(static_cast<size_t>(ntri), 0.0), depth(static_cast<size_t>(ntri), 0.0);
  std::vector<char> near(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    double gz = 0, gm = 0, gp = 0, gg = 0;
    for (int k = 0; k < 3; ++k) {
      if (id[k] < 0 || id[k] >= nnode) return 0;
      gz += mesh.z[static_cast<size_t>(id[k])];
      gm += m[static_cast<size_t>(3 * t + k)];
      gp += prior[static_cast<size_t>(3 * t + k)];
      gg += grad[static_cast<size_t>(3 * t + k)];
    }
    depth[static_cast<size_t>(t)] = below != nullptr ? (*below)[static_cast<size_t>(t)] : gz / 3.0;
    near[static_cast<size_t>(t)] = std::abs(gm / 3.0 - gp / 3.0) <= jump_s ? 1 : 0;
    directed[static_cast<size_t>(t)] = static_cast<double>(sign) * gg / 3.0;
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      nbr[static_cast<size_t>(t)].push_back(other);
      nbr[static_cast<size_t>(other)].push_back(t);
    }
  }
  double peak = 0;
  bool have = false;
  for (int t = 0; t < ntri; ++t) {
    if (!(include_offset || near[static_cast<size_t>(t)]) || !(depth[static_cast<size_t>(t)] > z_min)) continue;
    if (directed[static_cast<size_t>(t)] > peak) {
      peak = directed[static_cast<size_t>(t)];
      have = true;
    }
  }
  if (!have || !(peak > 0.0)) return 0;
  const double floor = 0.5 * peak;
  std::vector<char> mask(static_cast<size_t>(ntri), 0), seen(static_cast<size_t>(ntri), 0);
  for (int t = 0; t < ntri; ++t)
    mask[static_cast<size_t>(t)] = (include_offset || near[static_cast<size_t>(t)]) &&
                                   depth[static_cast<size_t>(t)] > z_min && directed[static_cast<size_t>(t)] > floor;
  std::vector<int> best;
  for (int seed = 0; seed < ntri; ++seed) {
    if (!mask[static_cast<size_t>(seed)] || seen[static_cast<size_t>(seed)]) continue;
    std::vector<int> comp;
    std::vector<int> queue(1, seed);
    seen[static_cast<size_t>(seed)] = 1;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int t = queue[q];
      comp.push_back(t);
      const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
      for (size_t i = 0; i < nb.size(); ++i) {
        const int other = nb[i];
        if (!mask[static_cast<size_t>(other)] || seen[static_cast<size_t>(other)]) continue;
        seen[static_cast<size_t>(other)] = 1;
        queue.push_back(other);
      }
    }
    if (comp.size() > best.size()) best.swap(comp);
  }
  triangles.swap(best);
  return static_cast<int>(triangles.size());
}

int dp1_components(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref, double jump_s,
                   std::vector<Dp1Component>& out) {
  out.clear();
  if (!(jump_s > 0.0) || mesh.y.size() != mesh.z.size() || mesh.tri.size() % 3 != 0) return 0;
  const int nnode = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.tri.size() / 3);
  if (static_cast<int>(m.size()) != 3 * ntri || m_ref.size() != m.size()) return 0;
  std::vector<double> mean(static_cast<size_t>(ntri), 0.0), ref(static_cast<size_t>(ntri), 0.0),
      area(static_cast<size_t>(ntri), 0.0), dev(static_cast<size_t>(ntri), 0.0);
  std::vector<std::vector<int>> nbr(static_cast<size_t>(ntri));
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    for (int k = 0; k < 3; ++k)
      if (id[k] < 0 || id[k] >= nnode) return 0;
    const double twice = (mesh.y[static_cast<size_t>(id[1])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[2])] - mesh.z[static_cast<size_t>(id[0])]) -
                         (mesh.y[static_cast<size_t>(id[2])] - mesh.y[static_cast<size_t>(id[0])]) *
                             (mesh.z[static_cast<size_t>(id[1])] - mesh.z[static_cast<size_t>(id[0])]);
    area[static_cast<size_t>(t)] = 0.5 * std::abs(twice);
    for (int k = 0; k < 3; ++k) {
      mean[static_cast<size_t>(t)] += m[static_cast<size_t>(3 * t + k)];
      ref[static_cast<size_t>(t)] += m_ref[static_cast<size_t>(3 * t + k)];
    }
    mean[static_cast<size_t>(t)] /= 3.0;
    ref[static_cast<size_t>(t)] /= 3.0;
    dev[static_cast<size_t>(t)] = mean[static_cast<size_t>(t)] - ref[static_cast<size_t>(t)];
  }
  std::map<std::pair<int, int>, int> open_edge;
  for (int t = 0; t < ntri; ++t) {
    const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                       mesh.tri[static_cast<size_t>(3 * t + 2)]};
    const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
    for (int e = 0; e < 3; ++e) {
      int va = id[opp[e][0]];
      int vb = id[opp[e][1]];
      if (va == vb) continue;
      if (va > vb) std::swap(va, vb);
      const std::pair<int, int> key(va, vb);
      std::map<std::pair<int, int>, int>::iterator it = open_edge.find(key);
      if (it == open_edge.end()) {
        open_edge.insert(std::make_pair(key, t));
        continue;
      }
      const int other = it->second;
      open_edge.erase(it);
      nbr[static_cast<size_t>(t)].push_back(other);
      nbr[static_cast<size_t>(other)].push_back(t);
    }
  }
  std::vector<int> peaks;
  for (int t = 0; t < ntri; ++t) {
    if (!(area[static_cast<size_t>(t)] > 0.0) || !(std::abs(dev[static_cast<size_t>(t)]) > jump_s)) continue;
    bool higher = false;
    const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
    for (size_t i = 0; i < nb.size(); ++i) {
      if (std::abs(dev[static_cast<size_t>(nb[i])]) > std::abs(dev[static_cast<size_t>(t)]) + jump_s) higher = true;
    }
    if (!higher) peaks.push_back(t);
  }
  std::sort(peaks.begin(), peaks.end(), [&](int a, int b) {
    return std::abs(dev[static_cast<size_t>(a)]) > std::abs(dev[static_cast<size_t>(b)]);
  });
  std::vector<char> claimed(static_cast<size_t>(ntri), 0);
  for (size_t p = 0; p < peaks.size(); ++p) {
    const int seed = peaks[p];
    if (claimed[static_cast<size_t>(seed)]) continue;
    const double peak_m = mean[static_cast<size_t>(seed)];
    Dp1Component g;
    std::vector<int> queue(1, seed);
    claimed[static_cast<size_t>(seed)] = 1;
    for (size_t q = 0; q < queue.size(); ++q) {
      const int t = queue[q];
      g.triangles.push_back(t);
      g.area += area[static_cast<size_t>(t)];
      g.mean += area[static_cast<size_t>(t)] * mean[static_cast<size_t>(t)];
      g.ref += area[static_cast<size_t>(t)] * ref[static_cast<size_t>(t)];
      const std::vector<int>& nb = nbr[static_cast<size_t>(t)];
      for (size_t i = 0; i < nb.size(); ++i) {
        const int other = nb[i];
        if (claimed[static_cast<size_t>(other)]) continue;
        if (!(std::abs(dev[static_cast<size_t>(other)]) > jump_s)) continue;
        const double dist_peak = std::abs(mean[static_cast<size_t>(other)] - peak_m);
        const double dist_ref = std::abs(dev[static_cast<size_t>(other)]);
        if (!(dist_peak < dist_ref)) continue;
        claimed[static_cast<size_t>(other)] = 1;
        queue.push_back(other);
      }
    }
    if (!(g.area > 0.0)) continue;
    g.mean /= g.area;
    g.ref /= g.area;
    out.push_back(g);
  }
  std::sort(out.begin(), out.end(), [](const Dp1Component& a, const Dp1Component& b) {
    return std::abs(a.mean - a.ref) > std::abs(b.mean - b.ref);
  });
  if (out.size() > 6) out.resize(6);
  return static_cast<int>(out.size());
}

void dp1_bound_map(double m, double lo, double hi, double& used, double& penalty, double& dpenalty) {
  if (m < lo) {
    const double gap = lo - m;
    used = lo;
    penalty = gap * gap;
    dpenalty = -2.0 * gap;
    return;
  }
  if (m > hi) {
    const double gap = m - hi;
    used = hi;
    penalty = gap * gap;
    dpenalty = 2.0 * gap;
    return;
  }
  used = m;
  penalty = 0.0;
  dpenalty = 0.0;
}

}  // namespace inv2d
