// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Mesh/material packet preparation and cached disk serialization for psmt2d_fwd.

#include "inv2d/forward_internal.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/piecewise.hpp"
#include <dlfcn.h>
#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace fwd_internal {

struct WrittenGeomCache {
  bool hp3 = false;
  bool cut = false;
  bool has_ps_ctrl = false;
  bool has_q1 = false;
  int nquad_written = 0;
  int n2 = 0;
  int n4 = 0;
  std::string model_hash;
  std::vector<double> y, z, yr, zr;
  std::vector<int> tri, attr, station, req_orders, actual_orders;
};
std::map<std::string, WrittenGeomCache>& geom_file_cache() {
  static std::map<std::string, WrittenGeomCache> cache;
  return cache;
}

int prepare_forward_packet(const ForwardMesh& mesh, const std::vector<double>& freqs,
                           const ForwardRequest& request, const std::vector<int>* cell_quad,
                           const std::vector<int>* cell_vertex,
                           const RectCellQuadrature* cached_cut,
                           const std::vector<int>* cached_orders,
                           const std::vector<Q1Stencil>* q1_quad,
                           const std::vector<Q1Stencil>* q1_vertex,
                           const PSControlCache* ps_cache, SigmaMap* retained_material,
                           ForwardPacketInfo& pkt, std::string& error,
                           bool skip_material_disk_io) {
  if(!valid_element_orders(mesh,request,error)||!q1_preflight(mesh,freqs,request,error)||!ps_control_preflight(mesh,freqs,request,error))return 1;
  PSControlCache local_ps;
  if(request.ps_control_model){if(!ps_cache){if(!prepare_ps_cache(mesh,*request.ps_control_model,local_ps,error))return 1;ps_cache=&local_ps;}if(!valid_ps_samples(*request.ps_control_model,*ps_cache,error))return 1;}
  std::vector<int> actual_orders;
  const bool cut=request.cell_cut_quadrature;
  if(cut && (!request.cell_model || request.forward_discretization!="hp3")){error="cut quadrature requires HP3 RectCells";return 1;}
  std::unique_ptr<RectCellQuadrature> local_cut;
  if(cut){
    // Reject malformed raw requests before advancing the retained-bank epoch.
    // The geometry packet deliberately does not validate mesh.rho: it is a
    // geometry-only API, so the forward wrapper owns the complete mesh contract.
    if(mesh.y.empty() || mesh.attr.empty() || mesh.y.size()!=mesh.z.size() || mesh.y.size()!=mesh.rho.size() || mesh.tri.size()%3 || mesh.attr.size()!=mesh.tri.size()/3 || mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max()) || mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max())){error="invalid cut mesh array dimensions";return 1;}
    for(size_t v=0;v<mesh.y.size();++v)if(!std::isfinite(mesh.y[v])||!std::isfinite(mesh.z[v])){error="invalid cut mesh coordinates";return 1;}
    for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut triangle index";return 1;}
    for(size_t t=0;t<mesh.attr.size();++t){
      const int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
      const long double by=static_cast<long double>(mesh.y[b])-mesh.y[a],bz=static_cast<long double>(mesh.z[b])-mesh.z[a],cy=static_cast<long double>(mesh.y[c])-mesh.y[a],cz=static_cast<long double>(mesh.z[c])-mesh.z[a];
      const long double area=by*cz-bz*cy;if(!std::isfinite(area)||area==0){error="invalid cut triangle area";return 1;}
    }
    if(freqs.empty() || mesh.station.empty() || !std::isfinite(request.side_sigma) || !(request.side_sigma>0) || !std::isfinite(request.side_depth_left) || !std::isfinite(request.side_depth_right)){error="invalid cut forward frequencies/stations/boundary";return 1;}
    for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid cut frequency";return 1;}
    for(double rho:mesh.rho)if(!std::isfinite(rho)||!(rho>0)){error="invalid cut mesh resistivity";return 1;}
    for(int v:mesh.station){
      if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut station";return 1;}
      bool earth=false;for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0&&3*t+2<mesh.tri.size())for(int j=0;j<3;++j)earth=earth||mesh.tri[3*t+j]==v;
      if(!earth){error="cut station has no underground support";return 1;}
    }
    if(request.geometric_sigma||request.dp1_log10||request.element_log10||request.nlevel||request.lattice_grid){error="unsupported cut material request";return 1;}
    actual_orders=cached_orders?*cached_orders:(request.element_orders.empty()?fixed_hp3_cut_orders(mesh):request.element_orders);
    if(actual_orders.size()!=mesh.attr.size() || (!request.element_orders.empty()&&actual_orders!=request.element_orders)){error="cut cached orders do not match request";return 1;}
    try {if(!cached_cut){local_cut.reset(new RectCellQuadrature(build_rect_cell_quadrature(mesh,*request.cell_model,actual_orders)));cached_cut=local_cut.get();}}
    catch(const std::exception& ex){error=ex.what();return 1;}
    if(cached_cut->total_points()>static_cast<size_t>(std::numeric_limits<int>::max())){error="cut quadrature exceeds native integer capacity";return 1;}
    // Capability preflight must not switch the global module: switching closes
    // the current retained bank even when the new request is rejected.
    void* check=dlopen(request.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!check){error="cannot inspect HP3 SIGQ3 library";return 1;}
    typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(check,"mt2d_hp3_adjoint_version"));
    const bool supported=cap&&cap()==2;dlclose(check);
    if(!supported){error="HP3 SIGQ3 capability unavailable";return 1;}
  }
  if(!request.cell_model)++mt2d_wrapper_epoch;
  const bool hp3=request.forward_discretization=="hp3";
  if(request.forward_discretization!="p2" && !hp3){error="forward_discretization must be p2 or hp3";return 1;}
  if(hp3 && (request.geometric_sigma || request.dp1_log10 || request.element_log10 || request.nlevel || request.lattice_grid)){
    error="hp3 supports nodal PS material only";return 1;
  }
  if(request.cell_model){
    if(!hp3){error="rectangular-cell material requires hp3";return 1;}
    try{request.cell_model->validate();}catch(const std::exception&ex){error=ex.what();return 1;}
    for(double m:request.cell_model->log10_rho)if(!cell_material_representable(m)){
      error="invalid rectangular-cell conductivity";return 1;
    }
    if(!cell_material_representable(request.cell_model->background_log10)){error="unrepresentable rectangular-cell background material";return 1;}
    ++mt2d_wrapper_epoch;
  }
  const auto cell_value=[&](int k){const auto&c=*request.cell_model;return k<0?c.background_log10:c.log10_rho[k];};
  const auto cell_log=[&](double y,double z){return cell_value(request.cell_model->cell_at(y,z));};
  const int nq=hp3?100:25;
  const double material_air=hp3?1e-12:kAir;
  error.clear();
  if (freqs.empty()) {
    error = "no frequencies provided";
    return 1;
  }
  if (mesh.y.size() != mesh.z.size() || mesh.y.size() != mesh.rho.size() || mesh.tri.size() % 3 != 0 ||
      mesh.attr.size() != mesh.tri.size() / 3) {
    error = "mesh size mismatch";
    return 1;
  }
  const int n = static_cast<int>(mesh.y.size());
  const int ntri = static_cast<int>(mesh.attr.size());
  int n_earth = 0;
  for (int t = 0; t < ntri; ++t)
    if (mesh.attr[static_cast<size_t>(t)] >= 0) ++n_earth;
  if (request.dp1_log10 != nullptr) {
    if (request.geometric_sigma) {
      error = "DP1 does not support cut-cell meshes";
      return 1;
    }
    if (request.element_log10 != nullptr || request.nlevel > 0) {
      error = "DP1 cannot be combined with other conductivity modes";
      return 1;
    }
    if (request.dp1_n != 3 * n_earth) {
      error = "DP1 unknown count mismatch";
      return 1;
    }
    for (int i = 0; i < request.dp1_n; ++i) {
      if (!std::isfinite(request.dp1_log10[i])) {
        error = "DP1 coefficient is non-finite";
        return 1;
      }
    }
  }
  int nquad_written = cut?static_cast<int>(cached_cut->total_points()):ntri*nq;
  const std::string mesh_hash=cut?cut_mesh_hash(mesh):"",model_hash=cut?cut_model_hash(*request.cell_model):"";
  const std::string work = absolute_path(request.work_dir);
  const std::string base = work + "/mesh";
  auto& gcache_map = geom_file_cache();
  auto gcache_it = gcache_map.find(work);
  const bool has_ps_ctrl = (request.ps_control_model != nullptr);
  const bool has_q1 = (request.q1_model != nullptr);
  const bool geom_files_hit =
      !request.geometric_sigma &&
      gcache_it != gcache_map.end() &&
      gcache_it->second.hp3 == hp3 &&
      gcache_it->second.cut == cut &&
      gcache_it->second.has_ps_ctrl == has_ps_ctrl &&
      gcache_it->second.has_q1 == has_q1 &&
      gcache_it->second.nquad_written == nquad_written &&
      gcache_it->second.model_hash == model_hash &&
      gcache_it->second.y == mesh.y &&
      gcache_it->second.z == mesh.z &&
      gcache_it->second.tri == mesh.tri &&
      gcache_it->second.attr == mesh.attr &&
      gcache_it->second.station == mesh.station &&
      gcache_it->second.req_orders == request.element_orders &&
      access((base + ".node").c_str(), F_OK) == 0 &&
      access((base + ".ele").c_str(), F_OK) == 0 &&
      access((base + ".neigh").c_str(), F_OK) == 0 &&
      access((base + ".edge").c_str(), F_OK) == 0 &&
      (!hp3 || (access((base + ".orders").c_str(), F_OK) == 0 &&
                access((base + ".hp3_selection").c_str(), F_OK) == 0 &&
                access((base + ".sigma_quad.rule.json").c_str(), F_OK) == 0));
  std::vector<double> yr, zr;
  if (geom_files_hit) {
    yr = gcache_it->second.yr;
    zr = gcache_it->second.zr;
    for (int i = 0; i < n; ++i) {
      if (!(mesh.rho[static_cast<size_t>(i)] > 0.0)) {
        error = "resistivity must be positive";
        return 1;
      }
    }
  } else {
    yr.resize(static_cast<size_t>(n));
    zr.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      yr[static_cast<size_t>(i)] = std::strtod(sci(mesh.y[static_cast<size_t>(i)], hp3).c_str(), nullptr);
      zr[static_cast<size_t>(i)] = std::strtod(sci(mesh.z[static_cast<size_t>(i)], hp3).c_str(), nullptr);
      if (!(mesh.rho[static_cast<size_t>(i)] > 0.0)) {
        error = "resistivity must be positive";
        return 1;
      }
    }
  }
  std::vector<int> used(static_cast<size_t>(n), 0), remap(static_cast<size_t>(n), -1);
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
    if (used[static_cast<size_t>(i)]) remap[static_cast<size_t>(i)] = ne++;
  Mesh earth;
  std::vector<double> m(static_cast<size_t>(ne));
  earth.y.resize(static_cast<size_t>(ne));
  earth.z.resize(static_cast<size_t>(ne));
  for (int i = 0; i < n; ++i) {
    const int r = remap[static_cast<size_t>(i)];
    if (r < 0) continue;
    earth.y[static_cast<size_t>(r)] = yr[static_cast<size_t>(i)];
    earth.z[static_cast<size_t>(r)] = zr[static_cast<size_t>(i)];
    m[static_cast<size_t>(r)] = std::log10(mesh.rho[static_cast<size_t>(i)]);
  }
  for (int t = 0; t < ntri; ++t) {
    if (mesh.attr[static_cast<size_t>(t)] < 0) continue;
    for (int k = 0; k < 3; ++k) earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[static_cast<size_t>(3 * t + k)])]);
  }
  std::vector<double> gy, gz;
  std::unique_ptr<Field> field;
  if (!request.ps_control_model && !request.cell_model && !request.q1_model && !request.geometric_sigma && request.dp1_log10 == nullptr) {
    vertex_gradients(earth, m, gy, gz);
    field.reset(new Field(earth, m, gy, gz));
  }
  int cached_n2 = 0, cached_n4 = 0;
  {
    std::vector<int> neigh;
    if (!geom_files_hit) {
      std::ofstream node(base + ".node");
      node << n << " 2 0 1\n";
      std::vector<unsigned char> is_stat(static_cast<size_t>(n), 0);
      for (size_t s = 0; s < mesh.station.size(); ++s)
        if (mesh.station[s] >= 0 && mesh.station[s] < n) is_stat[static_cast<size_t>(mesh.station[s])] = 1;
      for (int i = 0; i < n; ++i) {
        const int marker = is_stat[static_cast<size_t>(i)] ? 99 : 0;
        node << i << " " << sci(yr[static_cast<size_t>(i)], hp3) << " " << sci(zr[static_cast<size_t>(i)], hp3) << " " << marker
             << "\n";
      }
      std::ofstream ele(base + ".ele");
      ele << ntri << " 3 1\n";
      for (int t = 0; t < ntri; ++t) {
        ele << t << " " << mesh.tri[static_cast<size_t>(3 * t)] << " " << mesh.tri[static_cast<size_t>(3 * t + 1)] << " "
            << mesh.tri[static_cast<size_t>(3 * t + 2)] << " " << mesh.attr[static_cast<size_t>(t)] << "\n";
      }
      std::map<std::pair<int, int>, std::vector<int>> edge_slot;
      neigh.assign(static_cast<size_t>(ntri * 3), -1);
      for (int t = 0; t < ntri; ++t) {
        const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                           mesh.tri[static_cast<size_t>(3 * t + 2)]};
        const int opp[3][2] = {{1, 2}, {2, 0}, {0, 1}};
        for (int e = 0; e < 3; ++e) {
          int a = id[opp[e][0]];
          int b = id[opp[e][1]];
          if (a > b) std::swap(a, b);
          edge_slot[std::make_pair(a, b)].push_back(t * 3 + e);
        }
      }
      std::ofstream nei(base + ".neigh");
      nei << ntri << " 3\n";
      std::ofstream edge(base + ".edge");
      edge << edge_slot.size() << " 1\n";
      int eid = 0;
      for (std::map<std::pair<int, int>, std::vector<int>>::const_iterator it = edge_slot.begin();
           it != edge_slot.end(); ++it) {
        const int mark = it->second.size() == 1 ? 1 : 0;
        edge << eid++ << " " << it->first.first << " " << it->first.second << " " << mark << "\n";
        if (it->second.size() == 2) {
          const int s0 = it->second[0];
          const int s1 = it->second[1];
          neigh[static_cast<size_t>(s0)] = s1 / 3;
          neigh[static_cast<size_t>(s1)] = s0 / 3;
        }
      }
      for (int t = 0; t < ntri; ++t) {
        nei << t << " " << neigh[static_cast<size_t>(3 * t)] << " " << neigh[static_cast<size_t>(3 * t + 1)] << " "
            << neigh[static_cast<size_t>(3 * t + 2)] << "\n";
      }
    }
    if(hp3){
      if(mesh.station.empty()){error="hp3 needs stations";return 1;}
      if (!geom_files_hit) {
        std::vector<int> high(ntri,0);
        for(int station:mesh.station){
          if(station<0 || station>=n || remap[station]<0){error="invalid hp3 station";return 1;}
          for(int t=0;t<ntri;++t)for(int j=0;j<3;++j)if(mesh.tri[3*t+j]==station)high[t]=1;
        }
        std::vector<int> counts;
        counts.push_back(std::count(high.begin(),high.end(),1));
        for(int ring=0;ring<2;++ring){auto next=high;for(int t=0;t<ntri;++t)if(high[t])for(int j=0;j<3;++j)if(neigh[3*t+j]>=0)next[neigh[3*t+j]]=1;high.swap(next);counts.push_back(std::count(high.begin(),high.end(),1));}
        if(actual_orders.empty()){actual_orders.resize(ntri);for(int t=0;t<ntri;++t)actual_orders[t]=request.element_orders.empty()?(high[t]?4:2):request.element_orders[t];}
        // One resolved map controls the written basis and the cut integration.
        std::ofstream orders(base+".orders");orders<<ntri<<"\n";for(int order:actual_orders)orders<<order<<"\n";
        std::ofstream selection(base+".hp3_selection");
        if(request.element_orders.empty())selection<<"station-star-plus-two-edge-rings-v1 3 "<<counts[0]<<" "<<counts[1]<<" "<<counts[2]<<"\n";
        else selection<<"research-explicit-orders-v1 "<<order_hash(actual_orders)<<" "<<std::count(actual_orders.begin(),actual_orders.end(),2)<<" "<<std::count(actual_orders.begin(),actual_orders.end(),4)<<"\n";
        for (int ord : actual_orders) { if (ord == 2) ++cached_n2; else if (ord == 4) ++cached_n4; }
      } else {
        actual_orders = gcache_it->second.actual_orders;
        cached_n2 = gcache_it->second.n2;
        cached_n4 = gcache_it->second.n4;
      }
      std::vector<double> station(n,0.);
      for(int id:mesh.station)station[id]=request.ps_control_model?std::pow(10.,-ps_row_value(request.ps_control_model->basis,ps_cache->vparent[id],ps_cache->vw.data()+9*id,request.ps_control_model->log10_rho)):request.q1_model?std::pow(10.,-(q1_vertex?q1_stencil_value((*q1_vertex)[id],request.q1_model->log10_rho,request.q1_model->bg_log10_rho):request.q1_model->value_at(yr[id],zr[id]))):request.cell_model?std::pow(10.,-(cell_vertex?cell_value((*cell_vertex)[id]):cell_log(yr[id],zr[id]))):1./mesh.rho[id];
      if (skip_material_disk_io && !cut && !request.geometric_sigma) {
        pkt.mem_station_sigma = std::move(station);
      } else {
      std::vector<double> edge_sigma(ntri*3,material_air);
      int et=0;
      for(int t=0;t<ntri;++t){
        if(mesh.attr[t]<0)continue;
        double cy=0,cz=0;for(int j=0;j<3;++j){cy+=yr[mesh.tri[3*t+j]]/3.;cz+=zr[mesh.tri[3*t+j]]/3.;}
        for(int j=0;j<3;++j){int u=mesh.tri[3*t+(j+1)%3],v=mesh.tri[3*t+(j+2)%3];double y=.5*(yr[u]+yr[v]),z=.5*(zr[u]+zr[v]);
          double coord_scale=1.;for(int k=0;k<3;++k){int vtx=mesh.tri[3*t+k];coord_scale=std::max(coord_scale,std::max(std::abs(yr[vtx]),std::abs(zr[vtx])));}
          const double eta=std::max(1e-6,64*std::numeric_limits<double>::epsilon()*coord_scale/std::max(1e-300,std::hypot(cy-y,cz-z)));
          if(eta>1e-3){error="hp3 edge material coordinate resolution insufficient";return 1;}
          y+=eta*(cy-y);z+=eta*(cz-z);double mv=0;if(request.ps_control_model)mv=ps_row_value(request.ps_control_model->basis,ps_cache->eparent[3*t+j],ps_cache->ew.data()+9*(3*t+j),request.ps_control_model->log10_rho);else if(request.q1_model)mv=request.q1_model->value_at(y,z);else if(request.cell_model)mv=cell_log(y,z);else if(!field->value_in_triangle(et,y,z,mv)){error="hp3 edge material failed";return 1;}edge_sigma[3*t+j]=std::pow(10.,-mv);}
        ++et;
      }
      std::ofstream acc(base+".accuracy_sigma.bin",std::ios::binary);acc.write("SACC",4);write_u32(acc,2);write_u32(acc,n);write_u32(acc,ntri);acc.write(reinterpret_cast<const char*>(station.data()),station.size()*sizeof(double));acc.write(reinterpret_cast<const char*>(edge_sigma.data()),edge_sigma.size()*sizeof(double));
      }
    }
    const bool direct_mem_mat = skip_material_disk_io && hp3 && !cut && !request.geometric_sigma;
    if(!hp3)std::remove((base+".accuracy_sigma.bin").c_str());
    std::vector<float> sig_e;
    std::ofstream quad;
    if (!direct_mem_mat) {
      sig_e.resize(static_cast<size_t>(ntri));
      quad.open(base + ".sigma_quad.bin", std::ios::binary);
      quad.write("SIGQ", 4);
    }
    std::vector<GeoHit> hits;
    if(cut){
      const auto& p=*cached_cut;const std::uint64_t total=p.total_points();
      std::vector<double>sig(total),xz(2*total);
      for(int t=0;t<ntri;++t){double mean=0;for(std::uint64_t k=p.offsets[t];k<p.offsets[t+1];++k){sig[k]=mesh.attr[t]<0?material_air:std::pow(10.,-cell_value(p.cell[k]));xz[2*k]=p.y[k];xz[2*k+1]=p.z[k];mean+=p.weights[k]*sig[k];}sig_e[t]=static_cast<float>(mean);}
      write_u32(quad,3);write_u32(quad,ntri);write_u32(quad,0);quad.write(reinterpret_cast<const char*>(&total),8);
      quad.write(reinterpret_cast<const char*>(p.offsets.data()),p.offsets.size()*8);quad.write(model_hash.data(),64);quad.write(mesh_hash.data(),64);
      for(const std::vector<double>* a:std::array<const std::vector<double>*,4>{{&p.bary,&p.weights,&sig,&xz}})quad.write(reinterpret_cast<const char*>(a->data()),a->size()*sizeof(double));
      if(!quad){error="cannot write cut SIGQ3 packet";return 1;}
    } else if (request.geometric_sigma) {
      std::vector<std::uint32_t> counts;
      if (collect_geometric(mesh, request, hits, counts, sig_e, error) != 0) return 1;
      nquad_written = static_cast<int>(hits.size());
      std::vector<double> sig(hits.size()), weight(hits.size()), xz(hits.size() * 2);
      for (size_t s = 0; s < hits.size(); ++s) {
        sig[s] = hits[s].sigma;
        weight[s] = hits[s].weight;
        xz[2 * s] = hits[s].y;
        xz[2 * s + 1] = hits[s].z;
      }
      write_u32(quad, 2);
      write_u32(quad, static_cast<std::uint32_t>(ntri));
      write_u32(quad, static_cast<std::uint32_t>(hits.size()));
      for (int t = 0; t < ntri; ++t) write_u32(quad, counts[static_cast<size_t>(t)]);
      quad.write(reinterpret_cast<const char*>(sig.data()), static_cast<std::streamsize>(sig.size() * sizeof(double)));
      quad.write(reinterpret_cast<const char*>(weight.data()),
                 static_cast<std::streamsize>(weight.size() * sizeof(double)));
      quad.write(reinterpret_cast<const char*>(xz.data()), static_cast<std::streamsize>(xz.size() * sizeof(double)));
    } else {
      constexpr double kLn10 = 2.30258509299404568402;
      double bary[300];
      double weights[100];
      if (hp3) {
        for (int q = 0; q < 100; ++q) hp3_rule(q, bary[3 * q], bary[3 * q + 1], bary[3 * q + 2], &weights[q]);
      }
      const bool use_cached_ps =
          !request.ps_control_model && !request.q1_model && !request.cell_model &&
          request.dp1_log10 == nullptr && retained_material != nullptr &&
          !retained_material->ps_quad_w.empty() && retained_material->ps_quad_hp3 == hp3 &&
          retained_material->ps_quad_w.size() ==
              static_cast<size_t>(n_earth) * static_cast<size_t>(nq) * 9 &&
          retained_material->earth.tri.size() == static_cast<size_t>(n_earth) * 3;
      std::vector<double> sig(static_cast<size_t>(ntri) * nq);
      std::vector<double> xz;
      if (!direct_mem_mat) xz.resize(static_cast<size_t>(ntri) * nq * 2);
      int earth_tri = 0;
      for (int t = 0; t < ntri; ++t) {
        const int id[3] = {mesh.tri[static_cast<size_t>(3 * t)], mesh.tri[static_cast<size_t>(3 * t + 1)],
                           mesh.tri[static_cast<size_t>(3 * t + 2)]};
        const double y0 = yr[static_cast<size_t>(id[0])], z0 = zr[static_cast<size_t>(id[0])];
        const double y1 = yr[static_cast<size_t>(id[1])], z1 = zr[static_cast<size_t>(id[1])];
        const double y2 = yr[static_cast<size_t>(id[2])], z2 = zr[static_cast<size_t>(id[2])];
        const bool air = mesh.attr[static_cast<size_t>(t)] < 0;
        const size_t kbase = static_cast<size_t>(t) * static_cast<size_t>(nq);
        if (air) {
          if (direct_mem_mat) {
            std::fill_n(sig.data() + kbase, nq, material_air);
          } else {
            for (int q = 0; q < nq; ++q) {
              double y, z;
              if (hp3) {
                const double* bq = bary + 3 * q;
                y = bq[0] * y0 + bq[1] * y1 + bq[2] * y2;
                z = bq[0] * z0 + bq[1] * z1 + bq[2] * z2;
              } else {
                material_point(y0, z0, y1, z1, y2, z2, q, false, y, z);
              }
              const size_t k = kbase + static_cast<size_t>(q);
              sig[k] = material_air;
              xz[2 * k] = y;
              xz[2 * k + 1] = z;
            }
            sig_e[static_cast<size_t>(t)] = static_cast<float>(material_air);
          }
          continue;
        }
        double acc = 0.0;
        if (use_cached_ps) {
          const int v0 = earth.tri[static_cast<size_t>(3 * earth_tri)];
          const int v1 = earth.tri[static_cast<size_t>(3 * earth_tri + 1)];
          const int v2 = earth.tri[static_cast<size_t>(3 * earth_tri + 2)];
          const double qv0 = m[static_cast<size_t>(v0)], qv1 = m[static_cast<size_t>(v1)],
                       qv2 = m[static_cast<size_t>(v2)];
          const double qv3 = gy[static_cast<size_t>(v0)], qv4 = gz[static_cast<size_t>(v0)];
          const double qv5 = gy[static_cast<size_t>(v1)], qv6 = gz[static_cast<size_t>(v1)];
          const double qv7 = gy[static_cast<size_t>(v2)], qv8 = gz[static_cast<size_t>(v2)];
          const double* w = retained_material->ps_quad_w.data() +
                            static_cast<size_t>(earth_tri) * static_cast<size_t>(nq) * 9;
          if (direct_mem_mat) {
            for (int q = 0; q < nq; ++q, w += 9) {
              const double mv = w[0] * qv0 + w[1] * qv1 + w[2] * qv2 +
                                w[3] * qv3 + w[4] * qv4 + w[5] * qv5 +
                                w[6] * qv6 + w[7] * qv7 + w[8] * qv8;
              sig[kbase + static_cast<size_t>(q)] = std::exp(-kLn10 * mv);
            }
          } else {
            for (int q = 0; q < nq; ++q, w += 9) {
              double y, z;
              if (hp3) {
                const double* bq = bary + 3 * q;
                y = bq[0] * y0 + bq[1] * y1 + bq[2] * y2;
                z = bq[0] * z0 + bq[1] * z1 + bq[2] * z2;
              } else {
                material_point(y0, z0, y1, z1, y2, z2, q, false, y, z);
              }
              const double mv = w[0] * qv0 + w[1] * qv1 + w[2] * qv2 +
                                w[3] * qv3 + w[4] * qv4 + w[5] * qv5 +
                                w[6] * qv6 + w[7] * qv7 + w[8] * qv8;
              const double sigq = std::exp(-kLn10 * mv);
              const size_t k = kbase + static_cast<size_t>(q);
              sig[k] = sigq;
              xz[2 * k] = y;
              xz[2 * k + 1] = z;
              acc += sigq;
            }
          }
        } else {
          for (int q = 0; q < nq; ++q) {
            double y = 0.0, z = 0.0;
            const bool need_yz = !direct_mem_mat ||
                (!request.ps_control_model && !(request.q1_model && q1_quad) &&
                 !(request.cell_model && cell_quad) && request.dp1_log10 == nullptr);
            if (need_yz) {
              if (hp3) {
                const double* bq = bary + 3 * q;
                y = bq[0] * y0 + bq[1] * y1 + bq[2] * y2;
                z = bq[0] * z0 + bq[1] * z1 + bq[2] * z2;
              } else {
                material_point(y0, z0, y1, z1, y2, z2, q, false, y, z);
              }
            }
            double mv = 0;
            if (request.ps_control_model) {
              size_t row = ps_cache->qbase[t] + q;
              mv = ps_row_value(request.ps_control_model->basis, ps_cache->qparent[row],
                                ps_cache->qw.data() + 9 * row, request.ps_control_model->log10_rho);
            } else if (request.q1_model) {
              mv = q1_quad ? q1_stencil_value((*q1_quad)[kbase + static_cast<size_t>(q)],
                                              request.q1_model->log10_rho,
                                              request.q1_model->bg_log10_rho)
                           : request.q1_model->value_at(y, z);
            } else if (request.cell_model) {
              mv = cell_quad ? cell_value((*cell_quad)[kbase + static_cast<size_t>(q)])
                             : cell_log(y, z);
            } else if (request.dp1_log10 != nullptr) {
              double l0 = 0, l1 = 0, l2 = 0;
              dp1_barycentric(q, l0, l1, l2);
              const double* mm = request.dp1_log10 + 3 * earth_tri;
              mv = l0 * mm[0] + l1 * mm[1] + l2 * mm[2];
            } else if (!field->value_in_triangle(earth_tri, y, z, mv) && !field->value_at(y, z, mv)) {
              error = "quadrature point outside interpolation triangle";
              return 1;
            }
            const double sigq = std::exp(-kLn10 * mv);
            const size_t k = kbase + static_cast<size_t>(q);
            sig[k] = sigq;
            if (!direct_mem_mat) {
              xz[2 * k] = y;
              xz[2 * k + 1] = z;
              acc += sigq;
            }
          }
        }
        if (!direct_mem_mat) sig_e[static_cast<size_t>(t)] = static_cast<float>(acc / nq);
        ++earth_tri;
      }
      if (direct_mem_mat) {
        std::copy(bary, bary + 300, pkt.mem_bary.begin());
        std::copy(weights, weights + 100, pkt.mem_qweight.begin());
        if (retained_material) {
          retained_material->sigma_quad = std::move(sig);
          pkt.mem_qsigma_ptr = retained_material->sigma_quad.data();
        } else {
          pkt.mem_qsigma_owned = std::move(sig);
          pkt.mem_qsigma_ptr = pkt.mem_qsigma_owned.data();
        }
        pkt.mem_material_ready = true;
      } else {
        write_u32(quad, hp3 ? 2 : 1);
        write_u32(quad, static_cast<std::uint32_t>(ntri));
        write_u32(quad, nq);
        if (hp3) {
          quad.write(reinterpret_cast<const char*>(bary), 300 * sizeof(double));
          quad.write(reinterpret_cast<const char*>(weights), 100 * sizeof(double));
        }
        quad.write(reinterpret_cast<const char*>(sig.data()), static_cast<std::streamsize>(sig.size() * sizeof(double)));
        quad.write(reinterpret_cast<const char*>(xz.data()), static_cast<std::streamsize>(xz.size() * sizeof(double)));
        if (retained_material) retained_material->sigma_quad = std::move(sig);
      }
    }
    if(hp3){
      if (!geom_files_hit) {
        // Replay contract: this packet supports these per-parent FE orders only.
        // Promoting P2->P4 requires regeneration; editing .orders alone is invalid.
        std::ofstream rule(base+".sigma_quad.rule.json");
        rule<<"{\n  \"schema\": 1,\n  \"operator_policy\": \""<<(request.element_orders.empty()?"fixed-hp3":"research-explicit")<<"\",\n  \"research_override\": "<<(request.element_orders.empty()?"false":"true")<<",\n  \"sigq_version\": "<<(cut?3:2)<<",\n  \"ntri\": "<<ntri<<",\n  \"total_points\": "<<nquad_written<<",\n  \"order_sha256\": \""<<order_hash(actual_orders)<<"\",\n  \"mesh_sha256\": \""<<(cut?mesh_hash:cut_mesh_hash(mesh))<<"\",\n  \"p2_count\": "<<cached_n2<<",\n  \"p4_count\": "<<cached_n4<<",\n  \"orders\": [";
        for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<actual_orders[t];}
        rule<<"],\n  \"model_sha256\": ";if(cut)rule<<"\""<<model_hash<<"\"";else rule<<"null";
        rule<<",\n  \"rule_points_per_subtriangle\": [";for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<(cut?(actual_orders[t]==2?9:25):25);}
        rule<<"],\n  \"exact_polynomial_degree\": [";for(size_t t=0;t<actual_orders.size();++t){if(t)rule<<",";rule<<(cut?2*actual_orders[t]:8);}
        rule<<"]";
        if(request.ps_control_model)rule<<",\n  \"material_parameterization\": \"ps-control-log10\",\n  \"research_material\": true";
        if(request.q1_model)rule<<",\n  \"material_parameterization\": \"rect-q1-log10\",\n  \"research_material\": true";
        rule<<",\n  \"requires_packet_regeneration_on_order_change\": true\n}\n";
        if(!rule){error="cannot write quadrature rule metadata";return 1;}
      }
    }else std::remove((base+".sigma_quad.rule.json").c_str());
    if (!geom_files_hit && !request.geometric_sigma) {
      WrittenGeomCache entry;
      entry.hp3 = hp3;
      entry.cut = cut;
      entry.has_ps_ctrl = has_ps_ctrl;
      entry.has_q1 = has_q1;
      entry.nquad_written = nquad_written;
      entry.n2 = cached_n2;
      entry.n4 = cached_n4;
      entry.model_hash = model_hash;
      entry.y = mesh.y;
      entry.z = mesh.z;
      entry.tri = mesh.tri;
      entry.attr = mesh.attr;
      entry.station = mesh.station;
      entry.req_orders = request.element_orders;
      entry.actual_orders = actual_orders;
      entry.yr = yr;
      entry.zr = zr;
      gcache_map[work] = std::move(entry);
    }
    if (!direct_mem_mat) {
      std::vector<int> dp1_owner, dp1_loc;
      if (request.dp1_log10 != nullptr && !dp1_owners(mesh.tri, mesh.attr, n, dp1_owner, dp1_loc, error)) return 1;
      std::vector<float> sig_v(static_cast<size_t>(n), static_cast<float>(material_air));
      for (int i = 0; i < n; ++i) {
        if (remap[static_cast<size_t>(i)] < 0) continue;
        if(request.ps_control_model){sig_v[i]=static_cast<float>(std::pow(10.,-ps_row_value(request.ps_control_model->basis,ps_cache->vparent[i],ps_cache->vw.data()+9*i,request.ps_control_model->log10_rho)));
        }else if(request.q1_model){sig_v[i]=static_cast<float>(std::pow(10.,-(q1_vertex?q1_stencil_value((*q1_vertex)[i],request.q1_model->log10_rho,request.q1_model->bg_log10_rho):request.q1_model->value_at(yr[i],zr[i]))));
        }else if(request.cell_model){sig_v[i]=static_cast<float>(std::pow(10.,-(cell_vertex?cell_value((*cell_vertex)[i]):cell_log(yr[i],zr[i]))));
        } else if (request.dp1_log10 != nullptr) {
          const int e = dp1_owner[static_cast<size_t>(i)];
          const int k = dp1_loc[static_cast<size_t>(i)];
          if (e >= 0 && k >= 0) {
            sig_v[static_cast<size_t>(i)] =
                static_cast<float>(std::pow(10.0, -request.dp1_log10[static_cast<size_t>(3 * e + k)]));
          }
        } else if (request.element_log10 != nullptr || request.nlevel > 0) {
          const VertexSigma owner = vertex_sigma_of(mesh, request, i);
          sig_v[static_cast<size_t>(i)] = static_cast<float>(owner.sigma > 0.0 ? owner.sigma : kAir);
        } else if (request.geometric_sigma) {
          sig_v[static_cast<size_t>(i)] = static_cast<float>(
              block_sigma(yr[static_cast<size_t>(i)], zr[static_cast<size_t>(i)], request.blocks, request.nblock,
                          request.background_rho));
        } else {
          sig_v[static_cast<size_t>(i)] = static_cast<float>(1.0 / mesh.rho[static_cast<size_t>(i)]);
        }
      }
      std::ofstream vb(base + ".sigma_vertex.bin", std::ios::binary);
      vb.write("SIGV", 4);
      write_u32(vb, 1);
      write_u32(vb, static_cast<std::uint32_t>(n));
      vb.write(reinterpret_cast<const char*>(sig_v.data()), static_cast<std::streamsize>(sig_v.size() * sizeof(float)));
      std::ofstream eb(base + ".sigma_element.bin", std::ios::binary);
      eb.write("SIGE", 4);
      write_u32(eb, 1);
      write_u32(eb, static_cast<std::uint32_t>(ntri));
      eb.write(reinterpret_cast<const char*>(sig_e.data()), static_cast<std::streamsize>(sig_e.size() * sizeof(float)));
    }
    if (!geom_files_hit || !direct_mem_mat) {
      std::ofstream cfg(base + ".config");
      cfg << "mesh\n" << sci(freqs[0]) << "\n0.0\n0\n99\n2\n";
      cfg << sci(kAir) << " 1 1 0\n";
      cfg << sci(request.side_sigma) << " 1 1 1e20\n";
      cfg << "2\n-1 " << sci(kAir) << " 1 1\n1 " << sci(request.side_sigma) << " 1 1\n";
    }
  }
  // Share the actual SIGQ2 samples and PS geometry with the derivative bank.
  // Each native session owns an immutable mesh. Only its gradient stencil
  // survives a material update. The field and conductivity belong to this call.
  if (retained_material) {
    retained_material->earth = std::move(earth);
    retained_material->remap = std::move(remap);
    retained_material->m = std::move(m);
    retained_material->field = std::move(field);
    if (retained_material->jac.empty())
      gradient_jacobian(retained_material->earth, retained_material->jac);
    constexpr size_t kMaxPsQuadCacheDoubles = 16000000ULL;  // <= 128 MB cap covers fine meshes up to ~17.7k earth tris.
    const size_t n_et_cand = retained_material->earth.tri.size() / 3;
    const size_t need_doubles = n_et_cand * static_cast<size_t>(nq) * 9;
    if (retained_material->earth_tri_id.size() != n_et_cand) {
      retained_material->earth_tri_id.clear();
      retained_material->earth_tri_id.reserve(n_et_cand);
      for (int t = 0; t < ntri; ++t) {
        if (mesh.attr[static_cast<size_t>(t)] >= 0) retained_material->earth_tri_id.push_back(t);
      }
    }
    if (retained_material->field && need_doubles <= kMaxPsQuadCacheDoubles &&
        (retained_material->ps_quad_w.empty() || retained_material->ps_quad_hp3 != hp3)) {
      const size_t n_et = n_et_cand;
      retained_material->ps_quad_w.resize(need_doubles);
      retained_material->ps_quad_hp3 = hp3;
      std::atomic<bool> all_ok(true);
      const int nworkers = std::min(inv2d_worker_threads(), 8);
      parallel_for_range(n_et, nworkers, [&](size_t beg, size_t end) {
        for (size_t et = beg; et < end; ++et) {
          if (!all_ok.load(std::memory_order_relaxed)) return;
          const int v0 = retained_material->earth.tri[3 * et];
          const int v1 = retained_material->earth.tri[3 * et + 1];
          const int v2 = retained_material->earth.tri[3 * et + 2];
          const double y0 = retained_material->earth.y[static_cast<size_t>(v0)];
          const double z0 = retained_material->earth.z[static_cast<size_t>(v0)];
          const double y1 = retained_material->earth.y[static_cast<size_t>(v1)];
          const double z1 = retained_material->earth.z[static_cast<size_t>(v1)];
          const double y2 = retained_material->earth.y[static_cast<size_t>(v2)];
          const double z2 = retained_material->earth.z[static_cast<size_t>(v2)];
          for (int q = 0; q < nq; ++q) {
            double yq, zq;
            material_point(y0, z0, y1, z1, y2, z2, q, hp3, yq, zq);
            double* dst = retained_material->ps_quad_w.data() + (et * static_cast<size_t>(nq) + static_cast<size_t>(q)) * 9;
            if (!retained_material->field->eval_partials_in_triangle(static_cast<int>(et), yq, zq, dst)) {
              all_ok.store(false, std::memory_order_relaxed);
              return;
            }
          }
        }
      });
      if (!all_ok.load(std::memory_order_relaxed)) retained_material->ps_quad_w.clear();
    }
  }
  pkt.work = work;
  pkt.base = base;
  pkt.model_hash = model_hash;
  pkt.mesh_hash = mesh_hash;
  pkt.hp3 = hp3;
  pkt.cut = cut;
  pkt.n = n;
  pkt.ntri = ntri;
  pkt.cached_n2 = cached_n2;
  pkt.cached_n4 = cached_n4;
  pkt.nquad_written = nquad_written;
  return 0;
}

}  // namespace fwd_internal
}  // namespace inv2d
