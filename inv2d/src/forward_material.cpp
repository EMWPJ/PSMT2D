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
namespace fwd_internal {
void write_u32(std::ostream& out, std::uint32_t v) {
  out.write(reinterpret_cast<const char*>(&v), 4);
}
std::string absolute_path(const std::string& path) {
  if (path.empty() || path[0] == '/') return path;
  char cwd[4096];
  if (getcwd(cwd, sizeof(cwd)) == nullptr) return path;
  return std::string(cwd) + "/" + path;
}
std::string sci(double v, bool precise) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), precise ? "%.17e" : "%.10e", v);
  return buf;
}
// HP3 material is consumed both in double SIGQ/SACC and float SIGV/SIGE.
// Preflight both representations before touching a retained factor bank.
bool cell_material_representable(double log10rho) {
  if(!std::isfinite(log10rho))return false;
  const double rho=std::pow(10.,log10rho),sigma=std::pow(10.,-log10rho);
  if(!std::isfinite(rho)||!(rho>0)||!std::isfinite(sigma)||!(sigma>0)||
     sigma>std::numeric_limits<float>::max())return false;
  const float stored_sigma=static_cast<float>(sigma);
  return std::isfinite(stored_sigma)&&stored_sigma>0;
}
bool valid_element_orders(const ForwardMesh& mesh,const ForwardRequest& request,std::string& error){
  if(request.element_orders.empty())return true;
  if(request.forward_discretization!="hp3"||request.element_orders.size()!=mesh.attr.size()){
    error="research element_orders requires HP3 and exactly ntri entries";return false;
  }
  for(int order:request.element_orders)if(order!=2&&order!=4){error="research element_orders permits only 2 or 4";return false;}
  // Native exact-station HP24 requires the underground station star to be P4.
  // Validate all indices before inspecting that star; explicit maps need not
  // contain the production default's extra two edge-expansion rings.
  if(mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3){error="invalid explicit-order mesh dimensions";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid explicit-order triangle index";return false;}
  std::vector<unsigned char> station(mesh.y.size(),0);
  for(int v:mesh.station){if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid explicit-order station index";return false;}station[v]=1;}
  for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0&&request.element_orders[t]!=4)
    for(int j=0;j<3;++j)if(station[mesh.tri[3*t+j]]){error="explicit orders require P4 on underground station-star triangles";return false;}
  return true;
}
Q1Stencil q1_stencil(const RectQ1& grid,double y,double z){Q1Stencil s;grid.local_weights(y,z,s.ids,s.weights);return s;}
double q1_stencil_value(const Q1Stencil& s,const std::vector<double>& m,double background){
  if(s.ids[0]<0)return background;long double value=0;for(int j=0;j<4;++j)value+=static_cast<long double>(s.weights[j])*m[s.ids[j]];return static_cast<double>(value);
}
bool q1_preflight(const ForwardMesh& mesh,const std::vector<double>& freqs,const ForwardRequest& r,std::string& error){
  if(!r.q1_model)return true;
  if(r.forward_discretization!="hp3"||r.ps_control_model||r.cell_model||r.cell_cut_quadrature||r.geometric_sigma||r.blocks||r.nblock||r.dp1_log10||r.dp1_n||r.element_log10||r.element_n||r.nlevel||r.level_phi||r.phase_log10||r.nphase||r.lattice_grid||r.level_npoint||r.level_elem||r.level_l0||r.level_l1||r.level_gte||r.level_gtm){error="RectQ1 requires exclusive HP3 SIGQ2 material";return false;}
  try{r.q1_model->validate();}catch(const std::exception& ex){error=ex.what();return false;}
  if(!cell_material_representable(r.q1_model->bg_log10_rho)){error="unrepresentable Q1 background";return false;}
  for(double v:r.q1_model->log10_rho)if(!cell_material_representable(v)){error="unrepresentable Q1 material";return false;}
  if(mesh.y.empty()||mesh.attr.empty()||mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3||mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max())||mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max()/100)){error="invalid Q1 forward mesh dimensions";return false;}
  for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i])||!std::isfinite(mesh.rho[i])||!(mesh.rho[i]>0)){error="invalid Q1 forward vertex";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid Q1 forward triangle index";return false;}
  std::vector<unsigned char>earth(mesh.y.size(),0);
  for(size_t t=0;t<mesh.attr.size();++t){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];long double by=static_cast<long double>(mesh.y[b])-mesh.y[a],bz=static_cast<long double>(mesh.z[b])-mesh.z[a],cy=static_cast<long double>(mesh.y[c])-mesh.y[a],cz=static_cast<long double>(mesh.z[c])-mesh.z[a];auto area=by*cz-bz*cy;if(!std::isfinite(area)||area==0){error="invalid Q1 forward triangle area";return false;}if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth[mesh.tri[3*t+j]]=1;}
  if(freqs.empty()||mesh.station.empty()||!std::isfinite(r.side_sigma)||!(r.side_sigma>0)||!std::isfinite(r.side_depth_left)||!std::isfinite(r.side_depth_right)){error="invalid Q1 forward frequencies/stations/boundary";return false;}
  for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid Q1 frequency";return false;}
  for(int v:mesh.station)if(v<0||static_cast<size_t>(v)>=mesh.y.size()||!earth[v]){error="invalid Q1 station support";return false;}
  // Inspect without switching the global module/closing someone else's bank.
  void* lib=dlopen(r.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!lib){error="cannot inspect Q1 HP3 library";return false;}
  typedef int(*Capability)();typedef int(*Available)(const char*);
  auto cap=reinterpret_cast<Capability>(dlsym(lib,"mt2d_hp3_adjoint_version"));auto available=reinterpret_cast<Available>(dlsym(lib,"mt2d_solver_available"));
  bool has_solver=available&&(available("pardiso")||available("mumps")||available("umfpack")||available("eigen")||available("auto"));
  bool supported=cap&&(cap()==1||cap()==2)&&has_solver&&dlsym(lib,"mt2d_run_freqs");dlclose(lib);if(!supported){error="Q1 HP3 sparse solver capability unavailable";return false;}
  return true;
}

// Compact earth-only QP rows. Parent IDs index the shared immutable source
// triangles; no nine repeated global indices are stored for each point.
double ps_row_value(const PSControlBasis& basis,int parent,const double* w,const std::vector<double>& c){
  if(parent<0)throw std::invalid_argument("PS control point outside source basis");
  const auto& tri=basis.mesh().tri;long double value=0;
  for(int k=0;k<3;++k)for(int j=0;j<3;++j)value+=static_cast<long double>(w[3*k+j])*c[3*tri[3*parent+k]+j];
  const double result=static_cast<double>(value);if(!std::isfinite(result))throw std::invalid_argument("nonfinite PS field");return result;
}
int ps_point_row(const PSControlBasis& basis,double y,double z,int hint,std::array<double,9>& w){
  int parent=basis.locate(y,z,hint);
  if(parent<0||!basis.weights(parent,y,z,w))throw std::invalid_argument("PS material point outside source basis");
  for(double x:w)if(!std::isfinite(x))throw std::invalid_argument("nonfinite PS material weights");return parent;
}
bool ps_control_preflight(const ForwardMesh& mesh,const std::vector<double>&freqs,const ForwardRequest&r,std::string&error){
  if(!r.ps_control_model)return true;
  if(r.forward_discretization!="hp3"||r.q1_model||r.cell_model||r.cell_cut_quadrature||r.geometric_sigma||r.blocks||r.nblock||r.dp1_log10||r.dp1_n||r.element_log10||r.element_n||r.nlevel||r.level_phi||r.phase_log10||r.nphase||r.lattice_grid||r.level_npoint||r.level_elem||r.level_l0||r.level_l1||r.level_gte||r.level_gtm){error="PS controls require exclusive HP3 SIGQ2 material";return false;}
  const auto& model=*r.ps_control_model;
  if(model.log10_rho.size()!=static_cast<size_t>(model.basis.parameter_count())){error="PS control model size mismatch";return false;}
  for(double c:model.log10_rho)if(!cell_material_representable(c)){error="unrepresentable PS control";return false;}
  if(mesh.y.empty()||mesh.attr.empty()||mesh.y.size()!=mesh.z.size()||mesh.y.size()!=mesh.rho.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3||mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max())||mesh.attr.size()>static_cast<size_t>(std::numeric_limits<int>::max()/100)){error="invalid PS forward mesh dimensions";return false;}
  for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i])||!std::isfinite(mesh.rho[i])||!(mesh.rho[i]>0)){error="invalid PS forward vertex";return false;}
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid PS forward index";return false;}
  std::vector<unsigned char> earth(mesh.y.size(),0);
  for(size_t t=0;t<mesh.attr.size();++t){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];long double area=(static_cast<long double>(mesh.y[b])-mesh.y[a])*(static_cast<long double>(mesh.z[c])-mesh.z[a])-(static_cast<long double>(mesh.z[b])-mesh.z[a])*(static_cast<long double>(mesh.y[c])-mesh.y[a]);if(!std::isfinite(area)||area==0){error="invalid PS forward area";return false;}if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth[mesh.tri[3*t+j]]=1;}
  if(mesh.station.empty()||freqs.empty()||!std::isfinite(r.side_sigma)||!(r.side_sigma>0)||!std::isfinite(r.side_depth_left)||!std::isfinite(r.side_depth_right)){error="invalid PS frequencies/stations/boundary";return false;}
  for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid PS frequency";return false;}
  for(int v:mesh.station)if(v<0||static_cast<size_t>(v)>=mesh.y.size()||!earth[v]){error="invalid PS station support";return false;}
  void* lib=dlopen(r.lib_path.c_str(),RTLD_NOW|RTLD_LOCAL);if(!lib){error="cannot inspect PS HP3 library";return false;}
  typedef int(*Cap)();typedef int(*Available)(const char*);auto cap=reinterpret_cast<Cap>(dlsym(lib,"mt2d_hp3_adjoint_version"));auto available=reinterpret_cast<Available>(dlsym(lib,"mt2d_solver_available"));
  bool has_solver=available&&(available("pardiso")||available("mumps")||available("umfpack")||available("eigen")||available("auto"));
  bool good=cap&&(cap()==1||cap()==2)&&has_solver&&dlsym(lib,"mt2d_run_freqs");dlclose(lib);if(!good){error="PS HP3 sparse solver capability unavailable";return false;}return true;
}
// Match the frozen HP3 station star plus two shared-edge expansion rings.
// Geometry only: neither the cell model values nor interfaces select FE order.
std::vector<int> fixed_hp3_cut_orders(const ForwardMesh& mesh){
  const size_t nt=mesh.attr.size();std::vector<int> high(nt,0),orders(nt,2);
  std::vector<unsigned char> station(mesh.y.size(),0);for(int v:mesh.station)station[v]=1;
  std::map<std::pair<int,int>,std::vector<int>> edges;
  for(size_t t=0;t<nt;++t)for(int j=0;j<3;++j){
    const int a=mesh.tri[3*t+j],b=mesh.tri[3*t+(j+1)%3];
    if(station[a])high[t]=1;
    edges[std::minmax(a,b)].push_back(static_cast<int>(t));
  }
  std::vector<std::pair<int,int>> adjacent;
  adjacent.reserve(edges.size());for(const auto& edge:edges)if(edge.second.size()==2)adjacent.emplace_back(edge.second[0],edge.second[1]);
  for(int ring=0;ring<2;++ring){auto next=high;for(const auto& edge:adjacent){if(high[edge.first])next[edge.second]=1;if(high[edge.second])next[edge.first]=1;}high.swap(next);}
  for(size_t t=0;t<nt;++t)if(high[t])orders[t]=4;
  return orders;
}
// SHA-256 over canonical little-endian binary arrays (same mesh binding as Python).
std::string sha256(const std::vector<unsigned char>& input) {
  static const std::uint32_t k[64]={0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  auto bytes=input;std::uint64_t bits=static_cast<std::uint64_t>(bytes.size())*8;
  bytes.push_back(128);while(bytes.size()%64!=56)bytes.push_back(0);for(int i=7;i>=0;--i)bytes.push_back(static_cast<unsigned char>(bits>>(8*i)));
  std::uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  auto r=[](std::uint32_t v,int n){return (v>>n)|(v<<(32-n));};
  for(size_t p=0;p<bytes.size();p+=64){std::uint32_t w[64];for(int i=0;i<16;++i){w[i]=0;for(int j=0;j<4;++j)w[i]=(w[i]<<8)|bytes[p+4*i+j];}for(int i=16;i<64;++i)w[i]=w[i-16]+(r(w[i-15],7)^r(w[i-15],18)^(w[i-15]>>3))+w[i-7]+(r(w[i-2],17)^r(w[i-2],19)^(w[i-2]>>10));
    std::uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],v=h[7];for(int i=0;i<64;++i){auto t=v+(r(e,6)^r(e,11)^r(e,25))+((e&f)^(~e&g))+k[i]+w[i];auto u=(r(a,2)^r(a,13)^r(a,22))+((a&b)^(a&c)^(b&c));v=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;}h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=v;}
  std::string out;for(auto v:h){char part[9];std::snprintf(part,sizeof(part),"%08x",v);out+=part;}return out;
}
template<class T> void hash_append(std::vector<unsigned char>& bytes,T value){
  const unsigned char* p=reinterpret_cast<const unsigned char*>(&value);const unsigned one=1;
  if(*reinterpret_cast<const unsigned char*>(&one))bytes.insert(bytes.end(),p,p+sizeof(T));else for(size_t i=sizeof(T);i>0;--i)bytes.push_back(p[i-1]);
}
std::string order_hash(const std::vector<int>& orders){std::vector<unsigned char>b;hash_append(b,static_cast<std::uint64_t>(orders.size()));for(int p:orders)hash_append(b,static_cast<std::uint32_t>(p));return sha256(b);}
std::string cut_mesh_hash(const ForwardMesh& mesh){std::vector<unsigned char>b;for(size_t i=0;i<mesh.y.size();++i){hash_append(b,mesh.y[i]);hash_append(b,mesh.z[i]);}for(int v:mesh.tri)hash_append(b,static_cast<std::int64_t>(v));return sha256(b);}
std::string cut_model_hash(const RectCells& cells){std::vector<unsigned char>b;for(auto* v:{&cells.y_edges,&cells.z_edges,&cells.log10_rho}){hash_append(b,static_cast<std::uint64_t>(v->size()));for(double x:*v)hash_append(b,x);}hash_append(b,cells.background_log10);return sha256(b);}
void quad_point(double y0, double z0, double y1, double z1, double y2, double z2, int q, double& y, double& z) {
  double a = 0, b = 0, c = 0;
  dp1_barycentric(q, a, b, c);
  y = a * y0 + b * y1 + c * y2;
  z = a * z0 + b * z1 + c * z2;
}
// Identical child-triangle and tensor Gauss order to composite_rule(1).
void hp3_rule(int q, double& a, double& b, double& c, double* weight) {
  static const double g[5]={-.90617984593866399,-.53846931010568311,0.,.53846931010568311,.90617984593866399};
  static const double w[5]={.23692688505618942,.47862867049936619,.568888888888889,.47862867049936619,.23692688505618942};
  static const double child[4][3][3]={{{1,0,0},{.5,.5,0},{.5,0,.5}},{{.5,.5,0},{0,1,0},{0,.5,.5}},{{.5,0,.5},{0,.5,.5},{0,0,1}},{{.5,.5,0},{0,.5,.5},{.5,0,.5}}};
  int k=q/25,i=(q%25)/5,j=q%5;
  double u=(1+g[i])*(1+g[j])*.25,v=(1+g[i])*(1-g[j])*.25,r=1-u-v;
  a=u*child[k][0][0]+v*child[k][1][0]+r*child[k][2][0];
  b=u*child[k][0][1]+v*child[k][1][1]+r*child[k][2][1];
  c=u*child[k][0][2]+v*child[k][1][2]+r*child[k][2][2];
  if(weight)*weight=(1+g[i])*w[i]*w[j]*.25/4.;
}
void material_point(double y0,double z0,double y1,double z1,double y2,double z2,int q,bool hp3,double& y,double& z){
  if(!hp3){quad_point(y0,z0,y1,z1,y2,z2,q,y,z);return;}
  double a,b,c;hp3_rule(q,a,b,c);y=a*y0+b*y1+c*y2;z=a*z0+b*z1+c*z2;
}

bool prepare_ps_cache(const ForwardMesh& mesh,const PSControlModel& model,PSControlCache& out,std::string&error){
  try{
    const size_t nt=mesh.attr.size(),nv=mesh.y.size();PSControlCache c;
    c.qbase.assign(nt,-1);c.vparent.assign(nv,-1);c.vw.assign(nv*9,0);c.eparent.assign(nt*3,-1);c.ew.assign(nt*27,0);
    size_t ne=0;for(int a:mesh.attr)ne+=a>=0;c.qparent.reserve(ne*100);c.qw.reserve(ne*900);
    std::vector<double> y(nv),z(nv);for(size_t v=0;v<nv;++v){y[v]=std::strtod(sci(mesh.y[v],true).c_str(),nullptr);z[v]=std::strtod(sci(mesh.z[v],true).c_str(),nullptr);}
    for(size_t t=0;t<nt;++t)if(mesh.attr[t]>=0){
      int a=mesh.tri[3*t],b=mesh.tri[3*t+1],d=mesh.tri[3*t+2],hint=-1;std::array<double,9>w;
      c.qbase[t]=static_cast<int>(c.qparent.size());
      for(int v:{a,b,d})if(c.vparent[v]<0){c.vparent[v]=ps_point_row(model.basis,y[v],z[v],hint,w);std::copy(w.begin(),w.end(),c.vw.begin()+9*v);}
      for(int q=0;q<100;++q){double x,zz;material_point(y[a],z[a],y[b],z[b],y[d],z[d],q,true,x,zz);hint=ps_point_row(model.basis,x,zz,hint,w);c.qparent.push_back(hint);c.qw.insert(c.qw.end(),w.begin(),w.end());}
      double cy=0,cz=0;for(int v:{a,b,d}){cy+=y[v]/3.;cz+=z[v]/3.;}
      double coord_scale=1;for(int v:{a,b,d})coord_scale=std::max(coord_scale,std::max(std::abs(y[v]),std::abs(z[v])));
      for(int j=0;j<3;++j){int u=mesh.tri[3*t+(j+1)%3],v=mesh.tri[3*t+(j+2)%3];double x=.5*(y[u]+y[v]),zz=.5*(z[u]+z[v]);double eta=std::max(1e-6,64*std::numeric_limits<double>::epsilon()*coord_scale/std::max(1e-300,std::hypot(cy-x,cz-zz)));if(eta>1e-3)throw std::invalid_argument("PS edge coordinate resolution insufficient");x+=eta*(cy-x);zz+=eta*(cz-zz);c.eparent[3*t+j]=ps_point_row(model.basis,x,zz,hint,w);std::copy(w.begin(),w.end(),c.ew.begin()+9*(3*t+j));}
    }
    out=std::move(c);return true;
  }catch(const std::exception&ex){error=ex.what();return false;}
}
bool valid_ps_samples(const PSControlModel& model,const PSControlCache& c,std::string&error){
  try{for(size_t i=0;i<c.qparent.size();++i)if(!cell_material_representable(ps_row_value(model.basis,c.qparent[i],c.qw.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS quadrature material");
    for(size_t i=0;i<c.vparent.size();++i)if(c.vparent[i]>=0&&!cell_material_representable(ps_row_value(model.basis,c.vparent[i],c.vw.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS vertex material");
    for(size_t i=0;i<c.eparent.size();++i)if(c.eparent[i]>=0&&!cell_material_representable(ps_row_value(model.basis,c.eparent[i],c.ew.data()+9*i,model.log10_rho)))throw std::invalid_argument("unrepresentable PS edge material");return true;
  }catch(const std::exception&ex){error=ex.what();return false;}
}
void ps_row_scatter(const PSControlBasis& basis,int parent,const double*w,double scale,std::vector<double>&out){
  const auto& tri=basis.mesh().tri;for(int k=0;k<3;++k)for(int j=0;j<3;++j)out[3*tri[3*parent+k]+j]+=scale*w[3*k+j];
}
bool execution_number(const std::string& json,const std::string& key,double& value){
  const std::string needle = std::string("\"") + key + "\"";
  std::size_t pos = json.find(needle);
  while (pos != std::string::npos) {
    std::size_t p = pos + needle.size();
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    if (p < json.size() && json[p] == ':') {
      ++p;
      while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
      if (p < json.size()) {
        char* end = nullptr;
        const double v = std::strtod(json.c_str() + p, &end);
        if (end != json.c_str() + p && std::isfinite(v)) {
          value = v;
          return true;
        }
      }
      return false;
    }
    pos = json.find(needle, pos + 1);
  }
  return false;
}
int load_station_file(const std::string& dir, double freq, std::vector<Prediction>& rows, std::string& error, bool hp3) {
  std::ifstream st(dir + "/2dmt_station_results");
  std::ifstream tp(dir + "/2dmt_tipper");
  if (!st || (!tp && !hp3)) {
    error = "no station responses returned";
    return 1;
  }
  std::string line;
  while (std::getline(st, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    Prediction p;
    double id = 0, z = 0;
    in >> id >> p.y_m >> z >> p.rho_te >> p.rho_tm >> p.phase_te >> p.phase_tm;
    if (!in) {
      error = "failed to read station table";
      return 1;
    }
    p.phase_te = fold_te(-p.phase_te);
    p.phase_tm = fold_tm(-p.phase_tm);
    p.freq_hz = freq;
    rows.push_back(p);
  }
  if(hp3 && !tp)return rows.empty()?1:0;
  size_t i = 0;
  while (std::getline(tp, line)) {
    if (line.empty()) continue;
    if (i >= rows.size()) {
      error = "tipper count mismatch";
      return 1;
    }
    std::istringstream in(line);
    double id = 0, y = 0, z = 0;
    in >> id >> y >> z >> rows[i].tipper_re >> rows[i].tipper_im;
    if (!in) {
      error = "failed to read tipper data";
      return 1;
    }
    rows[i].tipper_im = -rows[i].tipper_im;
    ++i;
  }
  if (i != rows.size() || rows.empty()) {
    error = "empty stations or tipper count mismatch";
    return 1;
  }
  return 0;
}
// Match frequency by relative tolerance, preferring an exact match.
double frequency_distance(double a, double b) {
  return a > 0. && b > 0. && std::isfinite(a) && std::isfinite(b)
      ? std::abs(a-b)/std::max(a,b)
      : std::numeric_limits<double>::infinity();
}
int nearest_frequency(const std::vector<double>& frequencies, double value) {
  int best=-1;
  double distance=1.e-6;
  for (std::size_t i=0;i<frequencies.size();++i) {
    const double candidate=frequency_distance(frequencies[i],value);
    if (candidate==0.) return static_cast<int>(i);
    if (candidate<=distance) {
      best=static_cast<int>(i);
      distance=candidate;
    }
  }
  return best;
}
// When only_freq < 0, pred spans all frequencies; otherwise pred is for only_freq and draw has length nstat*6.
// For probe >= 0, seeds +/-sqrt(sum sigma^-2) * dF/draw so duplicate physical keys stay additive.
int contribute_phi_draw(const std::vector<Prediction>& pred, int nstat, const std::vector<double>& freqs,
                        const std::vector<Datum>& data, double* draw, int only_freq, double& phi, std::string& error,
                        int probe) {
  if (nstat < 1) {
    error = "station count mismatch";
    return 1;
  }
  const double ln10 = std::log(10.0);
  std::map<int, long double> probe_weight2;
  std::map<int, double> probe_base;
  for (size_t d = 0; d < data.size(); ++d) {
    const Datum& one = data[d];
    const int f = nearest_frequency(freqs,one.freq_hz);
    if (f < 0) {
      error = "data frequency not found in forward frequency list";
      return 1;
    }
    if (only_freq >= 0 && f != only_freq) continue;
    const int base = only_freq >= 0 ? 0 : f * nstat;
    if (base < 0 || base + nstat > static_cast<int>(pred.size())) {
      error = "station count mismatch";
      return 1;
    }
    int s = -1;
    double best = 1.0;
    for (int i = 0; i < nstat; ++i) {
      const double dy = std::abs(pred[static_cast<size_t>(base + i)].y_m - one.x_m);
      if (dy <= 1.0 && (s < 0 || dy < best)) {
        best = dy;
        s = i;
      }
    }
    if (s < 0 || best > 1.0) {
      error = "data location does not match any station";
      return 1;
    }
    const Prediction& p = pred[static_cast<size_t>(base + s)];
    double pred_v = 0, to_raw = 1;
    int slot = 0;
    if (one.q == Quantity::Log10RhoTe) {
      pred_v = std::log10(p.rho_te);
      to_raw = 1.0 / (p.rho_te * ln10);
      slot = 0;
    } else if (one.q == Quantity::PhaseTe) {
      pred_v = p.phase_te;
      to_raw = -1;
      slot = 1;
    } else if (one.q == Quantity::Log10RhoTm) {
      pred_v = std::log10(p.rho_tm);
      to_raw = 1.0 / (p.rho_tm * ln10);
      slot = 2;
    } else if (one.q == Quantity::PhaseTm) {
      pred_v = p.phase_tm;
      to_raw = -1;
      slot = 3;
    } else if (one.q == Quantity::TipperRe) {
      pred_v = p.tipper_re;
      to_raw = 1;
      slot = 4;
    } else if (one.q == Quantity::TipperIm) {
      pred_v = p.tipper_im;
      to_raw = -1;
      slot = 5;
    } else {
      error = "unknown data component";
      return 1;
    }
    const bool phase = one.q == Quantity::PhaseTe || one.q == Quantity::PhaseTm;
    const double r = (phase ? phase_delta(one.value, pred_v) : one.value - pred_v) / one.sigma;
    phi += r * r;
    if (draw != nullptr) {
      const int at = (only_freq >= 0 ? s : (f * nstat + s)) * 6 + slot;
      if (probe >= 0) {
        double sign=0;
        try {sign=data_probe_sign(f,nstat,s,slot,probe);}
        catch(const std::exception& ex){error=ex.what();return 1;}
        const long double inv_sigma = 1.0L / one.sigma;
        auto old = probe_weight2.find(at);
        if (old == probe_weight2.end()) {
          probe_weight2.emplace(at, inv_sigma*inv_sigma);
          probe_base.emplace(at, draw[static_cast<size_t>(at)]);
          // Construct unique physical keys from sign and 1/sigma; merge weights for duplicates.
          draw[static_cast<size_t>(at)] += sign * to_raw / one.sigma;
        } else {
          old->second += inv_sigma*inv_sigma;
          const long double source = sign*
                                     static_cast<long double>(to_raw)*std::sqrt(old->second);
          const double value = static_cast<double>(source);
          if (!std::isfinite(value)) {
            error = "repeated observation probe weight overflow";
            return 1;
          }
          draw[static_cast<size_t>(at)] = probe_base.at(at) + value;
        }
      } else {
        draw[static_cast<size_t>(at)] += -2.0 * r / one.sigma * to_raw;
      }
    }
  }
  return 0;
}
}  // namespace fwd_internal
}  // namespace inv2d
