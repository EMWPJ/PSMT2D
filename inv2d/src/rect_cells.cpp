// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/rect_cells.hpp"
#include <algorithm>
#include <cmath>
#include <climits>
#include <map>
#include <limits>
#include <stdexcept>

namespace inv2d {
namespace {
void check_axis(const std::vector<double>& a) {
  if(a.size()<2)throw std::invalid_argument("RectCells: axis needs at least two edges");
  for(size_t i=0;i<a.size();++i)
    if(!std::isfinite(a[i])||(i&&!(a[i]>a[i-1])))
      throw std::invalid_argument("RectCells: edges must be finite and strictly increasing");
}
int locate(const std::vector<double>& a,double q) {
  if(a.size()<2||!std::isfinite(q)||q<a.front()||q>a.back())return -1;
  auto it=std::lower_bound(a.begin(),a.end(),q);
  return it==a.begin()?0:static_cast<int>(it-a.begin()-1);
}
void check_length(double L) {
  if(!std::isfinite(L)||!(L>0)||!std::isfinite(L*L)||L*L==0)
    throw std::invalid_argument("RectCells: invalid survey length");
}
std::vector<double> bisect_axis(const std::vector<double>& a) {
  std::vector<double> b;b.reserve(2*a.size()-1);
  for(size_t i=0;i+1<a.size();++i){
    const double mid=a[i]+(a[i+1]-a[i])/2;
    if(!(mid>a[i]&&mid<a[i+1]))throw std::invalid_argument("RectCells: interval cannot be bisected in double precision");
    b.push_back(a[i]);b.push_back(mid);
  }
  b.push_back(a.back());return b;
}
// Extend an already ordered axis. Growth derives only from distance to the core.
void extend(std::vector<double>& axis,double end,double h0,double growth) {
  const double start=axis.back();
  while(axis.back()<end){
    const double x=axis.back(),h=h0+growth*(x-start),remaining=end-x;
    if(!(h>0)||!std::isfinite(h))throw std::invalid_argument("RectCells: invalid padding width");
    if(remaining<=h){
      if(remaining<0.5*h&&axis.size()>1&&axis[axis.size()-2]>=start)axis.pop_back();
      axis.push_back(end);break;
    }
    const double next=x+h;
    if(!(next>x))throw std::invalid_argument("RectCells: padding cannot advance");
    axis.push_back(next);
    if(axis.size()>static_cast<size_t>(INT_MAX))throw std::invalid_argument("RectCells: too many edges");
  }
}
}
int RectCells::size()const {
  if(y_edges.size()<2||z_edges.size()<2)return 0;
  const size_t ny=y_edges.size()-1,nz=z_edges.size()-1;
  if(ny>static_cast<size_t>(INT_MAX)/nz)throw std::invalid_argument("RectCells: too many cells");
  return static_cast<int>(ny*nz);
}
void RectCells::validate()const {
  check_axis(y_edges);check_axis(z_edges);
  if(log10_rho.size()!=static_cast<size_t>(size()))throw std::invalid_argument("RectCells: material size differs from geometry");
  if(!std::isfinite(background_log10))throw std::invalid_argument("RectCells: nonfinite background");
  for(double v:log10_rho)if(!std::isfinite(v))throw std::invalid_argument("RectCells: nonfinite material");
  for(const auto* axis:{&y_edges,&z_edges})for(size_t i=1;i<axis->size();++i)
    if(!std::isfinite((*axis)[i]-(*axis)[i-1]))throw std::invalid_argument("RectCells: nonfinite interval width");
}
int RectCells::cell_at(double y,double z)const {
  const int iy=locate(y_edges,y),iz=locate(z_edges,z);
  if(iy<0||iz<0)return -1;
  return iz*static_cast<int>(y_edges.size()-1)+iy;
}
RectCells rect_cells_bisect(const RectCells& c) {
  c.validate();RectCells f;f.y_edges=bisect_axis(c.y_edges);f.z_edges=bisect_axis(c.z_edges);
  f.background_log10=c.background_log10;f.log10_rho.resize(f.size());
  const int ny=static_cast<int>(c.y_edges.size()-1),fy=2*ny;
  for(int iz=0;iz<static_cast<int>(c.z_edges.size()-1);++iz)for(int iy=0;iy<ny;++iy)
    for(int dz=0;dz<2;++dz)for(int dy=0;dy<2;++dy)f.log10_rho[(2*iz+dz)*fy+2*iy+dy]=c.log10_rho[iz*ny+iy];
  return f;
}
RectCells make_rect_cells(const std::vector<double>& stations,const std::vector<double>& frequencies,
                         double ymin,double ymax,double bottom,double bg) {
  check_axis(stations);
  if(!std::isfinite(ymin)||!std::isfinite(ymax)||!(ymin<=stations.front())||!(ymax>=stations.back())||
     !std::isfinite(bottom)||!(bottom>0)||!std::isfinite(bg))throw std::invalid_argument("RectCells: invalid flat survey bounds");
  if(frequencies.empty())throw std::invalid_argument("RectCells: frequencies are empty");
  for(double f:frequencies)if(!std::isfinite(f)||!(f>0))throw std::invalid_argument("RectCells: invalid frequency");
  std::vector<double> gaps;for(size_t i=1;i<stations.size();++i)gaps.push_back(stations[i]-stations[i-1]);
  std::sort(gaps.begin(),gaps.end());const size_t n=gaps.size();
  const double spacing=n%2?gaps[n/2]:gaps[n/2-1]+(gaps[n/2]-gaps[n/2-1])/2;
  RectCells c;c.background_log10=bg;
  for(size_t i=1;i<stations.size();++i)c.y_edges.push_back(stations[i-1]+(stations[i]-stations[i-1])/2);
  std::vector<double> left{-c.y_edges.front()};extend(left,-ymin,spacing,0.15);
  std::reverse(left.begin(),left.end());for(double& v:left)v=-v;
  left.insert(left.end(),c.y_edges.begin()+1,c.y_edges.end());c.y_edges=std::move(left);
  extend(c.y_edges,ymax,spacing,0.15);
  // delta=sqrt(rho/(pi*mu0*f)); same physical skin depth, SI units.
  const double pi=std::acos(-1.),mu0=4e-7*pi;
  const double fmin=*std::min_element(frequencies.begin(),frequencies.end());
  const double fmax=*std::max_element(frequencies.begin(),frequencies.end());
  const auto delta=[&](double rho,double f){return std::sqrt(rho/(pi*mu0*f));};
  const double h0=delta(10,fmax)/4,cap=delta(10,fmin)/4;
  const double core=std::min({delta(1000,fmin),2*(stations.back()-stations.front()),bottom});
  if(!(h0>0)||!std::isfinite(cap)||!(core>0))throw std::invalid_argument("RectCells: invalid wave scales");
  c.z_edges={0};
  while(c.z_edges.back()<core){
    const double z=c.z_edges.back(),h=std::min(h0+0.1*z,cap),remain=core-z;
    if(remain<=h){if(remain<0.5*h&&c.z_edges.size()>1)c.z_edges.pop_back();c.z_edges.push_back(core);break;}
    if(!(z+h>z))throw std::invalid_argument("RectCells: depth grid cannot advance");
    c.z_edges.push_back(z+h);
  }
  extend(c.z_edges,bottom,std::min(h0+0.1*core,cap),0.15);
  c.log10_rho.assign(c.size(),bg);c.validate();return c;
}
namespace {
struct H1Face { int i,j; double conductance; };
struct H1Coefficients { std::vector<double> mass; std::vector<H1Face> faces; };
double positive_coefficient(long double value) {
  const double result=static_cast<double>(value);
  if(!std::isfinite(result)||!(result>0))
    throw std::invalid_argument("RectCells: H1 coefficient outside positive double range");
  return result;
}
H1Coefficients h1_coefficients(const RectCells& c,double L) {
  c.validate();check_length(L);
  const int ny=static_cast<int>(c.y_edges.size()-1),nz=static_cast<int>(c.z_edges.size()-1);
  H1Coefficients q;q.mass.resize(c.size());
  for(int iz=0;iz<nz;++iz)for(int iy=0;iy<ny;++iy){
    const int i=iz*ny+iy;
    const long double dy=static_cast<long double>(c.y_edges[iy+1])-c.y_edges[iy];
    const long double dz=static_cast<long double>(c.z_edges[iz+1])-c.z_edges[iz];
    q.mass[i]=positive_coefficient((dy/L)*(dz/L));
    if(iy+1<ny){const long double next=static_cast<long double>(c.y_edges[iy+2])-c.y_edges[iy+1];
      q.faces.push_back({i,i+1,positive_coefficient(dz/(dy/2+next/2))});}
    if(iz+1<nz){const long double next=static_cast<long double>(c.z_edges[iz+2])-c.z_edges[iz+1];
      q.faces.push_back({i,i+ny,positive_coefficient(dy/(dz/2+next/2))});}
  }
  return q;
}
ModelHessian h1_hessian(const H1Coefficients& q) {
  std::vector<std::map<int,long double>> rows(q.mass.size());
  for(size_t i=0;i<q.mass.size();++i)rows[i][static_cast<int>(i)]=2*static_cast<long double>(q.mass[i]);
  for(const auto& face:q.faces){const long double a=2*static_cast<long double>(face.conductance);
    rows[face.i][face.i]+=a;rows[face.j][face.j]+=a;
    rows[face.i][face.j]-=a;rows[face.j][face.i]-=a;}
  ModelHessian result;result.n=static_cast<int>(q.mass.size());result.row_ptr.push_back(0);
  for(int i=0;i<result.n;++i){
    double diagonal=0;long double off_sum=0;
    for(const auto& entry:rows[i]){
      const double value=static_cast<double>(entry.second);
      if(!std::isfinite(value))throw std::invalid_argument("RectCells: nonfinite H1 coefficient");
      if(entry.first==i)diagonal=value;else off_sum+=std::abs(static_cast<long double>(value));
      result.col.push_back(entry.first);result.value.push_back(value);
    }
    // The rounded CSR must retain a positive mass in every row. This is the
    // strict diagonal dominance certificate for SPD; no fitted floor is added.
    const long double margin=static_cast<long double>(diagonal)-off_sum;
    const long double sum_roundoff=8*std::numeric_limits<long double>::epsilon()*std::max(static_cast<long double>(diagonal),off_sum);
    if(!(margin>sum_roundoff))
      throw std::invalid_argument("RectCells: double CSR cannot retain positive H1 mass (conditioning)");
    const long double physical_mass=2*static_cast<long double>(q.mass[i]);
    const long double relative_mass_error=std::abs(margin-physical_mass)/physical_mass;
    if(!(relative_mass_error<=std::sqrt(std::numeric_limits<double>::epsilon())))
      throw std::invalid_argument("RectCells: double CSR H1 row mass lacks relative precision (conditioning)");
    if(result.col.size()>static_cast<size_t>(INT_MAX))throw std::invalid_argument("RectCells: too many Hessian entries");
    result.row_ptr.push_back(static_cast<int>(result.col.size()));
  }
  return result;
}
}
void rect_cells_h1_hessian(const RectCells& c,double L,ModelHessian& out) {
  ModelHessian result=h1_hessian(h1_coefficients(c,L));
  out=std::move(result);
}
double rect_cells_unit_shift_energy(const RectCells& c,double L) {
  c.validate();check_length(L);const double energy=((c.y_edges.back()-c.y_edges.front())/L)*((c.z_edges.back()-c.z_edges.front())/L);
  if(!std::isfinite(energy))throw std::invalid_argument("RectCells: nonfinite area/L squared");return energy;
}
void rect_cells_h1_evaluate(const RectCells& c,double L,const std::vector<double>& m,const std::vector<double>& prior,
                            double& phi,std::vector<double>& grad,ModelHessian& out) {
  if(m.size()!=static_cast<size_t>(c.size())||prior.size()!=m.size())throw std::invalid_argument("RectCells: evaluation size");
  std::vector<long double> d(m.size());
  for(size_t i=0;i<m.size();++i){
    if(!std::isfinite(m[i])||!std::isfinite(prior[i]))throw std::invalid_argument("RectCells: nonfinite evaluation material");
    d[i]=static_cast<long double>(m[i])-prior[i];
  }
  const auto q=h1_coefficients(c,L);
  std::vector<long double> g(m.size());long double energy=0;
  for(size_t i=0;i<m.size();++i){energy+=q.mass[i]*d[i]*d[i];g[i]=2*q.mass[i]*d[i];}
  for(const auto& face:q.faces){
    const long double diff=d[face.j]-d[face.i];
    energy+=face.conductance*diff*diff;
    const long double flux=2*face.conductance*diff;
    g[face.i]-=flux;g[face.j]+=flux;
  }
  const double result_phi=static_cast<double>(energy);
  std::vector<double> result_grad(g.begin(),g.end());
  if(!std::isfinite(result_phi))throw std::invalid_argument("RectCells: nonfinite H1 energy");
  for(double value:result_grad)if(!std::isfinite(value))throw std::invalid_argument("RectCells: nonfinite H1 gradient");
  auto result_hessian=h1_hessian(q);
  // Publish only after every calculation/conditioning check succeeds.
  phi=result_phi;grad=std::move(result_grad);out=std::move(result_hessian);
}
}
