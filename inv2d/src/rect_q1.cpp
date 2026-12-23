// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/rect_q1.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
namespace inv2d {
namespace {
void axis(const std::vector<double>&a){if(a.size()<2)throw std::invalid_argument("RectQ1: axis needs at least two nodes");for(size_t i=0;i<a.size();++i)if(!std::isfinite(a[i])||(i&&(!(a[i]>a[i-1])||!std::isfinite(a[i]-a[i-1]))))throw std::invalid_argument("RectQ1: invalid nodal axis");}
int locate(const std::vector<double>&a,double q){if(a.size()<2||!std::isfinite(q)||q<a.front()||q>a.back())return -1;auto i=std::lower_bound(a.begin(),a.end(),q);return i==a.begin()?0:static_cast<int>(i-a.begin()-1);}
void length_valid(double L){if(!std::isfinite(L)||!(L>0)||!std::isfinite(L*L)||L*L==0)throw std::invalid_argument("RectQ1: invalid survey length");}
struct Edge{int a,b;double weight;};
struct Geometry{std::vector<double>mass;std::vector<Edge>edges;};
Geometry geometry(const RectQ1&c,double L){c.validate();length_valid(L);int ny=c.y_nodes.size(),nz=c.z_nodes.size();std::vector<long double>dy(ny,0),dz(nz,0);for(int iy=0;iy<ny-1;++iy){long double h=(static_cast<long double>(c.y_nodes[iy+1])-c.y_nodes[iy])/2;dy[iy]+=h;dy[iy+1]+=h;}for(int iz=0;iz<nz-1;++iz){long double h=(static_cast<long double>(c.z_nodes[iz+1])-c.z_nodes[iz])/2;dz[iz]+=h;dz[iz+1]+=h;}
 Geometry g;g.mass.resize(c.size());for(int iz=0;iz<nz;++iz)for(int iy=0;iy<ny;++iy){double m=static_cast<double>(dy[iy]*dz[iz]/(static_cast<long double>(L)*L));if(!std::isfinite(m)||!(m>0))throw std::invalid_argument("RectQ1: mass not representable");g.mass[iz*ny+iy]=m;}
 auto add=[&](int a,int b,long double w){double v=static_cast<double>(w);if(!std::isfinite(v)||!(v>0))throw std::invalid_argument("RectQ1: edge weight not representable");g.edges.push_back({a,b,v});};
 for(int iz=0;iz<nz;++iz)for(int iy=0;iy<ny-1;++iy)add(iz*ny+iy,iz*ny+iy+1,dz[iz]/(static_cast<long double>(c.y_nodes[iy+1])-c.y_nodes[iy]));
 for(int iz=0;iz<nz-1;++iz)for(int iy=0;iy<ny;++iy)add(iz*ny+iy,(iz+1)*ny+iy,dy[iy]/(static_cast<long double>(c.z_nodes[iz+1])-c.z_nodes[iz]));return g;
}
ModelHessian assemble(const Geometry&g){int n=g.mass.size();std::vector<std::map<int,long double>>rows(n);for(int i=0;i<n;++i)rows[i][i]+=g.mass[i];for(const auto&e:g.edges){rows[e.a][e.a]+=e.weight;rows[e.b][e.b]+=e.weight;rows[e.a][e.b]-=e.weight;rows[e.b][e.a]-=e.weight;}ModelHessian h;h.n=n;h.row_ptr.push_back(0);
 for(int i=0;i<n;++i){long double sum=0;for(const auto&v:rows[i]){double a=static_cast<double>(2*v.second);if(!std::isfinite(a)||(v.second!=0&&a==0))throw std::invalid_argument("RectQ1: Hessian coefficient not representable");sum+=a;h.col.push_back(v.first);h.value.push_back(a);}long double mass=2.L*g.mass[i];if(!(sum>0)||std::abs(sum-mass)>std::sqrt(std::numeric_limits<double>::epsilon())*mass)throw std::invalid_argument("RectQ1: encoded positive row mass lost");if(h.col.size()>static_cast<size_t>(INT_MAX))throw std::invalid_argument("RectQ1: Hessian too large");h.row_ptr.push_back(h.col.size());}return h;
}
}
int RectQ1::size()const{if(y_nodes.empty()||z_nodes.empty())return 0;if(y_nodes.size()>static_cast<size_t>(INT_MAX)/z_nodes.size())throw std::invalid_argument("RectQ1: too many nodes");return y_nodes.size()*z_nodes.size();}
void RectQ1::validate()const{axis(y_nodes);axis(z_nodes);if(log10_rho.size()!=static_cast<size_t>(size()))throw std::invalid_argument("RectQ1: material size mismatch");if(!std::isfinite(bg_log10_rho))throw std::invalid_argument("RectQ1: nonfinite background");for(double v:log10_rho)if(!std::isfinite(v))throw std::invalid_argument("RectQ1: nonfinite material");}
bool RectQ1::local_weights(double y,double z,std::array<int,4>&id,std::array<double,4>&w)const{int iy=locate(y_nodes,y),iz=locate(z_nodes,z);if(iy<0||iz<0)return false;int ny=y_nodes.size();double u=static_cast<double>((static_cast<long double>(y)-y_nodes[iy])/(static_cast<long double>(y_nodes[iy+1])-y_nodes[iy])),v=static_cast<double>((static_cast<long double>(z)-z_nodes[iz])/(static_cast<long double>(z_nodes[iz+1])-z_nodes[iz]));id={{iz*ny+iy,iz*ny+iy+1,(iz+1)*ny+iy,(iz+1)*ny+iy+1}};w={{(1-u)*(1-v),u*(1-v),(1-u)*v,u*v}};return true;}
double RectQ1::value_at(double y,double z)const{std::array<int,4>id;std::array<double,4>w;if(!local_weights(y,z,id,w))return bg_log10_rho;if(log10_rho.size()!=static_cast<size_t>(size()))throw std::invalid_argument("RectQ1: material size mismatch");long double value=0;for(int j=0;j<4;++j)value+=static_cast<long double>(w[j])*log10_rho[id[j]];double out=static_cast<double>(value);if(!std::isfinite(out))throw std::invalid_argument("RectQ1: nonfinite interpolation");return out;}
void rect_q1_graph_h1_hessian(const RectQ1&c,double L,ModelHessian&out){auto g=geometry(c,L);auto h=assemble(g);out=std::move(h);}
double rect_q1_unit_shift_energy(const RectQ1&c,double L){c.validate();length_valid(L);double value=static_cast<double>((static_cast<long double>(c.y_nodes.back())-c.y_nodes.front())*(static_cast<long double>(c.z_nodes.back())-c.z_nodes.front())/(static_cast<long double>(L)*L));if(!std::isfinite(value)||!(value>0))throw std::invalid_argument("RectQ1: unit energy not representable");return value;}
void rect_q1_graph_h1_evaluate(const RectQ1&c,double L,const std::vector<double>&m,const std::vector<double>&prior,double&phi,std::vector<double>&gradient,ModelHessian&out){auto geometry_=geometry(c,L);if(m.size()!=geometry_.mass.size()||prior.size()!=m.size())throw std::invalid_argument("RectQ1: model/prior size mismatch");std::vector<double>d(m.size());for(size_t i=0;i<m.size();++i){d[i]=m[i]-prior[i];if(!std::isfinite(m[i])||!std::isfinite(prior[i])||!std::isfinite(d[i]))throw std::invalid_argument("RectQ1: nonfinite model/prior");}auto h=assemble(geometry_);long double energy=0;std::vector<long double>g(m.size(),0);
 for(size_t i=0;i<d.size();++i){long double mass=geometry_.mass[i];energy+=mass*d[i]*d[i];g[i]=2*mass*d[i];}for(const auto&e:geometry_.edges){long double delta=static_cast<long double>(d[e.b])-d[e.a],scaled=e.weight*delta;energy+=scaled*delta;g[e.a]-=2*scaled;g[e.b]+=2*scaled;}double value=static_cast<double>(energy);if(!std::isfinite(value))throw std::invalid_argument("RectQ1: nonfinite energy");std::vector<double>grad(g.size());for(size_t i=0;i<g.size();++i){grad[i]=static_cast<double>(g[i]);if(!std::isfinite(grad[i]))throw std::invalid_argument("RectQ1: nonfinite gradient");}phi=value;gradient=std::move(grad);out=std::move(h);
}
}
