// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/ps_control_consistency.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d {
namespace {
using R9=Eigen::Matrix<double,1,9>;
using M9=Eigen::Matrix<double,9,9>;
using Sparse=Eigen::SparseMatrix<double,Eigen::RowMajor>;
struct Parent {
  std::array<int,3>id;
  R9 py=R9::Zero(),pz=R9::Zero();
  M9 h=M9::Zero();
};
const double points[3][2]={{1./6,1./6},{2./3,1./6},{1./6,2./3}};
void rows(const PSControlPatch&p,const Parent&t,double s,double u,R9&dy,R9&dz){
 const double ds[6]={0,1,0,2*s,u,0},dt[6]={0,0,1,0,s,2*u};
 for(int k=0;k<9;++k){double a=0,b=0;for(int i=0;i<6;++i){a+=ds[i]*p.polynomial[i][k];b+=dt[i]*p.polynomial[i][k];}dy[k]=p.grad_s[0]*a+p.grad_t[0]*b-t.py[k];dz[k]=p.grad_s[1]*a+p.grad_t[1]*b-t.pz[k];}
 if(!dy.allFinite()||!dz.allFinite())throw std::overflow_error("nonfinite PS consistency row");
}
ModelHessian csr(const Sparse&a){ModelHessian h;h.n=a.rows();h.row_ptr.assign(a.outerIndexPtr(),a.outerIndexPtr()+h.n+1);h.col.assign(a.innerIndexPtr(),a.innerIndexPtr()+a.nonZeros());h.value.assign(a.valuePtr(),a.valuePtr()+a.nonZeros());for(double v:h.value)if(!std::isfinite(v))throw std::overflow_error("nonfinite PS consistency Hessian");return h;}
}
struct PSControlH1Consistency::Data {
 PSControlBasis basis;
 PSControlH1 h1;
 std::vector<Parent>parents;
 ModelHessian extra,total;
 Data(const PSControlBasis&b,double l,double wy,double wz):basis(b),h1(b,l,wy,wz){}
};
PSControlH1Consistency::PSControlH1Consistency(const PSControlBasis&basis,double length,double wy,double wz){
 auto d=std::make_shared<Data>(basis,length,wy,wz);const auto&m=basis.mesh();d->parents.resize(m.tri.size()/3);
 for(size_t i=0;i<d->parents.size();++i){auto&t=d->parents[i];for(int k=0;k<3;++k)t.id[k]=m.tri[3*i+k];int a=t.id[0],b=t.id[1],c=t.id[2];double ay=m.y[b]-m.y[a],az=m.z[b]-m.z[a],by=m.y[c]-m.y[a],bz=m.z[c]-m.z[a],det=ay*bz-az*by;
  if(det==0||!std::isfinite(det))throw std::invalid_argument("invalid PS consistency parent geometry");
  double gy[3]={(az-bz)/det,bz/det,-az/det},gz[3]={(by-ay)/det,-by/det,ay/det};for(int k=0;k<3;++k)for(int q=0;q<3;++q){t.py[3*k+q]=gy[k]/3;t.pz[3*k+q]=gz[k]/3;}
 }
 for(const auto&p:basis.patches()){auto&t=d->parents.at(p.parent);for(const auto&q:points){R9 y,z;rows(p,t,q[0],q[1],y,z);t.h.noalias()+=(2*p.area/3)*(y.transpose()*y+z.transpose()*z);}}
 if(d->parents.size()>std::numeric_limits<size_t>::max()/81)throw std::overflow_error("PS consistency size overflow");std::vector<Eigen::Triplet<double>>trip;trip.reserve(d->parents.size()*81);
 for(auto&t:d->parents){t.h=(.5*(t.h+t.h.transpose())).eval();for(int i=0;i<9;++i)for(int j=0;j<9;++j)if(t.h(i,j)!=0)trip.emplace_back(3*t.id[i/3]+i%3,3*t.id[j/3]+j%3,t.h(i,j));}
 int n=basis.parameter_count();Sparse extra(n,n);extra.setFromTriplets(trip.begin(),trip.end());extra.makeCompressed();d->extra=csr(extra);ModelHessian h1;d->h1.hessian(h1);trip.clear();trip.reserve(h1.value.size());for(int i=0;i<n;++i)for(int k=h1.row_ptr[i];k<h1.row_ptr[i+1];++k)trip.emplace_back(i,h1.col[k],h1.value[k]);Sparse base(n,n);base.setFromTriplets(trip.begin(),trip.end());Sparse total=base+extra;total.makeCompressed();d->total=csr(total);data_=d;
}
double PSControlH1Consistency::unit_shift_energy()const{return data_->h1.unit_shift_energy();}
void PSControlH1Consistency::hessian(ModelHessian&out)const{out=data_->total;}
void PSControlH1Consistency::evaluate(const std::vector<double>&c,const std::vector<double>&prior,double&phi,std::vector<double>&gradient)const{
 const auto&d=*data_;double h1;std::vector<double>g;d.h1.evaluate(c,prior,h1,g);std::vector<double>delta(c.size());for(size_t i=0;i<c.size();++i)delta[i]=c[i]-prior[i];long double energy=0;
 // Positive, degree-two-exact quadrature avoids cancellation in c^T H c.
 for(const auto&p:d.basis.patches()){const auto&t=d.parents[p.parent];for(const auto&q:points){R9 y,z;rows(p,t,q[0],q[1],y,z);long double a=0,b=0;for(int k=0;k<9;++k){double v=delta[3*p.id[k/3]+k%3];a+=(long double)y[k]*v;b+=(long double)z[k]*v;}energy+=(long double)p.area*(a*a+b*b)/3;}}
 double f=static_cast<double>((long double)h1+energy);if(!std::isfinite(f)||f<0)throw std::overflow_error("nonfinite PS consistency energy");
 for(int i=0;i<d.extra.n;++i){long double sum=g[i];for(int k=d.extra.row_ptr[i];k<d.extra.row_ptr[i+1];++k)sum+=(long double)d.extra.value[k]*delta[d.extra.col[k]];g[i]=static_cast<double>(sum);if(!std::isfinite(g[i]))throw std::overflow_error("nonfinite PS consistency gradient");}phi=f;gradient.swap(g);
}
}
