// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/ps_control_regularization.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d {
namespace {
using M69=Eigen::Matrix<double,6,9>;
using M9=Eigen::Matrix<double,9,9>;
using R9=Eigen::Matrix<double,1,9>;
struct Point {double s,t,weight;};
const std::array<Point,9>& rule(){
 static const auto points=[](){std::array<Point,9>p;const double r=std::sqrt(3./5),x[3]={(1-r)/2,.5,(1+r)/2},w[3]={5./18,4./9,5./18};int k=0;for(int i=0;i<3;++i)for(int j=0;j<3;++j)p[k++]={x[i],(1-x[i])*x[j],2*w[i]*w[j]*(1-x[i])};return p;}();
 return points;
}
void positive(double x,const char*why){if(!(x>0)||!std::isfinite(x))throw std::invalid_argument(why);}
M69 polynomial(const PSControlPatch&p){M69 a;for(int i=0;i<6;++i)for(int j=0;j<9;++j){a(i,j)=p.polynomial[i][j];if(!std::isfinite(a(i,j)))throw std::invalid_argument("nonfinite PS control polynomial");}return a;}
struct Parent {M9 h=M9::Zero();std::array<int,3>id{{-1,-1,-1}};int count=0;};
}
struct PSControlH1::Data {
 explicit Data(const PSControlBasis&b):basis(b){}
 PSControlBasis basis;double inv_l2=0,wy2=0,wz2=0,unit=0;ModelHessian h;
};
PSControlH1::PSControlH1(const PSControlBasis&basis,double length,double wy,double wz){
 positive(length,"invalid PS control H1 length");positive(wy,"invalid PS control H1 y weight");positive(wz,"invalid PS control H1 z weight");auto d=std::make_shared<Data>(basis);double il=1/length;d->inv_l2=il*il;d->wy2=wy*wy;d->wz2=wz*wz;positive(d->inv_l2,"unrepresentable PS control H1 length");positive(d->wy2,"unrepresentable PS control H1 y weight");positive(d->wz2,"unrepresentable PS control H1 z weight");const int n=basis.parameter_count();if(n<=0||basis.mesh().tri.size()%3)throw std::invalid_argument("invalid PS control H1 basis");std::vector<Parent>parents(basis.mesh().tri.size()/3);long double unit=0;
 for(const auto&p:basis.patches()){
  if(p.parent<0||size_t(p.parent)>=parents.size())throw std::invalid_argument("invalid PS control H1 parent");positive(p.area,"invalid PS control H1 micro area");positive(p.area*d->inv_l2,"unrepresentable PS control H1 micro mass");auto&parent=parents[p.parent];for(int k=0;k<3;++k){if(p.id[k]<0||p.id[k]>=basis.vertex_count())throw std::invalid_argument("invalid PS control H1 vertex");if(parent.count&&parent.id[k]!=p.id[k])throw std::invalid_argument("inconsistent PS control parent vertex order");parent.id[k]=p.id[k];}++parent.count;M69 a=polynomial(p);
  for(const auto&q:rule()){
   Eigen::Matrix<double,1,6>v,ds,dt;v<<1,q.s,q.t,q.s*q.s,q.s*q.t,q.t*q.t;ds<<0,1,0,2*q.s,q.t,0;dt<<0,0,1,0,q.s,2*q.t;R9 value=v*a,ys=(p.grad_s[0]*ds+p.grad_t[0]*dt)*a,zs=(p.grad_s[1]*ds+p.grad_t[1]*dt)*a;double scale=2*p.area*q.weight;parent.h.noalias()+=scale*(d->inv_l2*value.transpose()*value+d->wy2*ys.transpose()*ys+d->wz2*zs.transpose()*zs);
  }
  unit+=static_cast<long double>(p.area)*d->inv_l2;
 }
 d->unit=static_cast<double>(unit);positive(d->unit,"invalid PS control H1 unit shift energy");if(parents.size()>std::numeric_limits<size_t>::max()/81)throw std::invalid_argument("PS control H1 size overflow");std::vector<Eigen::Triplet<double>>trip;trip.reserve(parents.size()*81);
 for(auto&p:parents){if(p.count!=6)throw std::invalid_argument("PS control H1 requires six microtriangles per parent");p.h=(.5*(p.h+p.h.transpose())).eval();if(!p.h.allFinite())throw std::invalid_argument("nonfinite PS control H1 assembly");for(int i=0;i<9;++i)for(int j=0;j<9;++j)if(p.h(i,j)!=0)trip.emplace_back(3*p.id[i/3]+i%3,3*p.id[j/3]+j%3,p.h(i,j));}
 Eigen::SparseMatrix<double,Eigen::RowMajor>matrix(n,n);matrix.setFromTriplets(trip.begin(),trip.end());matrix.makeCompressed();d->h.n=n;d->h.row_ptr.assign(matrix.outerIndexPtr(),matrix.outerIndexPtr()+n+1);d->h.col.assign(matrix.innerIndexPtr(),matrix.innerIndexPtr()+matrix.nonZeros());d->h.value.assign(matrix.valuePtr(),matrix.valuePtr()+matrix.nonZeros());for(double x:d->h.value)if(!std::isfinite(x))throw std::invalid_argument("nonfinite PS control H1 global matrix");data_=d;
}
double PSControlH1::unit_shift_energy()const{return data_->unit;}
void PSControlH1::hessian(ModelHessian&out)const{out=data_->h;}
void PSControlH1::evaluate(const std::vector<double>&c,const std::vector<double>&prior,double&phi,std::vector<double>&gradient)const{
 const auto&d=*data_;if(c.size()!=size_t(d.h.n)||prior.size()!=c.size())throw std::invalid_argument("PS control H1 model/prior size");std::vector<double>delta(c.size());for(size_t i=0;i<c.size();++i){if(!std::isfinite(c[i])||!std::isfinite(prior[i]))throw std::invalid_argument("nonfinite PS control H1 model/prior");delta[i]=c[i]-prior[i];if(!std::isfinite(delta[i]))throw std::invalid_argument("unrepresentable PS control H1 difference");}
 // Positive quadrature evaluates the physical energy without cancellation in
 // delta^T H delta. The fixed 3x3 Duffy rule is exact for degree-four products.
 long double energy=0;
 for(const auto&p:d.basis.patches()){
  std::array<long double,6>a{{0,0,0,0,0,0}};for(int i=0;i<6;++i)for(int k=0;k<9;++k)a[i]+=static_cast<long double>(p.polynomial[i][k])*delta[3*p.id[k/3]+k%3];
  for(const auto&q:rule()){
   long double s=q.s,t=q.t,value=a[0]+s*a[1]+t*a[2]+s*s*a[3]+s*t*a[4]+t*t*a[5],ds=a[1]+2*s*a[3]+t*a[4],dt=a[2]+s*a[4]+2*t*a[5],y=p.grad_s[0]*ds+p.grad_t[0]*dt,z=p.grad_s[1]*ds+p.grad_t[1]*dt;energy+=static_cast<long double>(p.area)*q.weight*(d.inv_l2*value*value+d.wy2*y*y+d.wz2*z*z);
  }
 }
 double result=static_cast<double>(energy);if(!std::isfinite(result)||result<0)throw std::overflow_error("unrepresentable PS control H1 energy");std::vector<double>g(c.size());for(int i=0;i<d.h.n;++i){long double sum=0;for(int k=d.h.row_ptr[i];k<d.h.row_ptr[i+1];++k)sum+=static_cast<long double>(d.h.value[k])*delta[d.h.col[k]];g[i]=static_cast<double>(sum);if(!std::isfinite(g[i]))throw std::overflow_error("unrepresentable PS control H1 gradient");}phi=result;gradient.swap(g);
}
}
