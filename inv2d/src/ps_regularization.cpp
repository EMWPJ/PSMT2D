// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/ps_regularization.hpp"
#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
namespace inv2d {
namespace {
using V9=Eigen::Matrix<double,9,1>;
using M9=Eigen::Matrix<double,9,9>;
using M69=Eigen::Matrix<double,6,9>;
using M39=Eigen::Matrix<double,3,9>;
using M6=Eigen::Matrix<double,6,6>;
using V6=Eigen::Matrix<double,6,1>;
using V3=Eigen::Matrix<double,3,1>;
struct Patch {double area; M39 x,z;std::shared_ptr<M39> hessian;};
struct Parent {
 std::vector<int> node,position;
 Eigen::Matrix<double,9,Eigen::Dynamic> pull;
 std::vector<Patch> patch;
 M9 mass=M9::Zero(),smooth=M9::Zero(),smooth_y=M9::Zero(),smooth_z=M9::Zero();
 std::unique_ptr<M9> curvature;
 double diameter_squared=0;
};
struct Q {V3 b;double weight;};
double fact(int n){double f=1;for(int i=2;i<=n;++i)f*=i;return f;}
double moment(int a,int b){return 2*fact(a)*fact(b)/fact(a+b+2);}
void product(const ModelHessian&h,const std::vector<double>&x,std::vector<double>&out){
 out.assign(x.size(),0);for(int i=0;i<h.n;++i)for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k)out[i]+=h.value[k]*x[h.col[k]];
}
std::vector<Q> quadrature(int n){
 if(n<2||n>256)throw std::invalid_argument("PS quadrature validation order outside [2,256]");
 std::vector<double>x(n),w(n);
 for(int i=0;i<(n+1)/2;++i){
  double z=std::cos(3.1415926535897932384626433832795*(i+.75)/(n+.5)),deriv=0;
  for(int repeat=0;repeat<100;++repeat){double p=1,p0=0;
   for(int k=1;k<=n;++k){double old=p;p=((2*k-1)*z*p-(k-1)*p0)/k;p0=old;}
   deriv=n*(z*p-p0)/(z*z-1);double next=z-p/deriv;
   if(std::abs(next-z)<4*std::numeric_limits<double>::epsilon()){z=next;break;}z=next;
  }
  double p=1,p0=0;for(int k=1;k<=n;++k){double old=p;p=((2*k-1)*z*p-(k-1)*p0)/k;p0=old;}
  deriv=n*(z*p-p0)/(z*z-1);double weight=1/((1-z*z)*deriv*deriv);
  x[i]=(1-z)/2;x[n-1-i]=(1+z)/2;w[i]=w[n-1-i]=weight;
 }
 std::vector<Q> out;out.reserve(n*n);
 for(int i=0;i<n;++i)for(int j=0;j<n;++j){Q q;q.b<<1,x[i],(1-x[i])*x[j];q.weight=2*(1-x[i])*w[i]*w[j];out.push_back(q);}return out;
}
struct Integral {
 double energy=0;V6 g=V6::Zero();M6 h=M6::Zero();
 void add(const Integral&other){energy+=other.energy;g+=other.g;h+=other.h;}
};
Integral integrate_rule(const V3&cx,const V3&cz,const std::array<Eigen::Vector2d,3>&v,const std::vector<Q>&rule,PSGradientPenalty penalty) {
 Integral out;const auto ba=v[1]-v[0],ca=v[2]-v[0];const double area_fraction=std::abs(ba.x()*ca.y()-ba.y()*ca.x());
 for(const auto&point:rule){Eigen::Vector2d st=v[0]+point.b[1]*ba+point.b[2]*ca;V3 b;b<<1,st.x(),st.y();
  double x=cx.dot(b),z=cz.dot(b),r=std::hypot(x,z),s=std::hypot(1.,r),is=1/s,w=area_fraction*point.weight;
  if(penalty==PSGradientPenalty::Support){
   // Use reciprocal form for large slopes to prevent r*r overflow, and cancellation-free form for small slopes.
   const double loss=r<1?r*r/(1+r*r):1/(1+(1/r)*(1/r));
   const double weight=is*is*is*is;
   out.energy+=w*loss;
   const double grad_weight=is*is*is;
   out.g.head<3>().noalias()+=w*((x*is)*grad_weight)*b;
   out.g.tail<3>().noalias()+=w*((z*is)*grad_weight)*b;
   // psi(q) is concave in q; its tangent yields a global quadratic majorizer (not the exact Hessian).
   out.h.topLeftCorner<3,3>().noalias()+=w*weight*(b*b.transpose());
   out.h.bottomRightCorner<3,3>().noalias()+=w*weight*(b*b.transpose());
  }else{
   out.energy+=w*(r<1?2*r*(r/(s+1)):2*(s-1));
   out.g.head<3>().noalias()+=w*(x*is)*b;out.g.tail<3>().noalias()+=w*(z*is)*b;
   if(penalty==PSGradientPenalty::SoftL1Majorizer){
    // 2(sqrt(1+q)-1) is concave in q: its tangent gives a global
    // quadratic upper bound with weight 1/sqrt(1+q_current).
    out.h.topLeftCorner<3,3>().noalias()+=w*is*(b*b.transpose());
    out.h.bottomRightCorner<3,3>().noalias()+=w*is*(b*b.transpose());
   }else{
    double ux=r>0?x/r:1,uz=r>0?z/r:0;V6 par,perp;par<<ux*b,uz*b;perp<<-uz*b,ux*b;
    out.h.selfadjointView<Eigen::Lower>().rankUpdate(par,w*is*is*is);
    out.h.selfadjointView<Eigen::Lower>().rankUpdate(perp,w*is);
   }
  }
 }
 return out;
}
Integral adaptive_integral(const V3&cx,const V3&cz,const std::array<Eigen::Vector2d,3>&v,
                           const std::vector<Q>&low,const std::vector<Q>&high,double tol,PSGradientPenalty penalty,int depth=0) {
 Integral hi=integrate_rule(cx,cz,v,high,penalty),lo=integrate_rule(cx,cz,v,low,penalty);
 const double tiny=std::numeric_limits<double>::min();
 const double e=std::abs(hi.energy-lo.energy)/std::max(std::abs(hi.energy),tiny);
 const double g=(hi.g-lo.g).norm()/std::max(hi.g.norm(),tiny);
 const double h=(hi.h-lo.h).norm()/std::max(hi.h.norm(),tiny);
 if(std::max(e,std::max(g,h))<=tol)return hi;
 if(depth>=std::numeric_limits<double>::digits)throw std::runtime_error("PS nonlinear quadrature reached coordinate roundoff");
 const Eigen::Vector2d ab=(v[0]+v[1])/2,ac=(v[0]+v[2])/2,bc=(v[1]+v[2])/2;
 Integral out;out.add(adaptive_integral(cx,cz,{{v[0],ab,ac}},low,high,tol,penalty,depth+1));
 out.add(adaptive_integral(cx,cz,{{ab,v[1],bc}},low,high,tol,penalty,depth+1));
 out.add(adaptive_integral(cx,cz,{{ac,bc,v[2]}},low,high,tol,penalty,depth+1));
 out.add(adaptive_integral(cx,cz,{{ab,bc,ac}},low,high,tol,penalty,depth+1));return out;
}
// Geometry-only weighted mass moments in the production PS microtriangle.
// Positive fixed-order quadrature weights preserve PSD and avoid adaptive stalls
// across C0 topographic polyline kinks; cache once before optimization.
struct SurveyMass {
 const PSSurveyDomain& survey; double length,zmax;
 const std::vector<Q>& quad;
 Eigen::Vector2d origin,axis_s,axis_t;
 double weight(const Eigen::Vector2d&point)const {
  const auto&x=survey.survey_x;const auto&z=survey.survey_z;
  double surface;
  if(point.x()<=x.front())surface=z.front();
  else if(point.x()>=x.back())surface=z.back();
  else {size_t j=std::upper_bound(x.begin(),x.end(),point.x())-x.begin();
   double fraction=(point.x()-x[j-1])/(x[j]-x[j-1]);surface=z[j-1]+fraction*(z[j]-z[j-1]);}
  const double dx=std::max({0.,x.front()-point.x(),point.x()-x.back()})/length;
  const double depth=std::max(0.,point.y()-surface)/length;
  const double radius=std::hypot(1.,std::hypot(dx,depth));
  const double inverse=1/radius;return inverse*inverse*inverse*inverse;
 }
 Eigen::Vector2d physical(const Eigen::Vector2d&st)const{return origin+st.x()*axis_s+st.y()*axis_t;}
 M6 rule(const std::array<Eigen::Vector2d,3>&v,const std::vector<Q>&quadrature)const {
  M6 result=M6::Zero();const auto ab=v[1]-v[0],ac=v[2]-v[0];
  double fraction=std::abs(ab.x()*ac.y()-ab.y()*ac.x());
  for(const auto&q:quadrature){auto st=v[0]+q.b[1]*ab+q.b[2]*ac;double ss=st.x(),tt=st.y();
   V6 basis;basis<<1,ss,tt,ss*ss,ss*tt,tt*tt;
   result.selfadjointView<Eigen::Lower>().rankUpdate(basis,fraction*q.weight*weight(physical(st)));}
  return result.selfadjointView<Eigen::Lower>();
 }
 M6 integral(const std::array<Eigen::Vector2d,3>&v,int depth=0)const {
  // An a-priori geometry bound splits only vast outer extension triangles
  // that are wider than their distance scale to the survey; fixed-order
  // quadrature evaluates every resolved microtriangle in O(1) time.
  Eigen::Vector2d minimum=physical(v[0]),maximum=minimum;
  for(int i=1;i<3;++i){auto point=physical(v[i]);minimum=minimum.cwiseMin(point);maximum=maximum.cwiseMax(point);}
  const double dx=std::max({0.,survey.survey_x.front()-maximum.x(),minimum.x()-survey.survey_x.back()});
  const double dz=std::max(0.,minimum.y()-zmax);
  const bool resolved=(maximum-minimum).norm()<=std::hypot(length,std::hypot(dx,dz));
  if(resolved||depth>=3)return rule(v,quad);
  const Eigen::Vector2d ab=(v[0]+v[1])/2,ac=(v[0]+v[2])/2,bc=(v[1]+v[2])/2;
  return integral({{v[0],ab,ac}},depth+1)+integral({{ab,v[1],bc}},depth+1)+
         integral({{ac,bc,v[2]}},depth+1)+integral({{ab,bc,ac}},depth+1);
 }
};
void add_local(ModelHessian&out,const Parent&p,const M9&h){
 const Eigen::MatrixXd a=p.pull.transpose()*h*p.pull;const size_t n=p.node.size();
 for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j)out.value[p.position[i*n+j]]+=a(i,j);
}
void finite(double x){if(!std::isfinite(x))throw std::overflow_error("PS regularization nonfinite arithmetic");}
}
struct PSRegularization::Data {
 int n;double inv_l2,unit_energy=0,tolerance=std::sqrt(std::numeric_limits<double>::epsilon());std::vector<Parent> parent;std::vector<Q> quad,low,high;
 ModelHessian mass,smooth,stabilized;bool micro_hessians=false;
};
PSRegularization::PSRegularization(const Mesh&mesh,double length,double wy,double wz,int order,const PSSurveyDomain*survey,bool build_curvature,PSCurvatureScale curvature_scale,bool cache_micro_hessians):data_(new Data){
 if(!(length>0)||!std::isfinite(length)||!(wy>0)||!std::isfinite(wy)||!(wz>0)||!std::isfinite(wz))throw std::invalid_argument("PS regularization invalid scale");
 if(mesh.y.size()!=mesh.z.size()||mesh.y.size()>static_cast<size_t>(std::numeric_limits<int>::max())||mesh.tri.size()%3)throw std::invalid_argument("PS regularization mesh sizes");
 if(survey){
  if(survey->survey_x.size()<2||survey->survey_x.size()!=survey->survey_z.size())throw std::invalid_argument("PS survey requires matching station chains");
  for(size_t i=0;i<survey->survey_x.size();++i)
   if(!std::isfinite(survey->survey_x[i])||!std::isfinite(survey->survey_z[i])||(i&&survey->survey_x[i]<=survey->survey_x[i-1]))
    throw std::invalid_argument("PS survey chain must be finite and strictly increasing");
 }
 Data&d=*data_;d.micro_hessians=cache_micro_hessians;d.n=static_cast<int>(mesh.y.size());d.inv_l2=1/(length*length);finite(d.inv_l2);if(!(d.inv_l2>0))throw std::invalid_argument("PS regularization scale underflow");
 for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i]))throw std::invalid_argument("PS mesh nonfinite coordinate");
 for(int id:mesh.tri)if(id<0||id>=d.n)throw std::invalid_argument("PS node id");
 const int nt=mesh.tri.size()/3;d.parent.resize(nt);
 if(order==0||order==-1){d.low=quadrature(4);d.high=quadrature(8);if(order==-1)d.tolerance=std::pow(std::numeric_limits<double>::epsilon(),2./3.);}else d.quad=quadrature(order);
 std::vector<std::vector<GradientColumn>> jac;gradient_jacobian(mesh,jac);
 std::vector<std::set<int>> pattern(d.n);
 for(int t=0;t<nt;++t){Parent&p=d.parent[t];std::map<int,V9>cols;
  if(build_curvature)p.curvature.reset(new M9(M9::Zero()));
  if(build_curvature&&curvature_scale==PSCurvatureScale::SurveyLength)p.diameter_squared=length*length;
  if(build_curvature&&curvature_scale==PSCurvatureScale::MeshDiameter)for(int k=0;k<3;++k){const int i=mesh.tri[3*t+k],j=mesh.tri[3*t+(k+1)%3];
   const double x=mesh.y[i]-mesh.y[j],z=mesh.z[i]-mesh.z[j];
   p.diameter_squared=std::max(p.diameter_squared,x*x+z*z);}
  auto get=[&](int i)->V9&{auto it=cols.find(i);if(it==cols.end())it=cols.emplace(i,V9::Zero()).first;return it->second;};
  for(int a=0;a<3;++a){int id=mesh.tri[3*t+a];if(id<0||id>=d.n)throw std::invalid_argument("PS node id");get(id)[a]+=1;
   for(const auto&c:jac[id]){get(c.index)[3+2*a]+=c.dgy;get(c.index)[4+2*a]+=c.dgz;}}
  p.pull.resize(9,cols.size());int k=0;for(const auto&c:cols){p.node.push_back(c.first);p.pull.col(k++)=c.second;}
  for(int i:p.node)pattern[i].insert(p.node.begin(),p.node.end());
 }
 d.mass.n=d.n;d.mass.row_ptr.resize(d.n+1);for(int i=0;i<d.n;++i){d.mass.row_ptr[i]=d.mass.col.size();d.mass.col.insert(d.mass.col.end(),pattern[i].begin(),pattern[i].end());}d.mass.row_ptr[d.n]=d.mass.col.size();d.mass.value.assign(d.mass.col.size(),0);d.smooth=d.mass;
 for(auto&p:d.parent){size_t n=p.node.size();p.position.resize(n*n);for(size_t i=0;i<n;++i)for(size_t j=0;j<n;++j){int row=p.node[i];auto b=d.mass.col.begin()+d.mass.row_ptr[row],e=d.mass.col.begin()+d.mass.row_ptr[row+1];p.position[i*n+j]=std::lower_bound(b,e,p.node[j])-d.mass.col.begin();}}
 // The production Field alone constructs the six microtriangles and their local polynomial basis.
 std::vector<double>zero(d.n,0);Field field(mesh,zero,zero,zero);auto patches=field.local_patches();
 if(patches.size()!=static_cast<size_t>(nt)*6)throw std::invalid_argument("PS regularization degenerate triangle");
 const int ex[6]={0,1,0,2,1,0},ez[6]={0,0,1,0,1,2};M6 gram;
 for(int i=0;i<6;++i)for(int j=0;j<6;++j)gram(i,j)=moment(ex[i]+ex[j],ez[i]+ez[j]);
 Eigen::Matrix3d gram3;for(int i=0;i<3;++i)for(int j=0;j<3;++j)gram3(i,j)=moment(ex[i]+ex[j],ez[i]+ez[j]);
 const auto mass_quad=survey?(d.quad.empty()?quadrature(4):d.quad):std::vector<Q>{};
 const double survey_zmax=survey?*std::max_element(survey->survey_z.begin(),survey->survey_z.end()):0.0;
 for(const auto&raw:patches){Parent&p=d.parent[raw.parent];M69 a;for(int i=0;i<6;++i)for(int j=0;j<9;++j)a(i,j)=raw.polynomial[i][j];
  M39 s,t;s.row(0)=a.row(1);s.row(1)=2*a.row(3);s.row(2)=a.row(4);t.row(0)=a.row(2);t.row(1)=a.row(4);t.row(2)=2*a.row(5);
  Patch q;q.area=raw.area;q.x=length*wy*(raw.ds[0]*s+raw.dt[0]*t);q.z=length*wz*(raw.ds[1]*s+raw.dt[1]*t);
  const double scale=2*q.area*d.inv_l2;
  if(survey){
   const double det=raw.ds[0]*raw.dt[1]-raw.ds[1]*raw.dt[0];
   SurveyMass integration{*survey,length,survey_zmax,mass_quad,
    Eigen::Vector2d(raw.origin[0],raw.origin[1]),Eigen::Vector2d(raw.dt[1]/det,-raw.dt[0]/det),Eigen::Vector2d(-raw.ds[1]/det,raw.ds[0]/det)};
   const M6 weighted=integration.integral({{{0,0},{1,0},{0,1}}});
   p.mass.noalias()+=scale*a.transpose()*weighted*a;
   d.unit_energy+=q.area*d.inv_l2*weighted(0,0);
  }else {p.mass.noalias()+=scale*a.transpose()*gram*a;d.unit_energy+=q.area*d.inv_l2;}
  const M9 sy_loc=scale*(q.x.transpose()*gram3*q.x);
  const M9 sz_loc=scale*(q.z.transpose()*gram3*q.z);
  p.smooth_y.noalias()+=sy_loc;
  p.smooth_z.noalias()+=sz_loc;
  p.smooth.noalias()+=sy_loc+sz_loc;
  // The PS polynomial is quadratic on each microtriangle, so its Hessian
  // is constant. Frobenius norm includes 2*d_xz^2 and is rotation invariant.
  if(build_curvature||cache_micro_hessians){const double sx=raw.ds[0],sz=raw.ds[1],tx=raw.dt[0],tz=raw.dt[1];
  Eigen::Matrix<double,1,9> xx=2*wy*wy*(sx*sx*a.row(3)+sx*tx*a.row(4)+tx*tx*a.row(5));
  Eigen::Matrix<double,1,9> zz=2*wz*wz*(sz*sz*a.row(3)+sz*tz*a.row(4)+tz*tz*a.row(5));
  Eigen::Matrix<double,1,9> xz=wy*wz*(2*sx*sz*a.row(3)+(sx*tz+sz*tx)*a.row(4)+2*tx*tz*a.row(5));
  if(build_curvature)p.curvature->noalias()+=2*q.area*p.diameter_squared*(xx.transpose()*xx+2*xz.transpose()*xz+zz.transpose()*zz);
  if(cache_micro_hessians){q.hessian=std::make_shared<M39>();q.hessian->row(0)=length*length*xx;q.hessian->row(1)=length*length*std::sqrt(2.)*xz;q.hessian->row(2)=length*length*zz;}}
  p.patch.push_back(std::move(q));
 }
 if(build_curvature)d.stabilized=d.mass;
 for(auto&p:d.parent){add_local(d.mass,p,p.mass);add_local(d.smooth,p,p.mass+p.smooth);
  if(build_curvature){add_local(d.stabilized,p,p.mass+p.smooth+*p.curvature);}}
 for(double v:d.mass.value)finite(v);for(double v:d.smooth.value)finite(v);for(double v:d.stabilized.value)finite(v);
}
PSRegularization::~PSRegularization()=default;
double PSRegularization::unit_shift_energy()const{
 double energy=data_->unit_energy;if(!(energy>0)||!std::isfinite(energy))throw std::runtime_error("PS unit-shift mass is not positive finite");return energy;
}
void PSRegularization::smooth_hessian(ModelHessian&h)const{h=data_->smooth;}
void PSRegularization::roughness_hessian(ModelHessian& h) const {
 h=data_->mass;
 std::fill(h.value.begin(),h.value.end(),0.);
 for(const auto& p:data_->parent)add_local(h,p,p.smooth);
}
void PSRegularization::stabilized_hessian(ModelHessian&h)const{
 if(data_->stabilized.n!=data_->n)throw std::logic_error("PS curvature matrix was not requested at initialization");
 h=data_->stabilized;
}
void PSRegularization::weighted_hessian(ModelHessian& h, const std::vector<double>& tri_weights,
                                        double alpha_mass, double h2_scale,
                                        const std::vector<double>& mass_weights,
                                        const std::vector<double>& y_scale) const {
 const Data& d = *data_;
 if (!tri_weights.empty() && tri_weights.size() != d.parent.size()) {
  throw std::invalid_argument("PS weighted_hessian triangle weight size mismatch");
 }
 if (!mass_weights.empty() && mass_weights.size() != d.parent.size()) {
  throw std::invalid_argument("PS weighted_hessian mass weight size mismatch");
 }
 if (!y_scale.empty() && y_scale.size() != d.parent.size()) {
  throw std::invalid_argument("PS weighted_hessian y_scale weight size mismatch");
 }
 h = d.mass;
 std::fill(h.value.begin(), h.value.end(), 0.0);
 for (size_t t = 0; t < d.parent.size(); ++t) {
  const Parent& p = d.parent[t];
  const double w = tri_weights.empty() ? 1.0 : tri_weights[t];
  const double mw = mass_weights.empty() ? 1.0 : mass_weights[t];
  const double sy = y_scale.empty() ? 1.0 : y_scale[t];
  if (!(sy > 0.0) || !std::isfinite(sy)) {
   throw std::invalid_argument("PS weighted_hessian y_scale must be positive finite");
  }
  M9 loc = (alpha_mass * mw) * p.mass + (w * sy) * p.smooth_y + w * p.smooth_z;
  if (h2_scale > 0.0 && p.curvature) {
   loc.noalias() += (w * h2_scale) * (*p.curvature);
  }
  add_local(h, p, loc);
 }
 for (double v : h.value) finite(v);
}
void PSRegularization::evaluate_bounded_h2(
    const ModelHessian& base_hessian, const std::vector<double>& tri_weights,
    double h2_scale, double tau, const std::vector<double>& m,
    const std::vector<double>& prior, double& phi, std::vector<double>& grad,
    ModelHessian& hessian, bool with_hessian) const {
 const Data& d = *data_;
 if (m.size() != static_cast<size_t>(d.n) || prior.size() != m.size()) {
  throw std::invalid_argument("PS bounded_h2 model sizes");
 }
 if (!tri_weights.empty() && tri_weights.size() != d.parent.size()) {
  throw std::invalid_argument("PS bounded_h2 triangle weight size mismatch");
 }
 if (!(tau > 0.0) || !std::isfinite(tau)) {
  throw std::invalid_argument("PS bounded_h2 tau must be positive finite");
 }
 std::vector<double> delta(m.size());
 for (size_t i = 0; i < m.size(); ++i) {
  finite(m[i]); finite(prior[i]);
  delta[i] = m[i] - prior[i];
  finite(delta[i]);
 }
 product(base_hessian, delta, grad);
 long double sum = 0.0L;
 for (size_t i = 0; i < delta.size(); ++i) sum += 0.5L * delta[i] * grad[i];
 phi = static_cast<double>(sum);
 if (with_hessian) hessian = base_hessian;

 if (!(h2_scale > 0.0)) {
  finite(phi);
  for (double v : grad) finite(v);
  return;
 }

 const double tau2 = tau * tau;
 for (size_t t = 0; t < d.parent.size(); ++t) {
  const Parent& p = d.parent[t];
  if (!p.curvature) continue;
  const double w = tri_weights.empty() ? 1.0 : tri_weights[t];
  if (!(w > 0.0)) continue;
  double tri_area = 0.0;
  for (const auto& q : p.patch) tri_area += q.area;
  const double e_cap = tau2 * tri_area * d.inv_l2;
  if (!(e_cap > 0.0)) continue;

  Eigen::VectorXd values(p.node.size());
  for (size_t i = 0; i < p.node.size(); ++i) values[i] = delta[p.node[i]];
  const V9 local = p.pull * values;

  const M9 A = (w * h2_scale) * (*p.curvature);
  const V9 Al = A * local;
  const double e_loc = std::max(0.0, 0.5 * local.dot(Al));
  const double cap = std::max(1.0, w) * e_cap;
  const double u = e_loc / cap;
  const double inv1u = 1.0 / (1.0 + u);
  const double weight = inv1u * inv1u;
  phi += e_loc * inv1u;
  const Eigen::VectorXd pulled = p.pull.transpose() * (weight * Al);
  for (size_t i = 0; i < p.node.size(); ++i) grad[p.node[i]] += pulled[i];
  if (with_hessian) add_local(hessian, p, weight * A);
 }
 finite(phi);
 for (double v : grad) finite(v);
 if (with_hessian) for (double v : hessian.value) finite(v);
}
void PSRegularization::evaluate_edge_preserving(
    const ModelHessian& mass_hessian, const std::vector<double>& tri_weights,
    const std::vector<double>& y_scale, double grad_tau, double h2_scale,
    double h2_tau, const std::vector<double>& m, const std::vector<double>& prior,
    double& phi, std::vector<double>& grad, ModelHessian& hessian, bool with_hessian) const {
 const Data& d = *data_;
 if (m.size() != static_cast<size_t>(d.n) || prior.size() != m.size()) {
  throw std::invalid_argument("PS edge_preserving model sizes");
 }
 if (!tri_weights.empty() && tri_weights.size() != d.parent.size()) {
  throw std::invalid_argument("PS edge_preserving triangle weight size mismatch");
 }
 if (!y_scale.empty() && y_scale.size() != d.parent.size()) {
  throw std::invalid_argument("PS edge_preserving y_scale size mismatch");
 }
 if (!(grad_tau > 0.0) || !std::isfinite(grad_tau)) {
  throw std::invalid_argument("PS edge_preserving grad_tau must be positive finite");
 }
 std::vector<double> delta(m.size());
 for (size_t i = 0; i < m.size(); ++i) {
  finite(m[i]); finite(prior[i]);
  delta[i] = m[i] - prior[i];
  finite(delta[i]);
 }
 product(mass_hessian, delta, grad);
 long double sum = 0.0L;
 for (size_t i = 0; i < delta.size(); ++i) sum += 0.5L * delta[i] * grad[i];
 phi = static_cast<double>(sum);
 if (with_hessian) hessian = mass_hessian;

 const double gtau2 = grad_tau * grad_tau;
 const double h2tau2 = (h2_tau > 0.0 && std::isfinite(h2_tau)) ? (h2_tau * h2_tau) : 0.0;
 const bool sep_tv = []() {
  const char* raw = std::getenv("PSMT2D_AMR_SEP_TV");
  return !(raw && raw[0] == '0' && raw[1] == '\0');
 }();
 for (size_t t = 0; t < d.parent.size(); ++t) {
  const Parent& p = d.parent[t];
  const double w = tri_weights.empty() ? 1.0 : tri_weights[t];
  if (!(w > 0.0)) continue;
  const double sy = y_scale.empty() ? 1.0 : y_scale[t];
  double tri_area = 0.0;
  for (const auto& q : p.patch) tri_area += q.area;
  const double area_norm = tri_area * d.inv_l2;
  if (!(area_norm > 0.0)) continue;

  Eigen::VectorXd values(p.node.size());
  for (size_t i = 0; i < p.node.size(); ++i) values[i] = delta[p.node[i]];
  const V9 local = p.pull * values;

  V9 g_loc = V9::Zero();
  M9 H_loc = M9::Zero();
  const double cap_g = gtau2 * area_norm;
  if (sep_tv) {
    // Strictly convex separable anisotropic Huber-TV:
    //   w_t * [ sy * psi(e_y / cap_g) + psi(e_z / cap_g) ]
    // Allows sharp horizontal interfaces (large |dm/dz|) without weakening
    // lateral smoothness (sy), and sharp vertical walls (large |dm/dy|)
    // without breaking vertical continuity inside conductive prisms.
    const V9 Gyl = p.smooth_y * local;
    const V9 Gzl = p.smooth_z * local;
    const double e_y = std::max(0.0, 0.5 * local.dot(Gyl));
    const double e_z = std::max(0.0, 0.5 * local.dot(Gzl));
    const double s_y = std::sqrt(1.0 + e_y / cap_g);
    const double s_z = std::sqrt(1.0 + e_z / cap_g);
    const double wy_g = (w * sy) / s_y;
    const double wz_g = w / s_z;
    phi += (w * sy) * (2.0 * e_y / (s_y + 1.0)) + w * (2.0 * e_z / (s_z + 1.0));
    g_loc.noalias() = wy_g * Gyl + wz_g * Gzl;
    if (with_hessian) H_loc.noalias() = wy_g * p.smooth_y + wz_g * p.smooth_z;
  } else {
    const M9 G = sy * p.smooth_y + p.smooth_z;
    const V9 Gl = G * local;
    const double e_g = std::max(0.0, 0.5 * local.dot(Gl));
    const double s_g = std::sqrt(1.0 + e_g / cap_g);
    const double w_g = w / s_g;
    phi += w * (2.0 * e_g / (s_g + 1.0));
    g_loc = w_g * Gl;
    if (with_hessian) H_loc.noalias() = w_g * G;
  }

  if (h2_scale > 0.0 && p.curvature) {
   const M9 A = (w * h2_scale) * (*p.curvature);
   const V9 Al = A * local;
   if (h2tau2 > 0.0) {
    const double e_h2 = std::max(0.0, 0.5 * local.dot(Al));
    const double cap_h2 = std::max(1.0, w) * h2tau2 * area_norm;
    const double u_h2 = e_h2 / cap_h2;
    const double inv1u = 1.0 / (1.0 + u_h2);
    const double w_h2 = inv1u * inv1u;
    phi += e_h2 * inv1u;
    g_loc.noalias() += w_h2 * Al;
    if (with_hessian) H_loc.noalias() += w_h2 * A;
   } else {
    phi += 0.5 * local.dot(Al);
    g_loc.noalias() += Al;
    if (with_hessian) H_loc.noalias() += A;
   }
  }
  const Eigen::VectorXd pulled = p.pull.transpose() * g_loc;
  for (size_t i = 0; i < p.node.size(); ++i) grad[p.node[i]] += pulled[i];
  if (with_hessian) add_local(hessian, p, H_loc);
 }
 finite(phi);
 for (double v : grad) finite(v);
 if (with_hessian) for (double v : hessian.value) finite(v);
}
void PSRegularization::evaluate(const std::vector<double>&m,const std::vector<double>&prior,bool soft,double&phi,std::vector<double>&grad,ModelHessian&h,bool with_hessian)const{
 evaluate(m,prior,soft?PSGradientPenalty::SoftL1:PSGradientPenalty::Squared,phi,grad,h,with_hessian);
}
void PSRegularization::evaluate(const std::vector<double>&m,const std::vector<double>&prior,PSGradientPenalty penalty,double&phi,std::vector<double>&grad,ModelHessian&h,bool with_hessian)const{
 if(penalty!=PSGradientPenalty::Squared&&penalty!=PSGradientPenalty::SquaredWithCurvature&&penalty!=PSGradientPenalty::SoftL1&&penalty!=PSGradientPenalty::Support&&penalty!=PSGradientPenalty::SoftL1Majorizer&&penalty!=PSGradientPenalty::RobustCurvature)throw std::invalid_argument("PS regularization invalid gradient penalty");
 const bool robust=penalty==PSGradientPenalty::RobustCurvature;
 if(robust&&!data_->micro_hessians)throw std::logic_error("PS micro Hessians were not requested at initialization");
 const bool nonlinear=penalty==PSGradientPenalty::SoftL1||penalty==PSGradientPenalty::Support||penalty==PSGradientPenalty::SoftL1Majorizer;
 if(penalty==PSGradientPenalty::SquaredWithCurvature&&data_->stabilized.n!=data_->n)throw std::logic_error("PS curvature matrix not initialized");
 const Data&d=*data_;if(m.size()!=static_cast<size_t>(d.n)||prior.size()!=m.size())throw std::invalid_argument("PS regularization model sizes");std::vector<double>delta(m.size());for(size_t i=0;i<m.size();++i){finite(m[i]);finite(prior[i]);delta[i]=m[i]-prior[i];finite(delta[i]);}
 const ModelHessian& matrix=nonlinear?d.mass:penalty==PSGradientPenalty::SquaredWithCurvature?d.stabilized:d.smooth;
 product(matrix,delta,grad);long double sum=0;for(size_t i=0;i<delta.size();++i)sum+=.5L*delta[i]*grad[i];phi=static_cast<double>(sum);
 if(with_hessian)h=matrix;
 if(!nonlinear&&!robust){finite(phi);return;}
 for(const auto&p:d.parent){Eigen::VectorXd values(p.node.size());for(size_t i=0;i<p.node.size();++i)values[i]=delta[p.node[i]];V9 local=p.pull*values;V9 g=V9::Zero();M9 local_h=M9::Zero();
  for(const auto&q:p.patch){V3 cx=q.x*local,cz=q.z*local;
   if(robust){
    const M39&c=*q.hessian;V3 v=c*local;const double radius=std::hypot(v[0],std::hypot(v[1],v[2])),s=std::hypot(1.,radius),is=1/s,scale=q.area*d.inv_l2;
    phi+=scale*(radius<1?2*radius*(radius/(s+1)):2*(s-1));
    g.noalias()+=2*scale*c.transpose()*(v*is);
    if(with_hessian){
     V3 u=radius>0?V3(v/radius):V3(1,0,0);int axis=0;u.cwiseAbs().minCoeff(&axis);V3 e=V3::Zero();e[axis]=1;
     V3 first=u.cross(e).normalized(),second=u.cross(first);double root=std::sqrt(is);
     V9 parallel=c.transpose()*u*(root*is),a=c.transpose()*first*root,b=c.transpose()*second*root;
     local_h.noalias()+=2*scale*(parallel*parallel.transpose()+a*a.transpose()+b*b.transpose());
    }
    continue;
   }
   const std::array<Eigen::Vector2d,3> reference={{{0,0},{1,0},{0,1}}};
   // Objective, gradient, and search curvature (SoftL1 Hessian / Support majorizer)
   // share the same adaptive quadrature nodes regardless of output flags.
   Integral integral=d.quad.empty()?adaptive_integral(cx,cz,reference,d.low,d.high,d.tolerance,penalty):integrate_rule(cx,cz,reference,d.quad,penalty);
   const double scale=q.area*d.inv_l2;phi+=scale*integral.energy;
   g.noalias()+=2*scale*(q.x.transpose()*integral.g.head<3>()+q.z.transpose()*integral.g.tail<3>());
   if(with_hessian){M69 transform;transform.topRows<3>()=q.x;transform.bottomRows<3>()=q.z;M6 symmetric=integral.h.selfadjointView<Eigen::Lower>();local_h.noalias()+=2*scale*transform.transpose()*symmetric*transform;}
  }
  Eigen::VectorXd pulled=p.pull.transpose()*g;for(size_t i=0;i<p.node.size();++i)grad[p.node[i]]+=pulled[i];if(with_hessian)add_local(h,p,local_h);
 }
 finite(phi);for(double v:grad)finite(v);if(with_hessian)for(double v:h.value)finite(v);
}
}
