// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/arc_qcqp.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d { namespace {
using Real=long double;
struct V {Real x=0,y=0;};
struct M {Real a=0,b=0,d=0;};
V add(V a,V b){return {a.x+b.x,a.y+b.y};}
V scale(V a,Real s){return {a.x*s,a.y*s};}
Real dot(V a,V b){return a.x*b.x+a.y*b.y;}
V times(M a,V b){return {a.a*b.x+a.b*b.y,a.b*b.x+a.d*b.y};}
Real quad(M a,V b){return dot(b,times(a,b));}
constexpr Real eps=std::numeric_limits<double>::epsilon();
Real roundoff(Real scale){return 128*eps*std::max(scale,std::numeric_limits<Real>::min());}
struct Problem {
 M K,G;V b,h;Real c;
 const ArcQCQP& input;
 Real value(V y)const{return dot(b,y)+quad(K,y)/2;}
 Real constraint(V y)const{return quad(G,y)+2*dot(h,y)+c;}
 bool feasible(V y)const{
  if(!std::isfinite(y.x)||!std::isfinite(y.y))return false;
  if(constraint(y)>roundoff(std::abs(G.a*y.x*y.x)+2*std::abs(G.b*y.x*y.y)+std::abs(G.d*y.y*y.y)+2*std::abs(h.x*y.x)+2*std::abs(h.y*y.y)+std::abs(c)))return false;
  for(size_t i=0;i<input.box_a.size();++i){V a{input.box_a[i][0],input.box_a[i][1]};Real lhs=dot(a,y),rhs=input.box_b[i];
   if(lhs-rhs>roundoff(std::abs(a.x*y.x)+std::abs(a.y*y.y)+std::abs(rhs)))return false;}
  return true;
 }
};
M symmetric(const std::array<double,4>&a){
 for(double v:a)if(!std::isfinite(v))throw std::invalid_argument("nonfinite QCQP matrix");
 Real norm=std::max({std::abs(a[0]),std::abs(a[1]),std::abs(a[2]),std::abs(a[3])});
 if(std::abs(static_cast<Real>(a[1])-a[2])>roundoff(norm))throw std::invalid_argument("nonsymmetric QCQP matrix");
 return {a[0],(static_cast<Real>(a[1])+a[2])/2,a[3]};
}
// All input and candidate arithmetic is extended precision. Feasibility slack
// here covers floating-point evaluation only; callers still verify true FWD.
struct Candidate {V y;Real mu=0;};
Candidate unconstrained_data(const Problem&p){
 // K=L L^T; z=L^T y makes the objective Hessian the identity.
 Real l00=std::sqrt(p.K.a),l10=p.K.b/l00,l11=std::sqrt(p.K.d-l10*l10);
 auto pull=[&](V v){return V{v.x/l00,(v.y-l10*v.x/l00)/l11};};
 auto original=[&](V z){Real yy=z.y/l11;return V{(z.x-l10*yy)/l00,yy};};
 V beta=pull(p.b),eta=pull(p.h);
 // Columns of L^-T.
 V u=original({1,0}),v=original({0,1});
 M W{quad(p.G,u),dot(u,times(p.G,v)),quad(p.G,v)};
 Real theta=std::atan2(2*W.b,W.a-W.d)/2;
 V e0{std::cos(theta),std::sin(theta)},e1{-e0.y,e0.x};
 Real g0=quad(W,e0),g1=g0>0?(p.G.a*p.G.d-p.G.b*p.G.b)/(l00*l00*l11*l11*g0):0,gnorm=std::max({std::abs(W.a),std::abs(W.b),std::abs(W.d)});
 if(g0<-roundoff(gnorm)||g1<-roundoff(gnorm))throw std::invalid_argument("indefinite data QCQP");
 g0=std::max(Real(0),g0);g1=std::max(Real(0),g1);
 V b{dot(beta,e0),dot(beta,e1)},h{dot(eta,e0),dot(eta,e1)};
 auto convert=[&](V z){return original(add(scale(e0,z.x),scale(e1,z.y)));};
 // No Slater point when c=h=0: feasible vectors belong to null(G).
 // Solve in that nullspace directly instead of doubling mu forever.
 if(p.c==0&&p.h.x==0&&p.h.y==0){V z{g0==0?-b.x:0,g1==0?-b.y:0};return {convert(z),0};}
 auto point=[&](Real mu){return V{-(b.x+2*mu*h.x)/(1+2*mu*g0),-(b.y+2*mu*h.y)/(1+2*mu*g1)};};
 auto residual=[&](V z){return g0*z.x*z.x+g1*z.y*z.y+2*(h.x*z.x+h.y*z.y)+p.c;};
 V zero_mu=point(0);if(residual(zero_mu)<=0)return {convert(zero_mu),0};
 Real lo=0,hi=1;V feasible;
 for(;;){feasible=point(hi);if(residual(feasible)<=0)break;
  lo=hi;hi*=2;if(!std::isfinite(hi)||hi>std::numeric_limits<double>::max())throw std::runtime_error("QCQP multiplier not representable");}
 for(;;){Real mid=lo+(hi-lo)/2;if(mid==lo||mid==hi||hi-lo<=8*eps*std::max(hi,std::numeric_limits<Real>::min()))break;
  V z=point(mid);if(residual(z)>0)lo=mid;else{hi=mid;feasible=z;}}
 return {convert(feasible),hi};
}
bool data_interval(Real A,Real B,Real C,Real&lo,Real&hi){
 if(A<0){if(-A>roundoff(std::abs(A)))return false;A=0;}
 if(A==0){if(B==0)return C<=roundoff(std::abs(C));Real bound=-C/B;if(B>0)hi=std::min(hi,bound);else lo=std::max(lo,bound);return lo<=hi;}
 Real disc=B*B-4*A*C;
 if(disc<0){if(-disc>roundoff(B*B+4*std::abs(A*C)))return false;disc=0;}
 Real root=std::sqrt(disc),left,right;
 if(root==0){left=right=-B/(2*A);}else {Real q=-.5L*(B+std::copysign(root,B));left=q/A;right=C/q;if(left>right)std::swap(left,right);}
 lo=std::max(lo,left);hi=std::min(hi,right);return lo<=hi;
}
bool face(const Problem&p,size_t index,Candidate&out){
 V a{p.input.box_a[index][0],p.input.box_a[index][1]};Real norm=std::hypot(a.x,a.y);if(norm==0)return false;
 V normal=scale(a,1/norm),t{-normal.y,normal.x},v=scale(normal,p.input.box_b[index]/norm);
 Real lo=-std::numeric_limits<Real>::infinity(),hi=std::numeric_limits<Real>::infinity();
 if(!data_interval(std::max(Real(0),quad(p.G,t)),2*dot(t,add(times(p.G,v),p.h)),p.constraint(v),lo,hi))return false;
 for(size_t j=0;j<p.input.box_a.size();++j){if(j==index)continue;V aj{p.input.box_a[j][0],p.input.box_a[j][1]};
  Real coefficient=dot(aj,t),rhs=p.input.box_b[j]-dot(aj,v);
  if(coefficient==0){if(rhs<-roundoff(std::abs(p.input.box_b[j])+std::abs(dot(aj,v))))return false;}
  else if(coefficient>0)hi=std::min(hi,rhs/coefficient);else lo=std::max(lo,rhs/coefficient);
  if(lo>hi)return false;}
 Real s=-dot(t,add(times(p.K,v),p.b))/quad(p.K,t);s=std::max(lo,std::min(hi,s));out.y=add(v,scale(t,s));out.mu=0;return p.feasible(out.y);
}
} // namespace
ArcQCQPResult solve_arc_qcqp(const ArcQCQP&input){
 ArcQCQPResult result;
 try{
  if(input.box_a.size()!=input.box_b.size())throw std::invalid_argument("QCQP box sizes");
  for(double v:{input.b[0],input.b[1],input.h[0],input.h[1],input.c})if(!std::isfinite(v))throw std::invalid_argument("nonfinite QCQP vector");
  if(input.c>0)throw std::invalid_argument("QCQP origin data infeasible");
  for(size_t i=0;i<input.box_a.size();++i){if(!std::isfinite(input.box_a[i][0])||!std::isfinite(input.box_a[i][1])||!std::isfinite(input.box_b[i])||input.box_b[i]<0)throw std::invalid_argument("QCQP origin box infeasible");}
  Problem p{symmetric(input.K),symmetric(input.G),{input.b[0],input.b[1]},{input.h[0],input.h[1]},input.c,input};
  if(!(p.K.a>0)||!(p.K.d-p.K.b*p.K.b/p.K.a>0))throw std::invalid_argument("QCQP K must be SPD");
  // Validate G before handling zero objective or face-only degeneracies.
  Real theta=std::atan2(2*p.G.b,p.G.a-p.G.d)/2;V e{std::cos(theta),std::sin(theta)},f{-e.y,e.x};
  Real norm=std::max({std::abs(p.G.a),std::abs(p.G.b),std::abs(p.G.d)});
  if(quad(p.G,e)<-roundoff(norm)||quad(p.G,f)<-roundoff(norm))throw std::invalid_argument("QCQP G must be PSD");
  Candidate best{{0,0},0};Real best_value=0;
  Candidate free=unconstrained_data(p);
  if(p.feasible(free.y)){best=free;best_value=p.value(best.y);}
  else for(size_t i=0;i<input.box_a.size();++i){Candidate trial;if(face(p,i,trial)){Real value=p.value(trial.y);if(value<best_value){best=trial;best_value=value;}}}
  result.y={{static_cast<double>(best.y.x),static_cast<double>(best.y.y)}};
  // Casting to binary64 can move a boundary point outward by one ulp.
  // Returning a roundoff-feasible reduced point is not a true-data acceptance.
  if(!p.feasible({result.y[0],result.y[1]}))throw std::runtime_error("QCQP binary64 candidate lost feasibility");
  result.mu=static_cast<double>(best.mu);result.success=true;result.reason="convex QCQP solved";
 }catch(const std::exception&ex){result.reason=ex.what();}
 return result;
}
}
