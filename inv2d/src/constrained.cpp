// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/constrained.hpp"
#include "inv2d/compact_metric.hpp"
#include <deque>
#include <cstdio>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d { namespace {
using Matrix=Eigen::SparseMatrix<double>;
double dot(const std::vector<double>&a,const std::vector<double>&b){double v=0;for(size_t i=0;i<a.size();++i)v+=a[i]*b[i];return v;}
std::vector<double> times(const CompactMetric&B,const std::vector<double>&p){return B.apply(p);}
struct Secant{std::vector<double>s,gr,gc;};
CompactMetric metric(const ConstrainedEvaluation&e,double mu,const std::deque<Secant>&pairs){
 int n=e.model_gradient.size();std::vector<Eigen::Triplet<double>>t,data_t;double maximum=0;
 for(int i=0;i<n;++i){double diag=mu*e.data_diagonal[i];maximum=std::max(maximum,std::abs(diag));t.emplace_back(i,i,diag);data_t.emplace_back(i,i,diag);
 for(int k=e.curvature.row_ptr[i];k<e.curvature.row_ptr[i+1];++k){double v=e.curvature.value[k];t.emplace_back(i,e.curvature.col[k],v);if(e.curvature.col[k]==i)maximum=std::max(maximum,std::abs(v));}}
 double floor=std::sqrt(std::numeric_limits<double>::epsilon())*maximum;
 if(!(floor>0))floor=std::numeric_limits<double>::epsilon();
 for(int i=0;i<n;++i){t.emplace_back(i,i,floor);data_t.emplace_back(i,i,floor);}Matrix b(n,n);b.setFromTriplets(t.begin(),t.end());
 Matrix update_base(n,n);if(e.exact_quadratic_model)update_base.setFromTriplets(data_t.begin(),data_t.end());else update_base=b;
 CompactMetric out(std::move(b),std::move(update_base));
 for(const auto&column:e.data_columns){auto scaled=column;for(double&v:scaled)v*=std::sqrt(mu);out.add_positive_column(scaled);}
 for(const auto&pair:pairs){auto y=pair.gr;for(size_t i=0;i<y.size();++i)y[i]=(e.exact_quadratic_model?0.:pair.gr[i])+mu*pair.gc[i];out.update(pair.s,y);}
 return out;
}
// Primal active-set Newton solve of a strictly convex box quadratic.
std::vector<double> box_qp(const CompactMetric&B,const std::vector<double>&g,const std::vector<double>&lo,const std::vector<double>&hi){
 int n=g.size();std::vector<double>p(n,0);std::vector<int>active(n,0);
 const double eps=64*std::numeric_limits<double>::epsilon();
 for(int i=0;i<n;++i){if(p[i]==lo[i])active[i]=-1;else if(p[i]==hi[i])active[i]=1;}
 for(;;){
  auto grad=times(B,p);double gs=0;
  for(int i=0;i<n;++i){grad[i]+=g[i];gs=std::max(gs,std::abs(g[i]));}
  const double tolerance=eps*std::max(gs,1e-100);
  std::vector<int>map(n,-1),free;double free_residual=0;
  for(int i=0;i<n;++i)if(!active[i]){map[i]=free.size();free.push_back(i);free_residual=std::max(free_residual,std::abs(grad[i]));}
  if(free_residual<=tolerance){
    // Release a bound only after the current free subproblem is stationary.
    // Releasing solely on its gradient before this point can produce a zero
    // length Newton step with a coupled SPD metric.
    int release=-1;double violation=tolerance;
    for(int i=0;i<n;++i){double wrong=active[i]==-1?-grad[i]:(active[i]==1?grad[i]:0);if(wrong>violation){violation=wrong;release=i;}}
    if(release<0)return p;
    active[release]=0;continue;
  }
  std::vector<double> rhs(free.size());for(size_t j=0;j<free.size();++j)rhs[j]=-grad[free[j]];
  auto d=B.solve_free(free,rhs);
  double alpha=1;
  for(size_t j=0;j<free.size();++j){int i=free[j];if(d[j]>0)alpha=std::min(alpha,(hi[i]-p[i])/d[j]);if(d[j]<0)alpha=std::min(alpha,(lo[i]-p[i])/d[j]);}
  bool changed=false,blocked=false;
  for(size_t j=0;j<free.size();++j){
    int i=free[j];double v=std::max(lo[i],std::min(hi[i],p[i]+alpha*d[j]));
    if(d[j]<0 && v<=lo[i]+eps*std::max(1.,std::abs(lo[i]))){v=lo[i];active[i]=-1;blocked=true;}
    if(d[j]>0 && v>=hi[i]-eps*std::max(1.,std::abs(hi[i]))){v=hi[i];active[i]=1;blocked=true;}
    changed=changed||v!=p[i];p[i]=v;
  }
  if(!changed&&!blocked)return p; // Outer KKT still decides convergence.
 }

}
struct Direction{std::vector<double>p;double mu=0;};
Direction direction(const CompactMetric&B,const std::vector<double>&g,const std::vector<double>&a,double c,const std::vector<double>&lo,const std::vector<double>&hi,double warm){
 // Most steps do not touch box bounds: one factorization solves the exact
 // single-constraint quadratic analytically, avoiding dual bisection factorizations.
 std::vector<double> neg=g;for(double&v:neg)v=-v;
 auto xx=B.solve(neg),vv=B.solve(a);
 Eigen::Map<const Eigen::VectorXd> av(a.data(),a.size()),x(xx.data(),xx.size()),v(vv.data(),vv.size());
 double denominator=av.dot(v),mu_direct=0;
 if(c+av.dot(x)>0){if(denominator>0)mu_direct=(c+av.dot(x))/denominator;else mu_direct=std::numeric_limits<double>::infinity();}
 Eigen::VectorXd p_direct=x-mu_direct*v;bool inside=p_direct.allFinite();
 for(size_t i=0;i<g.size();++i)inside=inside&&p_direct[i]>=lo[i]&&p_direct[i]<=hi[i];
 if(inside){Direction d;d.mu=mu_direct;d.p.assign(p_direct.data(),p_direct.data()+p_direct.size());return d;}
 auto solve=[&](double mu){std::vector<double>q=g;for(size_t i=0;i<q.size();++i)q[i]+=mu*a[i];return box_qp(B,q,lo,hi);};
 Direction out;out.p=solve(0);if(c+dot(a,out.p)<=0)return out;
 double l=0,u=std::max(warm,std::numeric_limits<double>::epsilon());std::vector<double>p=solve(u);double residual=c+dot(a,p);
 while(residual>0){l=u;u*=2;if(!std::isfinite(u))throw std::runtime_error("linearized constraint infeasible");auto next=solve(u);double nr=c+dot(a,next);if(nr>=residual && next==p)throw std::runtime_error("linearized constraint stalled");p.swap(next);residual=nr;}
 for(;;){double middle=.5*(l+u);if(middle==l||middle==u)break;auto q=solve(middle);double r=c+dot(a,q);if(r>0)l=middle;else{u=middle;p.swap(q);}if(u-l<=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(u,1e-100))break;}
 out.mu=u;out.p=std::move(p);return out;
}
void bounds(const std::vector<double>&m,const ConstrainedOptions&o,std::vector<double>&lo,std::vector<double>&hi){lo.resize(m.size());hi.resize(m.size());for(size_t i=0;i<m.size();++i){lo[i]=o.lower-m[i];hi[i]=o.upper-m[i];}}
double projected_norm(const std::vector<double>&m,const ConstrainedEvaluation&e,double mu,const ConstrainedOptions&o){double v=0;for(size_t i=0;i<m.size();++i){double g=e.model_gradient[i]+mu*e.constraint_gradient[i];if(m[i]<=o.lower&&g>0)g=0;if(m[i]>=o.upper&&g<0)g=0;v+=g*g;}return std::sqrt(v);}
} // namespace
ConstrainedResult refine_constrained(const ConstrainedObjective&objective,const std::vector<double>&initial,const ConstrainedOptions&o,const ConstrainedAccepted&accepted){
 ConstrainedResult result;result.m=initial;
 try{
 if(initial.empty()||!(o.upper>o.lower)||!(o.initial_multiplier>=0))throw std::runtime_error("invalid constrained options");
 for(double v:initial)if(!std::isfinite(v)||v<o.lower||v>o.upper)throw std::runtime_error("constrained initial box infeasible");
 auto evaluate=[&](const std::vector<double>&m,int kind){++result.evaluations;++result.gradient_evaluations;if(kind==1)++result.raw_evaluations;else if(kind==2)++result.normal_evaluations;auto e=objective(m);size_t n=m.size();if(!std::isfinite(e.model)||!std::isfinite(e.constraint)||e.model_gradient.size()!=n||e.constraint_gradient.size()!=n||e.data_diagonal.size()!=n||e.curvature.n!=static_cast<int>(n))throw std::runtime_error("invalid constrained evaluation");for(size_t i=0;i<n;++i)if(!std::isfinite(e.model_gradient[i])||!std::isfinite(e.constraint_gradient[i])||!std::isfinite(e.data_diagonal[i])||e.data_diagonal[i]<0)throw std::runtime_error("nonfinite constrained derivative");if(o.exact_model_precheck){
   if(!e.exact_quadratic_model)throw std::runtime_error("exact model precheck requires quadratic model");
   if(e.curvature.row_ptr.size()!=n+1||e.curvature.row_ptr.front()!=0||e.curvature.row_ptr.back()!=static_cast<int>(e.curvature.value.size())||e.curvature.col.size()!=e.curvature.value.size())throw std::runtime_error("invalid exact model Hessian structure");
   for(size_t i=0;i<n;++i){if(e.curvature.row_ptr[i]>e.curvature.row_ptr[i+1])throw std::runtime_error("invalid exact model Hessian row");for(int k=e.curvature.row_ptr[i];k<e.curvature.row_ptr[i+1];++k)if(e.curvature.col[k]<0||e.curvature.col[k]>=static_cast<int>(n)||!std::isfinite(e.curvature.value[k]))throw std::runtime_error("invalid exact model Hessian value");}
  }return e;};
 ConstrainedEvaluation e=evaluate(result.m,0);if(e.constraint>0)throw std::runtime_error("postfit initial RMS is infeasible");
 double mu=o.initial_multiplier;const double tol=std::sqrt(std::numeric_limits<float>::epsilon());
 const double gradient_reference=std::max(std::sqrt(dot(e.model_gradient,e.model_gradient)),mu*std::sqrt(dot(e.constraint_gradient,e.constraint_gradient)));
 const double objective_reference=std::max(std::abs(e.model),mu*std::max(1.,std::abs(e.constraint)));
 result.gradient_reference=gradient_reference;result.objective_reference=objective_reference;
 int iter=0;double last_step=0;std::deque<Secant>pairs;
 const size_t memory=static_cast<size_t>(std::ceil(std::log2(initial.size()+1.)));
 for(;;){
  std::vector<double>lo,hi;bounds(result.m,o,lo,hi);CompactMetric b;Direction d;
  std::string direction_failure;
  try {b=metric(e,mu,pairs);d=direction(b,e.model_gradient,e.constraint_gradient,e.constraint,lo,hi,mu);mu=d.mu;}
  catch(const std::exception& ex){direction_failure=ex.what();}

  double kkt=projected_norm(result.m,e,mu,o)/std::max(gradient_reference,std::numeric_limits<double>::min());
  double complementarity=mu*std::abs(e.constraint)/std::max(objective_reference,std::numeric_limits<double>::min());
  ConstrainedRecord record;record.iteration=iter;record.evaluations=result.evaluations;record.model=e.model;record.constraint=e.constraint;record.multiplier=mu;record.kkt=kkt;record.complementarity=complementarity;record.step=last_step;
  result.history.push_back(record);if(accepted)accepted(result.m,record);
  if(!direction_failure.empty()){result.reason=direction_failure;break;}
  if(kkt<=tol&&complementarity<=tol){result.converged=true;result.reason="constrained KKT satisfied";break;}
  if(o.max_iter>0&&iter>=o.max_iter){result.reason="constrained resource iteration budget";break;}
  double slope=dot(e.model_gradient,d.p);if(!(slope<0)){result.reason="constrained non-descent direction before KKT";break;}
  // Optional cheap whole-chain filter. This deliberately tests only Rbase,
  // not the tighter Armijo bound: final acceptance remains the legacy test.
  // It can change paths on other nonlinear constraints where an intermediate
  // model increase would later recover, so it is never enabled implicitly.
  auto model_precheck=[&](const std::vector<double>&point){
   if(!o.exact_model_precheck)return true;
   std::vector<double>delta(point.size());for(size_t i=0;i<point.size();++i)delta[i]=point[i]-result.m[i];
   long double predicted=e.model;
   for(size_t i=0;i<delta.size();++i){long double action=0;for(int k=e.curvature.row_ptr[i];k<e.curvature.row_ptr[i+1];++k)action+=static_cast<long double>(e.curvature.value[k])*delta[e.curvature.col[k]];predicted+=static_cast<long double>(delta[i])*(e.model_gradient[i]+.5L*action);}
   if(!std::isfinite(predicted)||predicted>=e.model){++result.quadratic_precheck_rejections;return false;}return true;
  };
  bool found=false;double alpha=1;
  while(alpha>std::numeric_limits<double>::epsilon()){
   std::vector<double>trial=result.m;for(size_t i=0;i<trial.size();++i)trial[i]=std::max(o.lower,std::min(o.upper,trial[i]+alpha*d.p[i]));
   if(trial==result.m)break;
   if(!model_precheck(trial)){++result.rejected_chains;alpha*=.5;continue;}
   ConstrainedEvaluation t;try{t=evaluate(trial,1);}catch(...){++result.rejected_chains;throw;}
   std::fprintf(stderr,"bfgs trial iter %d eval %d raw alpha %.8g c %.8g R %.8g pairs %zu\n",iter,result.evaluations,alpha,t.constraint,t.model,pairs.size());
   // Second-order normal restoration. Internal infeasible probes are never accepted.
   bool restoration_failed=false;
   try { while(t.constraint>0){
    bounds(trial,o,lo,hi);std::vector<double>zero(trial.size(),0);
    double margin=std::min(t.constraint,std::sqrt(std::numeric_limits<double>::epsilon())); // Keep normal restoration close to the active boundary.
    auto normal=direction(b,zero,t.constraint_gradient,t.constraint+margin,lo,hi,std::max(mu,1.));
    std::vector<double>corrected=trial;for(size_t i=0;i<trial.size();++i)corrected[i]=std::max(o.lower,std::min(o.upper,trial[i]+normal.p[i]));
    if(corrected==trial)break;
    if(!model_precheck(corrected)){restoration_failed=true;break;}
    auto next=evaluate(corrected,2);std::fprintf(stderr,"bfgs trial iter %d eval %d normal alpha %.8g c %.8g R %.8g\n",iter,result.evaluations,alpha,next.constraint,next.model);if(!(next.constraint<t.constraint))break;trial.swap(corrected);t=std::move(next);
   }
   } catch(const std::exception&){restoration_failed=true;}
   if(!restoration_failed && t.constraint<=0 && t.model<e.model && t.model<=e.model+1e-4*alpha*slope){
    Secant pair;pair.s=trial;pair.gr=t.model_gradient;pair.gc=t.constraint_gradient;
    for(size_t i=0;i<trial.size();++i){pair.s[i]-=result.m[i];pair.gr[i]-=e.model_gradient[i];pair.gc[i]-=e.constraint_gradient[i];}
    pairs.push_back(std::move(pair));while(pairs.size()>memory)pairs.pop_front();
    result.m=std::move(trial);e=std::move(t);found=true;last_step=alpha;break;
   }
   ++result.rejected_chains;alpha*=.5;
  }
  if(!found){result.reason="constrained line search stalled before KKT";break;}
  ++iter;
 }
 }catch(const std::exception&ex){result.reason=ex.what();}
 return result;
}
}
