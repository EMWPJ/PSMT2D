// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/constrained.hpp"
#include "inv2d/compact_metric.hpp"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d { namespace {
double dot(const std::vector<double>&a,const std::vector<double>&b){double v=0;for(size_t i=0;i<a.size();++i)v+=a[i]*b[i];return v;}
std::vector<double> times(const CompactMetric&b,const std::vector<double>&v){return b.apply(v);}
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
Direction direction(const CompactMetric&B,const std::vector<double>&g,const std::vector<double>&a,double c,const std::vector<double>&lo,const std::vector<double>&hi,double warm,bool allow_dual_plateau=false){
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
 while (residual>0) {
   l=u;u*=2;
   if (!std::isfinite(u)) throw std::runtime_error(allow_dual_plateau ?
       "TE multiplier bracket exhausted before a feasible dual-mode QP step" :
       "linearized constraint infeasible");
   auto next=solve(u);double nr=c+dot(a,next);
   if (!allow_dual_plateau && nr>=residual && next==p)
     throw std::runtime_error("linearized constraint stalled");
   p.swap(next);residual=nr;
 }
 for(;;){double middle=.5*(l+u);if(middle==l||middle==u)break;auto q=solve(middle);double r=c+dot(a,q);if(r>0)l=middle;else{u=middle;p.swap(q);}if(u-l<=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(u,1e-100))break;}
 out.mu=u;out.p=std::move(p);return out;
}
void bounds(const std::vector<double>&m,const ConstrainedOptions&o,std::vector<double>&lo,std::vector<double>&hi){lo.resize(m.size());hi.resize(m.size());for(size_t i=0;i<m.size();++i){lo[i]=o.lower-m[i];hi[i]=o.upper-m[i];}}
double projected_norm(const std::vector<double>&m,const ConstrainedEvaluation&e,double mu,const ConstrainedOptions&o){double v=0;for(size_t i=0;i<m.size();++i){double g=e.model_gradient[i]+mu*e.constraint_gradient[i];if(m[i]<=o.lower&&g>0)g=0;if(m[i]>=o.upper&&g<0)g=0;v+=g*g;}return std::sqrt(v);}

CompactMetric model_metric(const ModelHessian&h){
 const int n=h.n;
 if(n<1||h.row_ptr.size()!=static_cast<size_t>(n+1)||h.row_ptr.front()!=0||h.row_ptr.back()!=static_cast<int>(h.value.size())||h.col.size()!=h.value.size())throw std::runtime_error("invalid model Hessian structure");
 std::vector<Eigen::Triplet<double>> trip;
 for(int i=0;i<n;++i){if(h.row_ptr[i]>h.row_ptr[i+1])throw std::runtime_error("invalid model Hessian row");for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k){if(h.col[k]<0||h.col[k]>=n||!std::isfinite(h.value[k]))throw std::runtime_error("invalid model Hessian value");trip.emplace_back(i,h.col[k],h.value[k]);}}
 Eigen::SparseMatrix<double>b(n,n);b.setFromTriplets(trip.begin(),trip.end());
 Eigen::SparseMatrix<double> difference=b-Eigen::SparseMatrix<double>(b.transpose());
 if(difference.norm()>64*std::numeric_limits<double>::epsilon()*b.norm())throw std::runtime_error("model Hessian must be symmetric");
 Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> check;check.compute(b);
 if(check.info()!=Eigen::Success||!check.vectorD().allFinite()||!(check.vectorD().array()>0).all())throw std::runtime_error("model metric must be positive definite");
 return CompactMetric(std::move(b));
}
bool same_hessian(const ModelHessian&a,const ModelHessian&b){return a.n==b.n&&a.row_ptr==b.row_ptr&&a.col==b.col&&a.value==b.value;}

struct DualDirection {
  std::vector<double> step;
  std::array<double,2> multipliers{};
};

// With the TM multiplier fixed, the existing box + TE QP gives the primal
// minimizer. Its TM constraint is nonincreasing in that multiplier.
DualDirection dual_direction(const CompactMetric& metric, const std::vector<double>& gradient,
    const DualModeEvaluation& e, const std::vector<double>& lo, const std::vector<double>& hi) {
  // Feasibility requires each affine constraint and their sum to reach zero.
  // The sum catches opposing mode normals with incompatible inward margins.
  std::array<long double,3> minimum{{e.constraints[0],e.constraints[1],
      static_cast<long double>(e.constraints[0])+e.constraints[1]}};
  for (size_t i=0;i<gradient.size();++i) {
    const std::array<long double,3> slope{{e.constraint_gradients[0][i],e.constraint_gradients[1][i],
        static_cast<long double>(e.constraint_gradients[0][i])+e.constraint_gradients[1][i]}};
    for (size_t k=0;k<minimum.size();++k)
      minimum[k]+=slope[k]*(slope[k]>=0.?lo[i]:hi[i]);
  }
  if (std::any_of(minimum.begin(),minimum.end(),[](long double x){return x>0.;}))
    throw std::runtime_error("dual-mode affine constraints out of reach in the current box");
  auto at = [&](double mu) {
    auto shifted = gradient;
    for (size_t i=0;i<shifted.size();++i) shifted[i] += mu*e.constraint_gradients[1][i];
    auto te=direction(metric,shifted,e.constraint_gradients[0],e.constraints[0],lo,hi,1.,true);
    const double tm=e.constraints[1]+dot(e.constraint_gradients[1],te.p);
    if (!std::isfinite(tm)) throw std::runtime_error("nonfinite modal QP");
    return std::make_pair(DualDirection{std::move(te.p),{{te.mu,mu}}},tm);
  };
  auto left=at(0.);
  if (left.second<=0.) return std::move(left.first);
  double low=0.,high=1.;
  auto right=at(high);
  while (right.second>0.) {
    low=high;high*=2.;
    if (!std::isfinite(high))
      throw std::runtime_error("TM multiplier bracket exhausted before a feasible dual-mode QP step");
    right=at(high);
  }
  for (;;) {
    const double mid=low+.5*(high-low);
    if (mid==low || mid==high) break;
    auto point=at(mid);
    if (point.second>0.) low=mid;
    else { high=mid;right=std::move(point); }
  }
  return std::move(right.first);
}

bool feasible(const DualModeEvaluation& e) {
  return e.constraints[0]<=0. && e.constraints[1]<=0.;
}
struct Hp3LineResult {
  std::vector<double> model;
  double step=0.;
  int evaluated=0,rejected=0;
  const char* reason="HP3 certified sufficient-decrease search unresolved";
};
Hp3LineResult hp3_backtrack(const std::vector<double>& base,double lower,double upper,
    const Hp3FeasibleDirection& direction,const Hp3TrialCertificate& trial_certificate) {
  Hp3LineResult result;
  if(!(direction.margin>0.) || !std::isfinite(direction.margin) ||
      direction.endpoint.size()!=base.size() ||
      !std::all_of(direction.endpoint.begin(),direction.endpoint.end(),[&](double x) {
        return std::isfinite(x) && x>=lower && x<=upper;
      })) {
    result.reason="HP3 common inward direction unresolved";return result;
  }
  for(double alpha=1.;alpha>0.;alpha*=.5) {
    auto trial=direction.endpoint;
    if(alpha<1.) for(std::size_t i=0;i<trial.size();++i)
      trial[i]=std::max(lower,std::min(upper,base[i]+alpha*(direction.endpoint[i]-base[i])));
    if(trial==base)break;
    ++result.evaluated;
    const auto decision=trial_certificate(base,trial,alpha,direction.margin);
    if(decision.verdict==Hp3Verdict::pass) {
      result.model=std::move(trial);result.step=alpha;return result;
    }
    ++result.rejected;
    if(decision.verdict==Hp3Verdict::unresolved && !decision.precision_met) {
      result.reason="HP3 trial precision unresolved at the requested step scale";break;
    }
  }
  return result;
}

// Intersection of two certificates for the same physical base point.
void retain_excess_constraints(Hp3PhaseOneEvaluation& next,const Hp3PhaseOneEvaluation& prior) {
  for(int k=0;k<2;++k) {
    auto& value=next.constraints[k];
    value.lower=std::max(value.lower,prior.constraints[k].lower);
    value.upper=std::min(value.upper,prior.constraints[k].upper);
    if(value.lower>value.upper){value={-1.,std::numeric_limits<double>::infinity()};next.gradients[k].clear();}
  }
}
} // namespace
ConstrainedResult refine_model_metric(const ConstrainedObjective&objective,const std::vector<double>&initial,const ConstrainedOptions&o,const ConstrainedAccepted&accepted){
 ConstrainedResult result;result.m=initial;
 try{
 if(initial.empty()||!std::isfinite(o.lower)||!std::isfinite(o.upper)||!(o.upper>o.lower)||!std::isfinite(o.initial_multiplier)||o.initial_multiplier<0)throw std::runtime_error("invalid constrained options");
 for(double v:initial)if(!std::isfinite(v)||v<o.lower||v>o.upper)throw std::runtime_error("constrained initial box infeasible");
 ModelHessian frozen;bool have_frozen=false;
 auto evaluate=[&](const std::vector<double>&m,int kind){
  ++result.evaluations;++result.gradient_evaluations;if(kind==1)++result.raw_evaluations;if(kind==2)++result.normal_evaluations;auto e=objective(m);size_t n=m.size();
  if(!e.exact_quadratic_model)throw std::runtime_error("model metric requires exact quadratic model");
  if(!std::isfinite(e.model)||!std::isfinite(e.constraint)||e.model_gradient.size()!=n||e.constraint_gradient.size()!=n||e.curvature.n!=static_cast<int>(n))throw std::runtime_error("invalid constrained evaluation");
  for(size_t i=0;i<n;++i)if(!std::isfinite(e.model_gradient[i])||!std::isfinite(e.constraint_gradient[i]))throw std::runtime_error("nonfinite constrained derivative");
  if(have_frozen&&!same_hessian(frozen,e.curvature))throw std::runtime_error("exact model Hessian changed");
  return e;
 };
 auto e=evaluate(initial,0);if(e.constraint>0)throw std::runtime_error("postfit initial RMS is infeasible");
 frozen=e.curvature;have_frozen=true;auto b=model_metric(frozen);
 double mu=o.initial_multiplier;
 const double tol=std::sqrt(std::numeric_limits<float>::epsilon());
 result.gradient_reference=std::max(std::sqrt(dot(e.model_gradient,e.model_gradient)),mu*std::sqrt(dot(e.constraint_gradient,e.constraint_gradient)));
 result.objective_reference=std::max(std::abs(e.model),mu*std::max(1.,std::abs(e.constraint)));
 int iter=0;double last_step=0;
 for(;;){
  std::vector<double>lo,hi;bounds(result.m,o,lo,hi);Direction d;std::string direction_failure;
  try{d=direction(b,e.model_gradient,e.constraint_gradient,e.constraint,lo,hi,mu);mu=d.mu;}catch(const std::exception&ex){direction_failure=ex.what();}
  ConstrainedRecord record;record.iteration=iter;record.evaluations=result.evaluations;record.model=e.model;record.constraint=e.constraint;record.multiplier=mu;record.step=last_step;
  record.kkt=projected_norm(result.m,e,mu,o)/std::max(result.gradient_reference,std::numeric_limits<double>::min());
  record.complementarity=mu*std::abs(e.constraint)/std::max(result.objective_reference,std::numeric_limits<double>::min());
  result.history.push_back(record);if(accepted)accepted(result.m,record);
  if(!direction_failure.empty()){result.reason=direction_failure;break;}
  if(record.kkt<=tol&&record.complementarity<=tol){result.converged=true;result.reason="constrained KKT satisfied";break;}
  if(o.max_iter>0&&iter>=o.max_iter){result.reason="constrained resource iteration budget";break;}
  const double slope=dot(e.model_gradient,d.p);if(!(slope<0)){result.reason="constrained non-descent direction before KKT";break;}
  // Because the model is exactly quadratic, reject candidate points whose
  // model Armijo test already fails before paying for a PDE/adjoint evaluation.
  // This is an explicit candidate policy: an intermediate normal point that
  // fails is discarded even if a later normal correction might lower R again.
  auto model_value=[&](const std::vector<double>&point){
   auto delta=point;for(size_t i=0;i<delta.size();++i)delta[i]-=result.m[i];
   auto action=b.apply(delta);long double value=e.model;
   for(size_t i=0;i<delta.size();++i)value+=static_cast<long double>(delta[i])*(e.model_gradient[i]+.5L*action[i]);
   return static_cast<double>(value);
  };
  auto candidate_ok=[&](const std::vector<double>&point,double alpha){
   for(double v:point)if(!std::isfinite(v)||v<o.lower||v>o.upper)return false;
   double value=model_value(point);return std::isfinite(value)&&value<e.model&&value<=e.model+1e-4*alpha*slope;
  };
  bool found=false;
  for(double alpha=1;alpha>std::numeric_limits<double>::epsilon();alpha*=.5){
   auto trial=result.m;for(size_t i=0;i<trial.size();++i)trial[i]=std::max(o.lower,std::min(o.upper,trial[i]+alpha*d.p[i]));
   if(trial==result.m)break;
   if(!candidate_ok(trial,alpha)){++result.quadratic_precheck_rejections;++result.rejected_chains;continue;}
   auto t=evaluate(trial,1);bool restoration_failed=false;
   try{while(t.constraint>0){
    bounds(trial,o,lo,hi);std::vector<double>zero(trial.size(),0);
    const double margin=std::min(t.constraint,std::sqrt(std::numeric_limits<double>::epsilon()));
    auto normal=direction(b,zero,t.constraint_gradient,t.constraint+margin,lo,hi,std::max(mu,1.));
    auto corrected=trial;for(size_t i=0;i<trial.size();++i)corrected[i]=std::max(o.lower,std::min(o.upper,trial[i]+normal.p[i]));
    if(corrected==trial)break;
    if(!candidate_ok(corrected,alpha)){++result.quadratic_precheck_rejections;restoration_failed=true;break;}
    auto next=evaluate(corrected,2);if(!(next.constraint<t.constraint))break;trial.swap(corrected);t=std::move(next);
   }}catch(const std::exception&){restoration_failed=true;}
   if(!restoration_failed&&t.constraint<=0&&t.model<e.model&&t.model<=e.model+1e-4*alpha*slope){result.m=std::move(trial);e=std::move(t);found=true;last_step=alpha;break;}
   ++result.rejected_chains;
  }
  if(!found){result.reason="constrained line search stalled before KKT";break;}++iter;
 }
 }catch(const std::exception&ex){result.reason=ex.what();}
 return result;
}

Hp3PhaseOneResult hp3_find_feasible(const Hp3PhaseOneOracle& oracle,const std::vector<double>& start,
    double lower,double upper,int max_steps,const Hp3PhaseOneAccepted& accepted) {
  Hp3PhaseOneResult result;
  result.model=start;
  if(start.empty() || !std::isfinite(lower) || !std::isfinite(upper) || lower>=upper ||
     !std::all_of(start.begin(),start.end(),[&](double x){return std::isfinite(x)&&x>=lower&&x<=upper;})) {
    result.reason="HP3 phase I unresolved outside the physical box";return result;
  }
  try {
    auto base=oracle(start,false,false);
    result.excess=hp3_common_excess(base.constraints);
    bool base_refined=false;
    if(result.excess.lower==0. && result.excess.upper>0.) {
      auto next=oracle(start,false,true);
      retain_excess_constraints(next,base);
      base=std::move(next);base_refined=true;
      result.excess=hp3_common_excess(base.constraints);
    }
    if(accepted)accepted(result.model,0,base.constraints);
    for(;;) {
      result.excess=hp3_common_excess(base.constraints);
      if(result.excess.upper==0.) {
        result.feasible=true;result.reason="HP3 phase I verified both modal budgets";break;
      }
      if(max_steps>0 && result.steps>=max_steps) {
        result.reason="HP3 phase I unresolved at the iteration budget";break;
      }
      auto gradient=oracle(result.model,true,base_refined);
      retain_excess_constraints(gradient,base);
      auto direction=hp3_excess_direction(result.model,lower,upper,gradient.gradients,gradient.constraints);
      if(!(direction.margin>0.) && direction.margin_upper>0. && !base_refined) {
        auto next=oracle(result.model,true,true);
        retain_excess_constraints(next,gradient);
        for(int k=0;k<2;++k) {
          auto& g=next.gradients[k];
          const auto& old=gradient.gradients[k];
          if(g.empty())g=old;
          else if(g.size()==old.size())for(std::size_t j=0;j<g.size();++j) {
            g[j].lower=std::max(g[j].lower,old[j].lower);
            g[j].upper=std::min(g[j].upper,old[j].upper);
          }
        }
        gradient=std::move(next);base_refined=true;
        direction=hp3_excess_direction(result.model,lower,upper,gradient.gradients,gradient.constraints);
      }
      base.constraints=gradient.constraints;
      result.excess=hp3_common_excess(base.constraints);
      if(result.excess.upper==0.)continue;
      Hp3PhaseOneEvaluation trial_value;
      auto trial=[&](const std::vector<double>& from,const std::vector<double>& candidate,
                     double alpha,double margin) {
        trial_value=oracle(candidate,false,false);
        double width=hp3_trial_width_target(alpha,margin);
        auto assess=[&] {
          const auto before=hp3_modal_max(base.constraints);
          const auto after=hp3_modal_max(trial_value.constraints);
          return Hp3TrialDecision{hp3_accept_excess(before,after,alpha,margin),
                                 hp3_excess_precision(before,after,width)};
        };
        auto decision=assess();
        if(decision.verdict==Hp3Verdict::unresolved && !decision.precision_met) {
          if(!base_refined) {
            auto tighter=oracle(from,false,true);
            retain_excess_constraints(tighter,base);
            base.constraints=tighter.constraints;base_refined=true;
            result.excess=hp3_common_excess(base.constraints);
          }
          auto tighter=oracle(candidate,false,true);
          retain_excess_constraints(tighter,trial_value);
          trial_value=std::move(tighter);
          decision=assess();
        }
        return decision;
      };
      auto step=hp3_backtrack(result.model,lower,upper,direction,trial);
      if(step.model.empty()){result.reason=step.reason;break;}
      result.model=std::move(step.model);base=std::move(trial_value);base_refined=false;
      ++result.steps;
      result.excess=hp3_common_excess(base.constraints);
      if(accepted)accepted(result.model,result.steps,base.constraints);
    }
  } catch(const std::exception& ex) {
    result.reason=std::string("HP3 phase I unresolved: ")+ex.what();
  }
  return result;
}

ConstrainedResult refine_dual_mode(const DualModeObjective& objective,
    const std::vector<double>& initial,const ModelHessian& h,const ConstrainedOptions& o,
    const ConstrainedAccepted& accepted,const Hp3TrialCertificate& certify,
    const Hp3StationarityOracle& stationarity,const Hp3DirectionOracle& direction_oracle) {
  ConstrainedResult result;result.m=initial;
  try {
    auto in_box = [&](const std::vector<double>& m) {
      return std::all_of(m.begin(),m.end(),[&](double x) {
        return std::isfinite(x) && x>=o.lower && x<=o.upper;
      });
    };
    if (initial.empty() || h.n!=static_cast<int>(initial.size()) ||
        !std::isfinite(o.lower) || !std::isfinite(o.upper) || !(o.upper>o.lower) ||
        !in_box(initial)) throw std::runtime_error("dual-mode initial model outside the box");
    auto evaluate = [&](const std::vector<double>& m,bool derivatives) {
      ++result.evaluations;
      if (derivatives) ++result.gradient_evaluations;
      auto e=objective(m,derivatives);
      if (!std::isfinite(e.model) || !std::isfinite(e.constraints[0]) ||
          !std::isfinite(e.constraints[1])) throw std::runtime_error("nonfinite modal evaluation");
      if (derivatives && e.differentiable) {
        auto valid = [&](const std::vector<double>& g) {
          return g.size()==m.size() && std::all_of(g.begin(),g.end(),[](double x) {
            return std::isfinite(x);
          });
        };
        if (!valid(e.model_gradient) || !valid(e.constraint_gradients[0]) ||
            !valid(e.constraint_gradients[1])) throw std::runtime_error("invalid modal derivative");
      }
      return e;
    };
    const auto initial_values=evaluate(initial,false);
    if (certify) {
      const auto verdict=certify(initial,initial,0.,0.).verdict;
      if (verdict!=Hp3Verdict::pass)
        throw std::runtime_error(verdict==Hp3Verdict::fail ? "postfit initial TE/TM budgets exceeded" :
            "postfit initial TE/TM certificate unresolved");
    } else if (!feasible(initial_values)) {
      throw std::runtime_error("postfit initial TE/TM budgets not both met");
    }
    auto e=evaluate(initial,true);
    if (!certify && !feasible(e)) throw std::runtime_error("postfit initial modal replay failed");
    std::unique_ptr<CompactMetric> metric;
    if(!certify)metric.reset(new CompactMetric(model_metric(h)));
    auto dual_norm = [&](const std::vector<double>& g) {
      const double energy=dot(g,metric->solve(g));
      if (!std::isfinite(energy) || energy<0.) throw std::runtime_error("unresolved PS dual norm");
      return std::sqrt(energy);
    };
    result.objective_reference=e.model;
    if (e.differentiable && !certify) result.gradient_reference=dual_norm(e.model_gradient);
    const double tolerance=std::sqrt(std::numeric_limits<double>::epsilon());
    double last_step=0.;
    for (int iteration=0;;++iteration) {
      ConstrainedRecord record;
      record.iteration=iteration;record.evaluations=result.evaluations;
      record.model=e.model;record.mode_constraints=e.constraints;
      record.constraint=std::max(e.constraints[0],e.constraints[1]);record.step=last_step;
      record.metrics_available=false;
      DualDirection d;
      Hp3FeasibleDirection shared;
      auto kkt = [&] {
        auto g=e.model_gradient;
        for (size_t i=0;i<g.size();++i) {
          g[i]+=d.multipliers[0]*e.constraint_gradients[0][i]+
                d.multipliers[1]*e.constraint_gradients[1][i];
          if ((result.m[i]<=o.lower && g[i]>0.) || (result.m[i]>=o.upper && g[i]<0.))
            g[i]=0.;
        }
        const double norm=dual_norm(g);
        const double complementarity=std::max(std::abs(d.multipliers[0]*e.constraints[0]),
                                              std::abs(d.multipliers[1]*e.constraints[1]));
        record.kkt=norm/std::max(result.gradient_reference,std::numeric_limits<double>::min());
        record.complementarity=complementarity/std::max(result.objective_reference,
                                                        std::numeric_limits<double>::min());
        record.mode_multipliers=d.multipliers;
        record.metrics_available=std::isfinite(record.kkt) && std::isfinite(record.complementarity);
        return record.metrics_available && record.kkt<=tolerance && record.complementarity<=tolerance;
      };
      auto certified_kkt = [&] {
        if (!certify || !stationarity) return false;
        const auto proof=stationarity(result.m,e,d.multipliers);
        if (!proof.available || !std::isfinite(proof.stationarity_upper) ||
            !std::isfinite(proof.complementarity_upper) || proof.stationarity_upper<0. ||
            proof.complementarity_upper<0.) return false;
        record.metrics_available=true;
        record.kkt=proof.stationarity_upper;
        record.complementarity=proof.complementarity_upper;
        record.mode_multipliers=d.multipliers;
        return record.kkt<=tolerance && record.complementarity<=tolerance;
      };
      if (!e.differentiable) result.reason="modal stationarity unresolved at phase fold";
      else {
        try {
          result.converged=certify ? certified_kkt() : kkt();
          if (!result.converged && certify && direction_oracle) {
            shared=direction_oracle(result.m,e);
            d.multipliers=shared.multipliers;
            result.converged=certified_kkt();
          }
          if (!result.converged && !certify) {
            record.metrics_available=false;
            std::vector<double> lo,hi;bounds(result.m,o,lo,hi);
            d=dual_direction(*metric,e.model_gradient,e,lo,hi);
            result.converged=kkt();
          }
          if (certify && !result.converged && !(shared.margin>0.) && stationarity) {
            // The legacy tangent QP can supply a multiplier witness only.
            // Failure to generate that witness says nothing about feasibility.
            try {
              if(!metric)metric.reset(new CompactMetric(model_metric(h)));
              std::vector<double> lo,hi;bounds(result.m,o,lo,hi);
              d=dual_direction(*metric,e.model_gradient,e,lo,hi);
              if (d.multipliers[0]>0. || d.multipliers[1]>0.) result.converged=certified_kkt();
            } catch(const std::exception&) {}
          }
          if (result.converged) result.reason=certify ? "HP3 certified approximate first-order stationarity"
                                                      : "dual-mode first-order stationarity satisfied";
        } catch (const std::exception& ex) { result.reason=ex.what(); }
      }
      record.status=result.converged?"stationary":"feasible";
      result.history.push_back(record);
      if (accepted) accepted(result.m,record);
      if (!result.reason.empty()) break;
      if (o.max_iter>0 && iteration>=o.max_iter) {
        result.reason="dual-mode postfit iteration budget";break;
      }
      if (certify) {
        if(o.max_iter<0) {result.reason="HP3 smoothing iteration budget";break;}
        const auto trial_certificate=[&](const std::vector<double>& from,const std::vector<double>& trial,
                                         double alpha,double margin) {
          evaluate(trial,false);
          return certify(from,trial,alpha,margin);
        };
        auto step=hp3_backtrack(result.m,o.lower,o.upper,shared,trial_certificate);
        result.raw_evaluations+=step.evaluated;result.rejected_chains+=step.rejected;
        if(step.model.empty()){result.reason=step.reason;break;}
        e=evaluate(step.model,true);
        result.m=std::move(step.model);last_step=step.step;
        continue;
      }
      if (!(dot(e.model_gradient,d.step)<0.)) {
        result.reason="dual-mode no descent before stationarity";break;
      }
      auto decreasing = [&](const std::vector<double>& trial) {
        if (!in_box(trial)) return false;
        auto dx=trial;
        for (size_t i=0;i<dx.size();++i) dx[i]-=result.m[i];
        const auto hd=metric->apply(dx);
        return dot(e.model_gradient,dx)+.5*dot(dx,hd)<0.;
      };
      auto displaced = [&](const std::vector<double>& base,const std::vector<double>& del,double t) {
        auto point=base;
        for (size_t i=0;i<point.size();++i)
          point[i]=std::max(o.lower,std::min(o.upper,base[i]+t*del[i]));
        return point;
      };
      bool found=false;
      for (double t=1.;t>0.;t*=.5) {
        auto trial=displaced(result.m,d.step,t);
        if (trial==result.m) break;
        if (!decreasing(trial)) { ++result.quadratic_precheck_rejections;continue; }
        ++result.raw_evaluations;
        auto next=evaluate(trial,false);
        if (!feasible(next) && next.differentiable) {
          auto normal=evaluate(trial,true);
          if (normal.differentiable) {
            std::vector<double> lo,hi;bounds(trial,o,lo,hi);
            // Give both modes room for the nonlinear remainder of restoration,
            // including a mode that is already feasible but on its boundary.
            const double violation=std::max({0.,normal.constraints[0],normal.constraints[1]});
            for (double& c:normal.constraints) c+=violation;
            try {
              auto correction=dual_direction(*metric,std::vector<double>(trial.size()),normal,lo,hi);
              auto corrected=displaced(trial,correction.step,1.);
              if (corrected!=trial && decreasing(corrected)) {
                ++result.normal_evaluations;
                trial=std::move(corrected);
                next=evaluate(trial,false);
              }
            } catch (const std::exception&) { ++result.rejected_chains;continue; }
          }
        }
        if (feasible(next) && next.model<e.model) {
          next=evaluate(trial,true);
          if (feasible(next) && next.model<e.model) {
            result.m=std::move(trial);e=std::move(next);last_step=t;found=true;break;
          }
        }
        ++result.rejected_chains;
      }
      if (!found) { result.reason="dual-mode line search unresolved before stationarity";break; }
    }
  } catch (const std::exception& ex) { result.converged=false;result.reason=ex.what(); }
  return result;
}
}
