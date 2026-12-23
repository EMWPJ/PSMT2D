// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/constrained.hpp"
#include "inv2d/compact_metric.hpp"
#include <cstdio>
#include <deque>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d { namespace {
using Guard=std::function<void()>;
// Resource cancellation must escape trial/diagnostic catches, preserving the
// accepted checkpoint rather than being mistaken for a rejected search chain.
struct ResourceStop:std::runtime_error{explicit ResourceStop(const std::string&why):std::runtime_error(why){}};
void check_resource(const Guard&guard){if(guard)try{guard();}catch(const std::exception&e){throw ResourceStop(e.what());}catch(...){throw ResourceStop("constrained resource guard stopped");}}
double dot(const std::vector<double>&a,const std::vector<double>&b){double v=0;for(size_t i=0;i<a.size();++i)v+=a[i]*b[i];return v;}
std::vector<double> times(const CompactMetric&b,const std::vector<double>&v){return b.apply(v);}
// Primal active-set Newton solve of a strictly convex box quadratic.
std::vector<double> box_qp(const CompactMetric&B,const std::vector<double>&g,const std::vector<double>&lo,const std::vector<double>&hi,const Guard&guard={}){
 if(guard)guard();
 int n=g.size();std::vector<double>p(n,0);std::vector<int>active(n,0);
 const double eps=64*std::numeric_limits<double>::epsilon();
 for(int i=0;i<n;++i)if(!std::isfinite(g[i])||!std::isfinite(lo[i])||!std::isfinite(hi[i])||lo[i]>0||hi[i]<0)throw std::runtime_error("invalid box quadratic");
 for(int i=0;i<n;++i){if(p[i]==lo[i])active[i]=-1;else if(p[i]==hi[i])active[i]=1;}
 // Brent exact-state cycle detection: O(n) storage, no iteration/model cap.
 auto cycle_p=p;auto cycle_active=active;size_t cycle_power=1,cycle_length=0;bool first=true;
 for(;;){
  if(guard)guard();
  if(!first){++cycle_length;if(p==cycle_p&&active==cycle_active)throw std::runtime_error("box QP cycling before backward stationarity");if(cycle_length==cycle_power){cycle_p=p;cycle_active=active;cycle_length=0;if(cycle_power<=std::numeric_limits<size_t>::max()/2)cycle_power*=2;}}
  first=false;
  auto grad=times(B,p);auto bound=B.absolute_action_bound(p);const double roundoff=B.action_roundoff_factor();
  std::vector<double> tolerance(n);for(int i=0;i<n;++i){grad[i]+=g[i];if(!std::isfinite(grad[i]))throw std::runtime_error("nonfinite box QP gradient");tolerance[i]=static_cast<double>(static_cast<long double>(roundoff)*(static_cast<long double>(bound[i])+std::abs(static_cast<long double>(g[i]))));}
  std::vector<int>free;bool stationary=true;
  for(int i=0;i<n;++i)if(!active[i]){free.push_back(i);if(std::abs(grad[i])>tolerance[i])stationary=false;}
  if(stationary){
    int release=-1;double violation=0;
    for(int i=0;i<n;++i){double wrong=active[i]==-1?-grad[i]:(active[i]==1?grad[i]:0);if(wrong>tolerance[i]&&wrong>violation){violation=wrong;release=i;}}
    if(release<0)return p;
    active[release]=0;continue;
  }
  std::vector<double> rhs(free.size());for(size_t j=0;j<free.size();++j)rhs[j]=-grad[free[j]];
  auto d=B.solve_free(free,rhs,guard);
  double alpha=1;
  for(size_t j=0;j<free.size();++j){int i=free[j];if(d[j]>0)alpha=std::min(alpha,(hi[i]-p[i])/d[j]);if(d[j]<0)alpha=std::min(alpha,(lo[i]-p[i])/d[j]);}
  bool changed=false,blocked=false;
  for(size_t j=0;j<free.size();++j){
    int i=free[j];double v=std::max(lo[i],std::min(hi[i],p[i]+alpha*d[j]));
    if(d[j]<0 && v<=lo[i]+eps*std::max(1.,std::abs(lo[i]))){v=lo[i];active[i]=-1;blocked=true;}
    if(d[j]>0 && v>=hi[i]-eps*std::max(1.,std::abs(hi[i]))){v=hi[i];active[i]=1;blocked=true;}
    changed=changed||v!=p[i];p[i]=v;
  }
  if(!changed&&!blocked)throw std::runtime_error("box QP no representable progress before backward stationarity");
 }

}
struct Direction{std::vector<double>p;double mu=0;};
Direction direction(const CompactMetric&B,const std::vector<double>&g,const std::vector<double>&a,double c,const std::vector<double>&lo,const std::vector<double>&hi,double warm,const Guard&guard={}){
 // Most steps do not touch box bounds: one factorization solves the exact
 // single-constraint quadratic analytically, avoiding dual bisection factorizations.
 std::vector<double> neg=g;for(double&v:neg)v=-v;
 if(guard)guard();auto xx=B.solve(neg,guard),vv=B.solve(a,guard);
 Eigen::Map<const Eigen::VectorXd> av(a.data(),a.size()),x(xx.data(),xx.size()),v(vv.data(),vv.size());
 double denominator=av.dot(v),mu_direct=0;
 if(c+av.dot(x)>0){if(denominator>0)mu_direct=(c+av.dot(x))/denominator;else mu_direct=std::numeric_limits<double>::infinity();}
 Eigen::VectorXd p_direct=x-mu_direct*v;bool inside=p_direct.allFinite();
 for(size_t i=0;i<g.size();++i)inside=inside&&p_direct[i]>=lo[i]&&p_direct[i]<=hi[i];
 if(inside){Direction d;d.mu=mu_direct;d.p.assign(p_direct.data(),p_direct.data()+p_direct.size());return d;}
 auto solve=[&](double mu){std::vector<double>q=g;for(size_t i=0;i<q.size();++i)q[i]+=mu*a[i];return box_qp(B,q,lo,hi,guard);};
 Direction out;out.p=solve(0);if(c+dot(a,out.p)<=0)return out;
 double l=0,u=std::max(warm,std::numeric_limits<double>::epsilon());std::vector<double>p=solve(u);double residual=c+dot(a,p);
 while(residual>0){if(guard)guard();l=u;u*=2;if(!std::isfinite(u))throw std::runtime_error("linearized constraint infeasible");auto next=solve(u);double nr=c+dot(a,next);if(nr>=residual && next==p)throw std::runtime_error("linearized constraint stalled");p.swap(next);residual=nr;}
 for(;;){if(guard)guard();double middle=.5*(l+u);if(middle==l||middle==u)break;auto q=solve(middle);double r=c+dot(a,q);if(r>0)l=middle;else{u=middle;p.swap(q);}if(u-l<=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(u,1e-100))break;}
 out.mu=u;out.p=std::move(p);return out;
}
// Minimum-B-norm *correction*: its dual is determined by the current
// violation, not fixed at one. Clipping the unit-dual direction first and
// normalizing afterwards changes its orientation when box faces activate.
Direction minimum_linear_normal(const CompactMetric&b,const std::vector<double>&a,double violation,
                                const std::vector<double>&lo,const std::vector<double>&hi,double warm,const Guard&guard={}){
 if(guard)guard();
 if(!(violation>0)||!std::isfinite(violation))throw std::runtime_error("normal requires positive finite violation");
 const double margin=std::min(violation,std::sqrt(std::numeric_limits<double>::epsilon()));
 return direction(b,std::vector<double>(a.size(),0),a,violation+margin,lo,hi,std::max(warm,1.),guard);
}
void bounds(const std::vector<double>&m,const ConstrainedOptions&o,std::vector<double>&lo,std::vector<double>&hi){lo.resize(m.size());hi.resize(m.size());for(size_t i=0;i<m.size();++i){lo[i]=o.lower-m[i];hi[i]=o.upper-m[i];}}
double projected_norm(const std::vector<double>&m,const ConstrainedEvaluation&e,double mu,const ConstrainedOptions&o){double v=0;for(size_t i=0;i<m.size();++i){double g=e.model_gradient[i]+mu*e.constraint_gradient[i];if(m[i]<=o.lower&&g>0)g=0;if(m[i]>=o.upper&&g<0)g=0;v+=g*g;}return std::sqrt(v);}

CompactMetric model_metric(const ModelHessian&h,const Guard&guard={}){
 if(guard)guard();
 const int n=h.n;
 if(n<1||h.row_ptr.size()!=static_cast<size_t>(n+1)||h.row_ptr.front()!=0||h.row_ptr.back()!=static_cast<int>(h.value.size())||h.col.size()!=h.value.size())throw std::runtime_error("invalid model Hessian structure");
 std::vector<Eigen::Triplet<double>> trip;
 for(int i=0;i<n;++i){if(h.row_ptr[i]>h.row_ptr[i+1])throw std::runtime_error("invalid model Hessian row");for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k){if(h.col[k]<0||h.col[k]>=n||!std::isfinite(h.value[k]))throw std::runtime_error("invalid model Hessian value");trip.emplace_back(i,h.col[k],h.value[k]);}}
 Eigen::SparseMatrix<double>b(n,n);b.setFromTriplets(trip.begin(),trip.end());
 Eigen::SparseMatrix<double> difference=b-Eigen::SparseMatrix<double>(b.transpose());
 if(difference.norm()>64*std::numeric_limits<double>::epsilon()*b.norm())throw std::runtime_error("model Hessian must be symmetric");
 Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> check;if(guard)guard();check.compute(b);
 if(check.info()!=Eigen::Success||!check.vectorD().allFinite()||!(check.vectorD().array()>0).all())throw std::runtime_error("model metric must be positive definite");
 return CompactMetric(std::move(b));
}
// Only accepted changes of the normalized constraint gradient enter data BFGS.
// The negative rank-one update acts on C, never on the exact model Hessian.
struct DataSecant {std::vector<double> step, change;};
CompactMetric data_metric(const ModelHessian&h,const ConstrainedEvaluation&e,double mu,
                          const std::deque<DataSecant>&pairs,const CompactMetric&model,const Guard&guard={}){
 if(guard)guard();
 using Matrix=Eigen::SparseMatrix<double>;
 if(!(mu>=0)||!std::isfinite(mu))throw std::runtime_error("invalid data metric multiplier");
 const int n=h.n;const bool supplied=!e.data_diagonal.empty()||!e.data_columns.empty();
 if(!e.data_diagonal.empty()&&e.data_diagonal.size()!=static_cast<size_t>(n))throw std::runtime_error("data metric diagonal size");
 for(double v:e.data_diagonal)if(!std::isfinite(v)||v<0)throw std::runtime_error("invalid data metric diagonal");
 for(const auto&column:e.data_columns){if(column.size()!=static_cast<size_t>(n))throw std::runtime_error("data metric column size");for(double v:column)if(!std::isfinite(v))throw std::runtime_error("invalid data metric column");}
 double gamma=1;
 if(!supplied)for(auto it=pairs.rbegin();it!=pairs.rend();++it){
  const double sy=dot(it->step,it->change);
  if(sy>0){auto inverse=model.solve(it->change,guard);double yy=dot(it->change,inverse);if(yy>0&&std::isfinite(yy/sy)){gamma=yy/sy;break;}}
 }
 std::vector<Eigen::Triplet<double>>base_entries,data_entries;
 double maximum=0;
 for(int i=0;i<n;++i)for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k){
  const double v=h.value[k];base_entries.emplace_back(i,h.col[k],v);
  if(i==h.col[k])maximum=std::max(maximum,std::abs(v));
  if(!supplied&&mu>0){base_entries.emplace_back(i,h.col[k],mu*gamma*v);data_entries.emplace_back(i,h.col[k],mu*gamma*v);}
 }
 if(supplied){
  for(int i=0;i<n;++i)if(!e.data_diagonal.empty())maximum=std::max(maximum,std::abs(mu*e.data_diagonal[i]));
  double floor=std::sqrt(std::numeric_limits<double>::epsilon())*maximum;if(!(floor>0))floor=std::numeric_limits<double>::epsilon();
  for(int i=0;i<n;++i){double v=floor+(e.data_diagonal.empty()?0.:mu*e.data_diagonal[i]);base_entries.emplace_back(i,i,v);data_entries.emplace_back(i,i,v);}
 }
 Matrix base(n,n),data(n,n);base.setFromTriplets(base_entries.begin(),base_entries.end());data.setFromTriplets(data_entries.begin(),data_entries.end());
 CompactMetric out(std::move(base),std::move(data));
 if(mu>0){
  for(const auto&column:e.data_columns){if(guard)guard();auto scaled=column;for(double&v:scaled)v*=std::sqrt(mu);out.add_positive_column(scaled);}
  for(const auto&pair:pairs){if(guard)guard();auto change=pair.change;for(double&v:change)v*=mu;out.update(pair.step,change);}
 }
 return out;
}
bool same_hessian(const ModelHessian&a,const ModelHessian&b){return a.n==b.n&&a.row_ptr==b.row_ptr&&a.col==b.col&&a.value==b.value;}
} // namespace
ConstrainedResult refine_feasible_arc(const ConstrainedOracle&oracle,const std::vector<double>&initial,const ConstrainedOptions&o,const ConstrainedAccepted&accepted){
 ConstrainedResult result;result.m=initial;
 const Guard guard=oracle.resource_guard?Guard([&]{check_resource(oracle.resource_guard);}):Guard();
 try{
  if(guard)guard();
  if(!oracle.gradient||!oracle.value||initial.empty()||!std::isfinite(o.lower)||!std::isfinite(o.upper)||!(o.upper>o.lower)||!std::isfinite(o.initial_multiplier)||o.initial_multiplier<0)throw std::runtime_error("invalid feasible arc options");
  for(double x:initial)if(!std::isfinite(x)||x<o.lower||x>o.upper)throw std::runtime_error("feasible arc initial box infeasible");
  ModelHessian frozen;bool have_frozen=false;
  auto gradient=[&](const std::vector<double>&m){
   if(guard)guard();
   ++result.gradient_evaluations;auto e=oracle.gradient(m);const size_t n=m.size();
   if(e.known_unconstrained_model_minimum)--result.gradient_evaluations;
   if(!e.exact_quadratic_model)throw std::runtime_error("feasible arc requires exact quadratic model");
   if(!std::isfinite(e.model)||!std::isfinite(e.constraint)||e.model_gradient.size()!=n||e.constraint_gradient.size()!=n||e.curvature.n!=static_cast<int>(n)||e.residuals.empty())throw std::runtime_error("invalid feasible arc evaluation");
   for(size_t i=0;i<n;++i)if(!std::isfinite(e.model_gradient[i])||!std::isfinite(e.constraint_gradient[i]))throw std::runtime_error("nonfinite feasible arc derivative");
   if(e.known_unconstrained_model_minimum)for(double v:e.model_gradient)if(v!=0)throw std::runtime_error("known model minimum has nonzero model gradient");
   long double norm=0;for(double v:e.residuals){if(!std::isfinite(v))throw std::runtime_error("nonfinite residual");norm+=static_cast<long double>(v)*v;}
   if(std::abs(norm-(1.L+e.constraint))>std::sqrt(std::numeric_limits<double>::epsilon())*std::max(1.L,norm))throw std::runtime_error("residual and constraint normalization disagree");
   if(have_frozen&&!same_hessian(frozen,e.curvature))throw std::runtime_error("exact model Hessian changed");
   return e;
  };
  ++result.evaluations;auto e=gradient(result.m);if(e.constraint>0)throw std::runtime_error("postfit initial RMS is infeasible");
  frozen=e.curvature;have_frozen=true;auto model=model_metric(frozen,guard);
  double mu=o.initial_multiplier;const double tol=std::sqrt(std::numeric_limits<float>::epsilon()),eps=std::numeric_limits<double>::epsilon();
  result.gradient_reference=std::max(std::sqrt(dot(e.model_gradient,e.model_gradient)),mu*std::sqrt(dot(e.constraint_gradient,e.constraint_gradient)));
  result.objective_reference=std::max(std::abs(e.model),mu*std::max(1.,std::abs(e.constraint)));
  // The oracle has proved an exact unconstrained minimum (e.g. m==prior).
  // A zero gradient of a validated SPD quadratic is a global model minimum;
  // feasibility then supplies the constrained global certificate with mu=0.
  // No tolerance, data metric, QP, JVP, AD or probe is needed for this case.
  if(e.known_unconstrained_model_minimum){
   ConstrainedRecord row;row.evaluations=result.evaluations;row.model=e.model;row.constraint=e.constraint;
   row.multiplier=0;row.kkt=0;row.complementarity=0;
   result.history.push_back(row);if(accepted)accepted(result.m,row);
   result.converged=true;result.reason="exact model minimum feasible";return result;
  }
  auto value=[&](const std::vector<double>&m,bool normal){if(guard)guard();++result.evaluations;if(normal)++result.normal_evaluations;else ++result.raw_evaluations;double c=oracle.value(m);if(!std::isfinite(c))throw std::runtime_error("nonfinite feasible arc value");return c;};

  int iter=0;double last_step=0;std::deque<DataSecant>pairs; 
  const size_t memory=static_cast<size_t>(std::ceil(std::log2(initial.size()+1.)));
  for(;;){
   if(guard)guard();
   if(e.known_unconstrained_model_minimum){
    ConstrainedRecord row;row.iteration=iter;row.evaluations=result.evaluations;row.model=e.model;row.constraint=e.constraint;row.step=last_step;
    row.multiplier=0;row.kkt=0;row.complementarity=0;
    result.history.push_back(row);if(accepted)accepted(result.m,row);
    result.converged=true;result.reason="exact model minimum feasible";return result;
   }
   std::vector<double>lo,hi;bounds(result.m,o,lo,hi);
   auto search=data_metric(frozen,e,mu,pairs,model,guard);
   auto tangent=direction(search,e.model_gradient,e.constraint_gradient,e.constraint,lo,hi,mu,guard);mu=tangent.mu;
   ConstrainedRecord row;row.iteration=iter;row.evaluations=result.evaluations;row.model=e.model;row.constraint=e.constraint;row.multiplier=mu;row.step=last_step;
   row.kkt=projected_norm(result.m,e,mu,o)/std::max(result.gradient_reference,std::numeric_limits<double>::min());
   row.complementarity=mu*std::abs(e.constraint)/std::max(result.objective_reference,std::numeric_limits<double>::min());
   result.history.push_back(row);if(accepted)accepted(result.m,row);
   if(row.kkt<=tol&&row.complementarity<=tol){result.converged=true;result.reason="constrained KKT satisfied";break;}
   if(o.max_iter>0&&iter>=o.max_iter){result.reason="constrained resource iteration budget";break;}
   // v3: retain the full baseline SQP tangent. A residual-GN QCQP must
   // not pre-shrink it before actual nonlinear feasibility is evaluated.
   // The frozen metric normal starts from the existing base AD derivative;
   // subsequent correction slopes come only from true-value scalar secants.
   std::vector<double>normal(initial.size(),0);double nnorm=0;
   if(!oracle.constraint_gradient){
    normal=box_qp(search,e.constraint_gradient,lo,hi,guard);
    if(guard)guard();auto hn=model.apply(normal);nnorm=std::sqrt(std::max(0.,dot(normal,hn)));
    if(nnorm>0&&std::isfinite(nnorm))for(double&v:normal)v/=nnorm;
    else {std::fill(normal.begin(),normal.end(),0);nnorm=0;}
   }
   const auto&delta=tangent.p;
   const double slope=dot(e.model_gradient,delta);
   if(!(slope<0)){result.reason="feasible arc non-descent before KKT";break;}
   auto exact_model=[&](const std::vector<double>&point){if(guard)guard();auto diff=point;for(size_t i=0;i<diff.size();++i)diff[i]-=result.m[i];auto hd=model.apply(diff);long double v=e.model;for(size_t i=0;i<diff.size();++i)v+=static_cast<long double>(diff[i])*(e.model_gradient[i]+.5L*hd[i]);return static_cast<double>(v);};
   auto precheck=[&](const std::vector<double>&point,double alpha){for(double v:point)if(!std::isfinite(v)||v<o.lower||v>o.upper){++result.quadratic_precheck_rejections;return false;}const double r=exact_model(point);bool ok=std::isfinite(r)&&r<e.model&&r<=e.model+1e-4*alpha*slope;if(!ok)++result.quadratic_precheck_rejections;return ok;};
   bool found=false;std::string last_oracle_error;
   for(double alpha=1;alpha>eps;alpha*=.5){
    if(guard)guard();
    auto raw=result.m;for(size_t i=0;i<raw.size();++i)raw[i]+=alpha*delta[i];
    if(raw==result.m)break;
    if(!precheck(raw,alpha)){++result.rejected_chains;continue;}
    try{
     auto trial=raw;double c=value(trial,false);
     auto chain_normal=normal;auto chain_gradient=e.constraint_gradient;double chain_norm=nnorm;
     // v4: one deferred JT at the actual infeasible raw point reuses that
     // value's factors. It must not refresh accepted-point probes or BFGS.
     // Without this optional oracle operation the v3 frozen-base arc remains.
     if(c>0&&oracle.constraint_gradient){
      if(guard)guard();
      ++result.gradient_evaluations;++result.restoration_gradient_evaluations;
      chain_gradient=oracle.constraint_gradient(raw);
      if(chain_gradient.size()!=raw.size())throw std::runtime_error("raw constraint gradient size");
      for(double v:chain_gradient)if(!std::isfinite(v))throw std::runtime_error("nonfinite raw constraint gradient");
      std::vector<double>raw_lo,raw_hi;bounds(raw,o,raw_lo,raw_hi);
      // v5 restores the baseline c-scaled minimum-norm linear subproblem.
      auto restoration=minimum_linear_normal(search,chain_gradient,c,raw_lo,raw_hi,mu,guard);
      chain_normal=std::move(restoration.p);
      if(guard)guard();auto hraw=model.apply(chain_normal);chain_norm=std::sqrt(std::max(0.,dot(chain_normal,hraw)));
      if(chain_norm>0&&std::isfinite(chain_norm))for(double&v:chain_normal)v/=chain_norm;
      else {std::fill(chain_normal.begin(),chain_normal.end(),0);chain_norm=0;}
     }
     if(c>0&&chain_norm>0){
      // Restrict the frozen chain normal scalar correction by the box and exact
      // model Armijo parabola before any further PDE evaluations.
      double upper=std::numeric_limits<double>::infinity();
      for(size_t i=0;i<chain_normal.size();++i){if(chain_normal[i]>0)upper=std::min(upper,(o.upper-raw[i])/chain_normal[i]);else if(chain_normal[i]<0)upper=std::min(upper,(o.lower-raw[i])/chain_normal[i]);}
      auto diff=raw;for(size_t i=0;i<diff.size();++i)diff[i]-=result.m[i];if(guard)guard();auto hd=model.apply(diff);if(guard)guard();auto hnormal=model.apply(chain_normal);
      const double aq=.5*dot(chain_normal,hnormal),bq=dot(e.model_gradient,chain_normal)+dot(hd,chain_normal),cq=exact_model(raw)-(e.model+1e-4*alpha*slope);
      const double discriminant=bq*bq-4*aq*cq;
      if(aq>0&&discriminant>=0){double root=bq>=0?(-2*cq)/(bq+std::sqrt(discriminant)):(-bq+std::sqrt(discriminant))/(2*aq);upper=std::min(upper,root);}
      else upper=0;
      double derivative=dot(chain_gradient,chain_normal),position=0;
      // After each strictly improving value sample, use the scalar secant.
      // A non-improving/non-inward frozen normal rejects this arc; alpha
      // backtracking is the safeguard for nonmonotone nonlinear constraints.
      while(c>0&&derivative<0&&upper>position){
       if(guard)guard();
       double next=position+(c+std::min(c,std::sqrt(eps)))/(-derivative);
       next=std::min(next,upper);if(!(next>position)||!std::isfinite(next))break;
       auto corrected=raw;for(size_t i=0;i<corrected.size();++i)corrected[i]+=next*chain_normal[i];
       if(corrected==trial||!precheck(corrected,alpha))break;
       double nc=value(corrected,true);if(!(nc<c))break;
       derivative=(nc-c)/(next-position);position=next;c=nc;trial=std::move(corrected);
      }
     }
     if(c<=0&&precheck(trial,alpha)){
      auto next=gradient(trial);
      if(next.constraint>0)throw std::runtime_error("value/gradient feasibility mismatch");
      const double expected=exact_model(trial);
      if(std::abs(next.model-expected)>std::sqrt(eps)*std::max({1.,std::abs(next.model),std::abs(expected)}))throw std::runtime_error("exact quadratic model prediction mismatch");
      DataSecant pair;pair.step=trial;pair.change=next.constraint_gradient;
      for(size_t i=0;i<trial.size();++i){pair.step[i]-=result.m[i];pair.change[i]-=e.constraint_gradient[i];}
      pairs.push_back(std::move(pair));while(pairs.size()>memory)pairs.pop_front();
      result.m=std::move(trial);e=std::move(next);last_step=alpha;found=true;break;
     }
    }catch(const ResourceStop&){throw;}catch(const std::exception&ex){last_oracle_error=ex.what(); /* Preserve accepted checkpoint. */ }
    ++result.rejected_chains;
   }
   if(!found){result.reason="feasible arc value line search stalled before KKT";if(!last_oracle_error.empty())result.reason+="; last oracle error: "+last_oracle_error;break;}
   ++iter;
  }
 }catch(const std::exception&ex){result.reason=ex.what();}
 return result;
}
}
