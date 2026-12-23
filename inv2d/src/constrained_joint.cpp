// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/constrained.hpp"
#include "inv2d/arc_qcqp.hpp"
#include <Eigen/LU>
#include <memory>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace inv2d { namespace {
// Sparse frozen H plus signed data-only rank-one terms. Kept local because
// CompactMetric::update damps a positive seed, whereas this C starts at zero.
class JointMetric {
 using Matrix=Eigen::SparseMatrix<double>;
 Matrix base_, update_base_;
 size_t max_row_terms_=0;
 void count_row_terms(){std::vector<size_t>count(base_.rows(),0);for(int col=0;col<base_.outerSize();++col)for(Matrix::InnerIterator it(base_,col);it;++it)max_row_terms_=std::max(max_row_terms_,++count[it.row()]);}
 std::vector<Eigen::VectorXd> columns_;
 std::vector<double> coefficients_;
 struct Factor {
  std::vector<int> free;
  Eigen::SimplicialLDLT<Matrix> sparse;
  Eigen::MatrixXd U,Z;
  Eigen::FullPivLU<Eigen::MatrixXd> small;
  Eigen::VectorXd raw(const Eigen::VectorXd&rhs,const std::function<void()>&guard)const{
   if(guard)guard();Eigen::VectorXd x=sparse.solve(rhs);
   if(U.cols()){if(guard)guard();x-=Z*small.solve(U.transpose()*x);}
   return x;
  }
 };
 mutable std::unique_ptr<Factor> cached_;
 const Factor& factor(const std::vector<int>&free,const std::function<void()>&guard)const{
  if(guard)guard();
  if(cached_&&cached_->free==free)return *cached_;
  std::unique_ptr<Factor> f(new Factor);f->free=free;
  std::vector<int>map(base_.rows(),-1);for(size_t j=0;j<free.size();++j)map[free[j]]=j;
  std::vector<Eigen::Triplet<double>>t;
  for(int col=0;col<base_.outerSize();++col)if(map[col]>=0)for(Matrix::InnerIterator it(base_,col);it;++it)if(map[it.row()]>=0)t.emplace_back(map[it.row()],map[col],it.value());
  Matrix sub(free.size(),free.size());sub.setFromTriplets(t.begin(),t.end());if(guard)guard();f->sparse.compute(sub);
  if(f->sparse.info()!=Eigen::Success)throw std::runtime_error("compact sparse factorization failed");
  f->U.resize(free.size(),columns_.size());
  for(size_t k=0;k<columns_.size();++k)for(size_t j=0;j<free.size();++j)f->U(j,k)=columns_[k][free[j]];
  if(f->U.cols()){
   if(guard)guard();f->Z=f->sparse.solve(f->U);
   if(guard)guard();Eigen::MatrixXd small=f->U.transpose()*f->Z;
   for(size_t k=0;k<coefficients_.size();++k)small(k,k)+=1/coefficients_[k];
   if(guard)guard();f->small.compute(small);
   if(!f->small.isInvertible())throw std::runtime_error("compact Woodbury system singular");
  }
  cached_=std::move(f);return *cached_;
 }
 public:

 void add_signed(const std::vector<double>&column,double sign){
  if(column.size()!=static_cast<size_t>(base_.rows()))throw std::runtime_error("joint signed column size");
  Eigen::Map<const Eigen::VectorXd>v(column.data(),column.size());if(!v.allFinite()||(sign!=1&&sign!=-1))throw std::runtime_error("joint signed column invalid");
  columns_.push_back(v);coefficients_.push_back(sign);cached_.reset();
 }
 JointMetric()=default;
 explicit JointMetric(Matrix base):base_(std::move(base)){count_row_terms();}
 JointMetric(JointMetric&&)=default;
 JointMetric&operator=(JointMetric&&)=default;
 std::vector<double> apply(const std::vector<double>&v)const{
  Eigen::Map<const Eigen::VectorXd>x(v.data(),v.size());Eigen::VectorXd r=base_*x;
  for(size_t k=0;k<columns_.size();++k)r.noalias()+=coefficients_[k]*columns_[k]*columns_[k].dot(x);
  return {r.data(),r.data()+r.size()};
 }
 // Absolute contribution bound of the represented operator, without cancelling
 // signed secant columns: |B0||v| + sum |ck| |uk| (|uk|^T |v|).
 std::vector<double> absolute_action_bound(const std::vector<double>&v)const{
  if(v.size()!=static_cast<size_t>(base_.rows()))throw std::runtime_error("compact absolute action size");
  std::vector<long double>r(v.size(),0);for(double x:v)if(!std::isfinite(x))throw std::runtime_error("compact absolute action nonfinite");
  for(int col=0;col<base_.outerSize();++col)for(Matrix::InnerIterator it(base_,col);it;++it)r[it.row()]+=std::abs(static_cast<long double>(it.value()))*std::abs(static_cast<long double>(v[col]));
  for(size_t k=0;k<columns_.size();++k){long double dot=0;for(size_t i=0;i<v.size();++i)dot+=std::abs(static_cast<long double>(columns_[k][i]))*std::abs(static_cast<long double>(v[i]));for(size_t i=0;i<v.size();++i)r[i]+=std::abs(static_cast<long double>(coefficients_[k])*columns_[k][i])*dot;}
  std::vector<double>out(v.size());for(size_t i=0;i<v.size();++i){out[i]=static_cast<double>(r[i]);if(!std::isfinite(out[i]))throw std::runtime_error("compact absolute action overflow");if(r[i]>0)out[i]=std::nextafter(out[i],std::numeric_limits<double>::infinity());if(!std::isfinite(out[i]))throw std::runtime_error("compact absolute action overflow");}return out;
 }
 // Standard gamma_k arithmetic bound. Include full-length low-rank dot products,
 // not just the sparse stencil; 64 retains the existing local arithmetic margin.
 double action_roundoff_factor()const{
  const long double ops=std::max(64.L,2.L*max_row_terms_+(columns_.empty()?0.L:2.L*base_.rows()+4.L*columns_.size())+4.L);
  const long double x=ops*std::numeric_limits<double>::epsilon();if(!(x<1))throw std::runtime_error("compact roundoff bound overflow");return std::nextafter(static_cast<double>(x/(1-x)),std::numeric_limits<double>::infinity());
 }
 std::vector<double> solve_free(const std::vector<int>&free,const std::vector<double>&rhs,const std::function<void()>&guard={})const{
  if(guard)guard();
  if(free.size()!=rhs.size())throw std::runtime_error("compact free solve size");
  if(free.empty())return {};
  const Factor&f=factor(free,guard);Eigen::Map<const Eigen::VectorXd>r(rhs.data(),rhs.size());Eigen::VectorXd x=f.raw(r,guard);
  double previous=std::numeric_limits<double>::infinity();
  for(;;){
   if(guard)guard();
   std::vector<double>full(base_.rows(),0);for(size_t j=0;j<free.size();++j)full[free[j]]=x[j];auto action=apply(full);
   Eigen::VectorXd residual(r.size());for(size_t j=0;j<free.size();++j)residual[j]=r[j]-action[free[j]];
   auto bound=absolute_action_bound(full);bool backward_stable=true;const double roundoff=action_roundoff_factor();
   for(size_t j=0;j<free.size();++j){if(!std::isfinite(residual[j]))throw std::runtime_error("compact solve nonfinite residual");const long double tolerance=static_cast<long double>(roundoff)*(static_cast<long double>(bound[free[j]])+std::abs(static_cast<long double>(rhs[j])));if(std::abs(static_cast<long double>(residual[j]))>tolerance)backward_stable=false;}
   double norm=residual.norm();if(backward_stable)break;
   if(!std::isfinite(norm)||norm>=previous)throw std::runtime_error("compact solve inaccurate");previous=norm;x+=f.raw(residual,guard);
  }
  if(!x.allFinite())throw std::runtime_error("compact solve nonfinite");
  return {x.data(),x.data()+x.size()};
 }
 std::vector<double> solve(const std::vector<double>&rhs,const std::function<void()>&guard={})const{if(guard)guard();std::vector<int>free(rhs.size());for(size_t i=0;i<free.size();++i)free[i]=i;return solve_free(free,rhs,guard);}
};
using Guard=std::function<void()>;
// Resource cancellation must escape trial/diagnostic catches, preserving the
// accepted checkpoint rather than being mistaken for a rejected search chain.
struct ResourceStop:std::runtime_error{explicit ResourceStop(const std::string&why):std::runtime_error(why){}};
void check_resource(const Guard&guard){if(guard)try{guard();}catch(const std::exception&e){throw ResourceStop(e.what());}catch(...){throw ResourceStop("constrained resource guard stopped");}}
double dot(const std::vector<double>&a,const std::vector<double>&b){double v=0;for(size_t i=0;i<a.size();++i)v+=a[i]*b[i];return v;}
std::vector<double> times(const JointMetric&b,const std::vector<double>&v){return b.apply(v);}
// Primal active-set Newton solve of a strictly convex box quadratic.
std::vector<double> box_qp(const JointMetric&B,const std::vector<double>&g,const std::vector<double>&lo,const std::vector<double>&hi,const Guard&guard={}){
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
Direction direction(const JointMetric&B,const std::vector<double>&g,const std::vector<double>&a,double c,const std::vector<double>&lo,const std::vector<double>&hi,double warm,const Guard&guard={},bool unboxed_seed=false){
 // Most steps do not touch box bounds: one factorization solves the exact
 // single-constraint quadratic analytically, avoiding dual bisection factorizations.
 std::vector<double> neg=g;for(double&v:neg)v=-v;
 if(guard)guard();auto xx=B.solve(neg,guard),vv=B.solve(a,guard);
 Eigen::Map<const Eigen::VectorXd> av(a.data(),a.size()),x(xx.data(),xx.size()),v(vv.data(),vv.size());
 double denominator=av.dot(v),mu_direct=0;
 if(c+av.dot(x)>0){if(denominator>0)mu_direct=(c+av.dot(x))/denominator;else mu_direct=std::numeric_limits<double>::infinity();}
 Eigen::VectorXd p_direct=x-mu_direct*v;bool inside=p_direct.allFinite();
 for(size_t i=0;i<g.size();++i)inside=inside&&p_direct[i]>=lo[i]&&p_direct[i]<=hi[i];
 if(inside||(unboxed_seed&&p_direct.allFinite())){Direction d;d.mu=mu_direct;d.p.assign(p_direct.data(),p_direct.data()+p_direct.size());return d;}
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
Direction minimum_linear_normal(const JointMetric&b,const std::vector<double>&a,double violation,
                                const std::vector<double>&lo,const std::vector<double>&hi,double warm,const Guard&guard={}){
 if(guard)guard();
 if(!(violation>0)||!std::isfinite(violation))throw std::runtime_error("normal requires positive finite violation");
 const double margin=std::min(violation,std::sqrt(std::numeric_limits<double>::epsilon()));
 return direction(b,std::vector<double>(a.size(),0),a,violation+margin,lo,hi,std::max(warm,1.),guard);
}
void bounds(const std::vector<double>&m,const ConstrainedOptions&o,std::vector<double>&lo,std::vector<double>&hi){lo.resize(m.size());hi.resize(m.size());for(size_t i=0;i<m.size();++i){lo[i]=o.lower-m[i];hi[i]=o.upper-m[i];}}

JointMetric model_metric(const ModelHessian&h,const Guard&guard={}){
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
 return JointMetric(std::move(b));
}
// C starts at exactly zero. Store signed rank-one terms; only positive
// arithmetic-resolved s^T y is admitted, without Powell damping or a seed.
struct DataPSD {
 std::vector<std::vector<double>> columns;
 std::vector<double> signs;
 std::vector<double> apply(const std::vector<double>&s,const Guard&guard={})const{
  std::vector<double>out(s.size(),0);for(size_t k=0;k<columns.size();++k){if(guard)guard();double a=signs[k]*dot(columns[k],s);for(size_t i=0;i<s.size();++i)out[i]+=a*columns[k][i];}return out;
 }
 bool update(const std::vector<double>&s,const std::vector<double>&y,const Guard&guard={}){
  if(guard)guard();
  long double sy=0,absolute=0;for(size_t i=0;i<s.size();++i){long double t=static_cast<long double>(s[i])*y[i];sy+=t;absolute+=std::abs(t);}
  const long double ne=(2.L*s.size()+4)*std::numeric_limits<double>::epsilon();
  if(!(ne<1)||!std::isfinite(sy)||sy<=ne/(1-ne)*absolute)return false;
  auto cs=apply(s,guard);long double scs=0;
  for(size_t i=0;i<s.size();++i)scs+=static_cast<long double>(s[i])*cs[i];
  // Bound the computed signed operator action before trusting its denominator.
  // |s|^T sum_k |u_k| |u_k|^T |s| includes cancellation inside each u_k^T s
  // as well as between signed rank-one terms. No scale/floor is introduced.
  long double absolute_action=0;bool proven_zero=true;
  for(const auto&column:columns){
   if(guard)guard();long double a=0;
   for(size_t i=0;i<s.size();++i){
    a+=std::abs(static_cast<long double>(column[i])*s[i]);
    // Nonzero operands may underflow in double multiplication; inspect operands.
    if(column[i]!=0&&s[i]!=0)proven_zero=false;
   }
   absolute_action+=a*a;
  }
  const long double operations=6.L*s.size()+4.L*columns.size()+16;
  const long double error=operations*std::numeric_limits<double>::epsilon();
  if(!(error<1)||!std::isfinite(absolute_action)||!std::isfinite(scs))return false;
  const long double denominator_error=error/(1-error)*absolute_action;
  if(!proven_zero&&!(scs>denominator_error))return false;
  auto positive=y;for(double&v:positive){v/=std::sqrt(sy);if(!std::isfinite(v))return false;}
  if(!proven_zero)for(double&v:cs){v/=std::sqrt(scs);if(!std::isfinite(v))return false;}
  if(guard)guard();
  // Reserve both arrays before mutating their logical contents. A cancelled or
  // unresolved update leaves the entire previous PSD representation untouched.
  columns.reserve(columns.size()+(proven_zero?1:2));signs.reserve(signs.size()+(proven_zero?1:2));
  if(!proven_zero){columns.push_back(std::move(cs));signs.push_back(-1);}
  columns.push_back(std::move(positive));signs.push_back(1);return true;
 }
 JointMetric metric(const ModelHessian&h,double mu,const Guard&guard)const{
  auto b=model_metric(h,guard);if(!(mu>=0)||!std::isfinite(mu))throw std::runtime_error("invalid joint multiplier");
  if(mu>0)for(size_t k=0;k<columns.size();++k){if(guard)guard();auto col=columns[k];for(double&v:col)v*=std::sqrt(mu);b.add_signed(col,signs[k]);}return b;
 }
};
bool same_hessian(const ModelHessian&a,const ModelHessian&b){return a.n==b.n&&a.row_ptr==b.row_ptr&&a.col==b.col&&a.value==b.value;}
std::vector<double> projected(const std::vector<double>&m,const ConstrainedEvaluation&e,double mu,const ConstrainedOptions&o){
 auto v=e.model_gradient;for(size_t i=0;i<v.size();++i){v[i]+=mu*e.constraint_gradient[i];if((m[i]<=o.lower&&v[i]>0)||(m[i]>=o.upper&&v[i]<0))v[i]=0;}return v;
}
ConstrainedRecord record(const std::vector<double>&m,const ConstrainedEvaluation&e,double mu,const ConstrainedOptions&o,const JointMetric&h,double R0,int iter,int eval,double step,const Guard&guard={}){
 if(guard)guard();
 ConstrainedRecord r;r.iteration=iter;r.evaluations=eval;r.model=e.model;r.constraint=e.constraint;r.multiplier=mu;r.step=step;
 auto v=projected(m,e,mu,o);auto hv=h.solve(v,guard);r.stationarity=r.kkt=std::sqrt(std::max(0.,dot(v,hv)))/(std::sqrt(R0)*std::sqrt(2.));
 r.primal=std::max(e.constraint,0.);r.dual=std::max(-mu,0.);r.complementarity=std::abs(mu*e.constraint)/R0;
 // Fitted H-dual angle is a diagnostic only and is never substituted for mu.
 auto ig=h.solve(e.model_gradient,guard),ia=h.solve(e.constraint_gradient,guard);double aa=dot(e.constraint_gradient,ia),gg=dot(e.model_gradient,ig),ga=dot(e.model_gradient,ia);
 r.best_fit_multiplier=aa>0?std::max(0.,-ga/aa):0;
 r.q_best=r.best_fit_stationarity=std::sqrt(std::max(0.,gg+2*r.best_fit_multiplier*ga+r.best_fit_multiplier*r.best_fit_multiplier*aa))/(std::sqrt(R0)*std::sqrt(2.));
 r.angle=aa>0&&gg>0?std::acos(std::max(-1.,std::min(1.,-ga/std::sqrt(aa*gg)))):0;
 r.status="current";return r;
}
// Actual residual Jacobian data ball in at most two H-orthonormal directions.
// It is a predictor only; no accepted point is certified by this approximation.
struct Predictor {Direction direction;double scale=1;bool solved=false;};
Predictor residual_predictor(const ConstrainedOracle&oracle,const std::vector<double>&m,
 const ConstrainedEvaluation&e,const JointMetric&H,const JointMetric&B,const Direction&tangent,
 const std::vector<double>&lo,const std::vector<double>&hi,ConstrainedResult&result,
 const Guard&guard,const Guard&submit){
 Predictor out;out.direction=tangent;
 auto hp=H.apply(tangent.p);double pp=dot(tangent.p,hp);if(!(pp>0))return out;
 std::vector<std::vector<double>>D;auto p=tangent.p;for(double&v:p)v/=std::sqrt(pp);D.push_back(p);
 auto normal=B.solve(e.constraint_gradient,guard);for(double&v:normal)v=-v;
 auto hn=H.apply(normal);double nn=std::max(0.,dot(normal,hn));double overlap=dot(p,hn);
 for(size_t i=0;i<normal.size();++i)normal[i]-=overlap*p[i];
 hn=H.apply(normal);double independent=std::max(0.,dot(normal,hn));
 const double arithmetic=(2*m.size()+128)*std::numeric_limits<double>::epsilon();
 if(independent>arithmetic*arithmetic*nn){for(double&v:normal)v/=std::sqrt(independent);D.push_back(normal);}
 std::vector<std::vector<double>>JD;
 for(const auto&d:D){
  if(guard)guard();++result.jvp_evaluations;auto q=oracle.jvp(m,d);
  if(q.size()!=e.residuals.size())throw std::runtime_error("joint normalized JVP size");
  for(double v:q)if(!std::isfinite(v))throw std::runtime_error("joint normalized JVP nonfinite");
  const double expected=dot(e.constraint_gradient,d),actual=2*dot(e.residuals,q);
  if(std::abs(actual-expected)>std::sqrt(std::numeric_limits<double>::epsilon())*std::max({1.,std::abs(expected),std::abs(actual)}))throw std::runtime_error("joint normalized JVP/covector mismatch");
  JD.push_back(std::move(q));
 }
 ArcQCQP problem;problem.K={{0,0,0,1}};problem.G={{0,0,0,0}};
 long double residual_norm=0;for(double v:e.residuals)residual_norm+=static_cast<long double>(v)*v;
 problem.c=static_cast<double>(residual_norm-1);
 const long double sum_error=(2.L*e.residuals.size()+4)*std::numeric_limits<double>::epsilon();
 if(problem.c>0&&problem.c<=sum_error*std::max(1.L,residual_norm))problem.c=0;
 if(problem.c>0)throw std::runtime_error("joint residual-ball origin infeasible");
 for(size_t i=0;i<D.size();++i){
  problem.b[i]=dot(D[i],e.model_gradient);problem.h[i]=dot(JD[i],e.residuals);
  for(size_t j=0;j<D.size();++j){auto hd=H.apply(D[j]);problem.K[2*i+j]=dot(D[i],hd);problem.G[2*i+j]=dot(JD[i],JD[j]);}
 }
 // No box rows: avoid the generic solver's quadratic face enumeration. Common
 // scaling towards its feasible origin preserves both ball and model descent.
 submit();auto solution=solve_arc_qcqp(problem);if(guard)guard();
 if(!solution.success)throw std::runtime_error("joint residual-ball predictor: "+solution.reason);
 out.solved=true;out.direction.mu=solution.mu;out.direction.p.assign(m.size(),0);
 for(size_t j=0;j<D.size();++j)for(size_t i=0;i<m.size();++i)out.direction.p[i]+=solution.y[j]*D[j][i];
 for(size_t i=0;i<m.size();++i){double v=out.direction.p[i];if(v>0)out.scale=std::min(out.scale,hi[i]/v);if(v<0)out.scale=std::min(out.scale,lo[i]/v);}
 out.scale=std::max(0.,std::min(1.,out.scale));for(double&v:out.direction.p)v*=out.scale;
 return out;
}
ConstrainedRecord unavailable(const ConstrainedEvaluation&e,double mu,int iter,int evaluations,double step){
 ConstrainedRecord row;row.iteration=iter;row.evaluations=evaluations;row.model=e.model;row.constraint=e.constraint;row.multiplier=mu;row.step=step;
 row.metrics_available=false;row.kkt=row.stationarity=row.complementarity=row.q_best=row.angle=row.best_fit_multiplier=row.best_fit_stationarity=std::numeric_limits<double>::quiet_NaN();
 row.primal=std::max(e.constraint,0.);row.dual=std::max(-mu,0.);row.status="diagnostics unavailable";return row;
}
} // namespace
ConstrainedResult refine_joint_kkt(const ConstrainedOracle&oracle,const std::vector<double>&initial,const ConstrainedOptions&o,const ConstrainedAccepted&accepted){
 ConstrainedResult result;result.m=initial;
 const Guard guard=oracle.resource_guard?Guard([&]{check_resource(oracle.resource_guard);}):Guard();
 const Guard cleanup=oracle.diagnostic_guard?Guard([&]{check_resource(oracle.diagnostic_guard);}):guard;
 try{
  if(guard)guard();
  if(!oracle.gradient||!oracle.value||initial.empty()||!std::isfinite(o.lower)||!std::isfinite(o.upper)||!(o.upper>o.lower)||!std::isfinite(o.initial_multiplier)||o.initial_multiplier<0)throw std::runtime_error("invalid joint KKT options");
  for(double x:initial)if(!std::isfinite(x)||x<o.lower||x>o.upper)throw std::runtime_error("joint KKT initial box infeasible");
  ModelHessian frozen;bool have_frozen=false;
  auto gradient=[&](const std::vector<double>&m){
   if(guard)guard();
   ++result.gradient_evaluations;auto e=oracle.gradient(m);const size_t n=m.size();
   if(e.known_unconstrained_model_minimum)--result.gradient_evaluations;
   if(!e.exact_quadratic_model)throw std::runtime_error("joint KKT requires exact quadratic model");
   if(!std::isfinite(e.model)||!std::isfinite(e.constraint)||e.model_gradient.size()!=n||e.constraint_gradient.size()!=n||e.curvature.n!=static_cast<int>(n)||e.residuals.empty())throw std::runtime_error("invalid joint KKT evaluation");
   for(size_t i=0;i<n;++i)if(!std::isfinite(e.model_gradient[i])||!std::isfinite(e.constraint_gradient[i]))throw std::runtime_error("nonfinite joint KKT derivative");
   if(e.known_unconstrained_model_minimum)for(double v:e.model_gradient)if(v!=0)throw std::runtime_error("known model minimum has nonzero model gradient");
   long double norm=0;for(double v:e.residuals){if(!std::isfinite(v))throw std::runtime_error("nonfinite residual");norm+=static_cast<long double>(v)*v;}
   if(std::abs(norm-(1.L+e.constraint))>std::sqrt(std::numeric_limits<double>::epsilon())*std::max(1.L,norm))throw std::runtime_error("residual and constraint normalization disagree");
   if(have_frozen&&!same_hessian(frozen,e.curvature))throw std::runtime_error("exact model Hessian changed");
   return e;
  };
  ++result.evaluations;auto e=gradient(result.m);if(e.constraint>0)throw std::runtime_error("postfit initial RMS is infeasible");
  double mu=o.initial_multiplier;std::string last_multiplier_source="supplied initial value";double last_predictor_scale=1;
  const double R0=e.model;
  if(R0<0||!std::isfinite(R0))throw std::runtime_error("joint initial model must be nonnegative");
  result.gradient_reference=std::sqrt(R0)*std::sqrt(2.);result.objective_reference=R0;
  result.history.push_back(unavailable(e,mu,0,result.evaluations,0));
  if(accepted)accepted(result.m,result.history.back());
  frozen=e.curvature;have_frozen=true;auto model=model_metric(frozen,cleanup);
  const double tol=std::sqrt(std::numeric_limits<float>::epsilon()),eps=std::numeric_limits<double>::epsilon();
  // The oracle has proved an exact unconstrained minimum (e.g. m==prior).
  // A zero gradient of a validated SPD quadratic is a global model minimum;
  // feasibility then supplies the constrained global certificate with mu=0.
  // No tolerance, data metric, QP, JVP, AD or probe is needed for this case.
  if(e.known_unconstrained_model_minimum){
   ConstrainedRecord row;row.evaluations=result.evaluations;row.model=e.model;row.constraint=e.constraint;
   row.multiplier=0;row.kkt=0;row.complementarity=0;row.multiplier_fresh=true;row.status="converged";row.reason="exact model minimum feasible";
   result.history.back()=row;row.accepted=false;if(accepted)accepted(result.m,row);
   result.converged=true;result.reason="exact model minimum feasible";return result;
  }
  if(!(R0>0))throw std::runtime_error("zero model requires exact minimum certificate");
  auto value=[&](const std::vector<double>&m,bool normal){if(guard)guard();++result.evaluations;if(normal)++result.normal_evaluations;else ++result.raw_evaluations;double c=oracle.value(m);if(!std::isfinite(c))throw std::runtime_error("nonfinite joint KKT value");return c;};

  int iter=0;double last_step=0;DataPSD data;
  auto submit=[&]{if(guard)guard();if(o.max_inner_submissions>0&&result.inner_submissions>=o.max_inner_submissions)throw ResourceStop("joint inner submission budget");++result.inner_submissions;};
  // Commit diagnostics from the current actual gradient before any guarded QP.
  auto append=[&](bool fresh,bool initial_row=false){
   if(!initial_row)result.history.push_back(unavailable(e,mu,iter,result.evaluations,last_step));
   try{auto row=record(result.m,e,mu,o,model,R0,iter,result.evaluations,last_step,cleanup);row.multiplier_fresh=fresh;row.accepted=!initial_row;row.multiplier_source="retained: "+last_multiplier_source;row.predictor_scale=last_predictor_scale;result.history.back()=row;}
   catch(...){if(!initial_row&&accepted)accepted(result.m,result.history.back());throw;}
   if(accepted)accepted(result.m,result.history.back());
  };
  append(false,true);
  for(;;){
   std::vector<double>lo,hi;bounds(result.m,o,lo,hi);
   // Unit control change is a physical study invariant, separate from box bounds.
   for(size_t i=0;i<lo.size();++i){lo[i]=std::max(lo[i],-1.);hi[i]=std::min(hi[i],1.);}
   auto search=data.metric(frozen,mu,guard);
   // For a strictly material-interior JVP point, this is only a span seed.
   // The residual-ball predictor replaces it and applies final box/unit scaling.
   // Keep the original boxed path on actual material faces: scaling an outward
   // unboxed seed there could produce a zero step.
   bool material_interior=true;for(double v:result.m)material_interior=material_interior&&v>o.lower&&v<o.upper;
   submit();auto tangent=direction(search,e.model_gradient,e.constraint_gradient,e.constraint,lo,hi,mu,guard,bool(oracle.jvp)&&material_interior);
   double predictor_scale=1;std::string multiplier_source="linear tangent QP";
   if(oracle.jvp){auto prediction=residual_predictor(oracle,result.m,e,model,search,tangent,lo,hi,result,guard,submit);tangent=std::move(prediction.direction);predictor_scale=prediction.scale;if(prediction.solved)multiplier_source="actual-JV residual-ball QCQP before common box scaling";}
   mu=tangent.mu;last_multiplier_source=multiplier_source;last_predictor_scale=predictor_scale;
   auto row=record(result.m,e,mu,o,model,R0,iter,result.evaluations,last_step,cleanup);row.multiplier_fresh=true;row.accepted=false;row.predictor_scale=predictor_scale;row.multiplier_source=multiplier_source;
   result.history.back()=row;if(accepted)accepted(result.m,row);
   if(row.kkt<=tol&&row.primal<=tol&&row.dual<=tol&&row.complementarity<=tol){result.converged=true;result.reason="joint constrained full KKT satisfied";break;}
   if(o.max_iter>0&&iter>=o.max_iter){result.reason="constrained resource iteration budget";break;}
   // Retain the current tangent for actual nonlinear feasibility evaluation.
   // The frozen metric normal starts from the existing base AD derivative;
   // subsequent correction slopes come only from true-value scalar secants.
   std::vector<double>normal(initial.size(),0);double nnorm=0;
   if(!oracle.constraint_gradient){
    submit();normal=box_qp(search,e.constraint_gradient,lo,hi,guard);
    if(guard)guard();auto hn=model.apply(normal);nnorm=std::sqrt(std::max(0.,dot(normal,hn)));
    if(nnorm>0&&std::isfinite(nnorm))for(double&v:normal)v/=nnorm;
    else {std::fill(normal.begin(),normal.end(),0);nnorm=0;}
   }
   const auto&delta=tangent.p;
   const double slope=dot(e.model_gradient,delta);
   if(!(slope<0)){result.reason="joint KKT non-descent before KKT";break;}
   auto exact_model=[&](const std::vector<double>&point){if(guard)guard();auto diff=point;for(size_t i=0;i<diff.size();++i)diff[i]-=result.m[i];auto hd=model.apply(diff);long double v=e.model;for(size_t i=0;i<diff.size();++i)v+=static_cast<long double>(diff[i])*(e.model_gradient[i]+.5L*hd[i]);return static_cast<double>(v);};
   auto precheck=[&](const std::vector<double>&point,double alpha){for(size_t i=0;i<point.size();++i)if(std::abs(point[i]-result.m[i])>1.){++result.quadratic_precheck_rejections;return false;}for(double v:point)if(!std::isfinite(v)||v<o.lower||v>o.upper){++result.quadratic_precheck_rejections;return false;}const double r=exact_model(point);bool ok=std::isfinite(r)&&r<e.model&&r<=e.model+1e-4*alpha*slope;if(!ok)++result.quadratic_precheck_rejections;return ok;};
   bool found=false;std::string last_oracle_error;
   for(double alpha=1;alpha>eps;alpha*=.5){
    if(guard)guard();
    auto raw=result.m;for(size_t i=0;i<raw.size();++i)raw[i]+=alpha*delta[i];
    if(raw==result.m)break;
    if(!precheck(raw,alpha)){++result.rejected_chains;continue;}
    try{
     auto trial=raw;double c=value(trial,false);
     auto chain_normal=normal;auto chain_gradient=e.constraint_gradient;double chain_norm=nnorm;
     // One deferred JT at the actual infeasible raw point reuses that
     // value's factors. It must not refresh accepted-point probes or BFGS.
     // Without this optional operation use the accepted-point frozen normal.
     if(c>0&&oracle.constraint_gradient){
      if(guard)guard();
      ++result.gradient_evaluations;++result.restoration_gradient_evaluations;
      chain_gradient=oracle.constraint_gradient(raw);
      if(chain_gradient.size()!=raw.size())throw std::runtime_error("raw constraint gradient size");
      for(double v:chain_gradient)if(!std::isfinite(v))throw std::runtime_error("nonfinite raw constraint gradient");
      std::vector<double>raw_lo,raw_hi;bounds(raw,o,raw_lo,raw_hi);
      // Minimum-metric normal correction for the actual positive violation.
      for(size_t i=0;i<raw_lo.size();++i){raw_lo[i]=std::max(raw_lo[i],result.m[i]-1.-raw[i]);raw_hi[i]=std::min(raw_hi[i],result.m[i]+1.-raw[i]);}
      submit();auto restoration=minimum_linear_normal(search,chain_gradient,c,raw_lo,raw_hi,mu,guard);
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
      const double expected=exact_model(trial);
      auto next=gradient(trial);
      if(next.constraint>0)throw std::runtime_error("value/gradient feasibility mismatch");
      if(!(next.model<e.model)||next.model>e.model+1e-4*alpha*slope)throw std::runtime_error("actual model strict decrease/Armijo rejected");
      if(std::abs(next.model-expected)>std::sqrt(eps)*std::max({1.,std::abs(next.model),std::abs(expected)}))throw std::runtime_error("exact quadratic model prediction mismatch");
      auto step=trial,change=next.constraint_gradient;
      for(size_t i=0;i<trial.size();++i){step[i]-=result.m[i];change[i]-=e.constraint_gradient[i];}
      // Publish only after the full accepted gradient is available. A budget
      // exception before this point leaves the previous actual checkpoint intact.
      result.m=std::move(trial);e=std::move(next);last_step=alpha;++iter;
      append(false);
      if(data.update(step,change,guard))++result.data_secant_updates;else ++result.data_secant_skips;
      found=true;break;
     }
    }catch(const ResourceStop&){throw;}catch(const std::exception&ex){last_oracle_error=ex.what(); /* Preserve accepted checkpoint. */ }
    ++result.rejected_chains;
   }
   if(!found){result.reason="joint KKT value line search stalled before KKT";if(!last_oracle_error.empty())result.reason+="; last oracle error: "+last_oracle_error;break;}

  }
 }catch(const std::exception&ex){result.reason=ex.what();}
 if(!result.history.empty()){auto&last=result.history.back();last.evaluations=result.evaluations;last.status=result.converged?"converged":"stopped";last.reason=result.reason;if(!last.multiplier_fresh&&!result.converged)last.reason+="; multiplier retained from last tangent or initial value";}

 return result;
}
}
