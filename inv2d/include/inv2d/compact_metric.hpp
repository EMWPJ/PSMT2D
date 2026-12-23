// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <Eigen/SparseCholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>
namespace inv2d {
// Sparse B0 plus signed rank-one BFGS updates. No dense n by n storage.
class CompactMetric {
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
 CompactMetric()=default;
 explicit CompactMetric(Matrix base):base_(std::move(base)),update_base_(base_){count_row_terms();}
 // Structured update: preserve the exact model Hessian in base_, update only
 // the supplied positive data component. Signed low-rank columns are shared.
 CompactMetric(Matrix base,Matrix update_base):base_(std::move(base)),update_base_(std::move(update_base)){count_row_terms();}
 CompactMetric(CompactMetric&&)=default;
 CompactMetric&operator=(CompactMetric&&)=default;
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
 // A positive covariance column belongs to both full and update operators.
 void add_positive_column(const std::vector<double>&column){
  if(column.size()!=static_cast<size_t>(base_.rows()))throw std::runtime_error("compact covariance column size");
  Eigen::Map<const Eigen::VectorXd>v(column.data(),column.size());
  if(!v.allFinite())throw std::runtime_error("compact covariance column nonfinite");
  columns_.push_back(v);coefficients_.push_back(1);cached_.reset();
 }
 void update(const std::vector<double>&step,const std::vector<double>&change){
  Eigen::Map<const Eigen::VectorXd> step_map(step.data(),step.size());
  Eigen::VectorXd update_action=update_base_*step_map;
  for(size_t k=0;k<columns_.size();++k)update_action.noalias()+=coefficients_[k]*columns_[k]*columns_[k].dot(step_map);
  std::vector<double> bs0(update_action.data(),update_action.data()+update_action.size());Eigen::Map<const Eigen::VectorXd>s(step.data(),step.size()),yy(change.data(),change.size());
  Eigen::VectorXd bs=Eigen::Map<Eigen::VectorXd>(bs0.data(),bs0.size()),y=yy;
  double sbs=s.dot(bs),sy=s.dot(y);
  if(!(sbs>0)||!std::isfinite(sbs)||!std::isfinite(sy))throw std::runtime_error("invalid compact secant curvature");
  // Powell damping is an algorithmic SPD safeguard, independent of model truth.
  if(sy<.2*sbs){double theta=.8*sbs/(sbs-sy);y=theta*y+(1-theta)*bs;sy=s.dot(y);}
  if(!(sy>0)||!y.allFinite())throw std::runtime_error("compact damping failed");
  // Unit signed coefficients avoid mixing secant step scales in Woodbury.
  columns_.push_back(bs/std::sqrt(sbs));coefficients_.push_back(-1);
  columns_.push_back(y/std::sqrt(sy));coefficients_.push_back(1);cached_.reset();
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
}
