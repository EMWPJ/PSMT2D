// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/search_metric.hpp"
#include "inv2d/compact_metric.hpp"
#include <algorithm>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace inv2d {
namespace {
void validate_hessian(const ModelHessian& h) {
  if(h.n<0 || h.row_ptr.size()!=static_cast<size_t>(h.n)+1 ||
     h.col.size()!=h.value.size() || h.row_ptr.front()!=0 ||
     h.row_ptr.back()<0 || static_cast<size_t>(h.row_ptr.back())!=h.col.size())
    throw std::invalid_argument("search metric: invalid Hessian CSR sizes");
  for(size_t i=1;i<h.row_ptr.size();++i)
    if(h.row_ptr[i]<h.row_ptr[i-1])
      throw std::invalid_argument("search metric: unordered CSR row pointers");
  for(size_t k=0;k<h.col.size();++k)
    if(h.col[k]<0 || h.col[k]>=h.n || !std::isfinite(h.value[k]))
      throw std::invalid_argument("search metric: invalid CSR column or value");
}
double finite_result(long double value) {
  double result=static_cast<double>(value);
  if(!std::isfinite(result))
    throw std::invalid_argument("search metric: unrepresentable result");
  return result;
}
}

bool project_box_covectors(const std::vector<double>& rho,double lo,double hi,
                           std::vector<double>& total,std::vector<double>& model) {
  if(rho.size()!=total.size()||rho.size()!=model.size()||!std::isfinite(lo)||!std::isfinite(hi)||!(lo>0)||!(hi>lo))
    throw std::invalid_argument("project box covectors: sizes or bounds");
  bool active=false;
  for(size_t i=0;i<rho.size();++i) {
    if(!std::isfinite(rho[i])||!std::isfinite(total[i])||!std::isfinite(model[i]))throw std::invalid_argument("project box covectors: nonfinite");
    if((rho[i]<=lo&&total[i]>0)||(rho[i]>=hi&&total[i]<0)) {
      total[i]=model[i]=0;active=true;
    }
  }
  return active;
}
struct SmoothDualMetric::Data {
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor;
  int n;
};
SmoothDualMetric::SmoothDualMetric(const ModelHessian& h):data_(new Data) {
  validate_hessian(h);
  if(h.n<=0)throw std::invalid_argument("dual metric: empty Hessian");
  data_->n=h.n;
  std::vector<Eigen::Triplet<double>> trips;
  for(int i=0;i<h.n;++i)for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k)trips.emplace_back(i,h.col[k],h.value[k]);
  Eigen::SparseMatrix<double> a(h.n,h.n);a.setFromTriplets(trips.begin(),trips.end());
  data_->factor.compute(a);
  if(data_->factor.info()!=Eigen::Success || !data_->factor.vectorD().allFinite() ||
     !(data_->factor.vectorD().array()>0).all())throw std::invalid_argument("dual metric: Hessian is not SPD");
}
SmoothDualMetric::~SmoothDualMetric()=default;
double SmoothDualMetric::energy(const std::vector<double>& g) const {
  if(g.size()!=static_cast<size_t>(data_->n))throw std::invalid_argument("dual metric: gradient size");
  Eigen::Map<const Eigen::VectorXd> b(g.data(),data_->n);
  if(!b.allFinite())throw std::invalid_argument("dual metric: nonfinite gradient");
  const Eigen::VectorXd x=data_->factor.solve(b);
  if(data_->factor.info()!=Eigen::Success || !x.allFinite())throw std::runtime_error("dual metric: solve failed");
  const double e=b.dot(x);
  if(!std::isfinite(e)||e<0)throw std::runtime_error("dual metric: invalid energy");
  return e;
}

void SmoothDualMetric::solve(const std::vector<double>& rhs, std::vector<double>& out) const {
  if (rhs.size()!=static_cast<std::size_t>(data_->n)) throw std::invalid_argument("dual metric: RHS size");
  const Eigen::Map<const Eigen::VectorXd> b(rhs.data(),data_->n);
  if (!b.allFinite()) throw std::invalid_argument("dual metric: nonfinite RHS");
  const Eigen::VectorXd x=data_->factor.solve(b);
  if (data_->factor.info()!=Eigen::Success || !x.allFinite()) throw std::runtime_error("dual metric: solve failed");
  out.assign(x.data(),x.data()+x.size());
}

bool cg_progress_within_budget(double relative_residual_squared, double target_relative_residual,
                               int products, int budget) {
  if (!(target_relative_residual>0. && target_relative_residual<1.) ||
      products<=0 || products>budget || !(relative_residual_squared>=0.))
    throw std::invalid_argument("CG progress: residual or budget");
  const double on_budget=std::pow(target_relative_residual,2.*products/budget);
  return relative_residual_squared<=on_budget;
}

int curvature_probe_count(int n_data) {
  if(n_data<=0) throw std::invalid_argument("search metric: data count must be positive");
  std::uint64_t capacity=1;
  int count=0;
  while(capacity<=static_cast<std::uint64_t>(n_data)) { capacity*=2; ++count; }
  return std::max(1,count);
}

ModelHessian pullback_hessian(const ModelHessian& h,const std::vector<double>& dm_dy) {
  validate_hessian(h);
  if(dm_dy.size()!=static_cast<size_t>(h.n))
    throw std::invalid_argument("search metric: chain size mismatch");
  for(double d:dm_dy)
    if(!std::isfinite(d)) throw std::invalid_argument("search metric: nonfinite chain");
  ModelHessian out=h;
  for(int i=0;i<h.n;++i)
    for(int k=h.row_ptr[i];k<h.row_ptr[i+1];++k)
      out.value[k]=finite_result(static_cast<long double>(dm_dy[i])*h.value[k]*dm_dy[h.col[k]]);
  return out;
}

namespace {
double curvature_floor(const std::vector<double>& raw,const ModelHessian& hy,double lambda) {
  validate_hessian(hy);
  if(raw.size()!=static_cast<size_t>(hy.n)||!std::isfinite(lambda)||lambda<0)throw std::invalid_argument("curvature floor: size or lambda");
  long double max_data=0,max_model=0;
  for(int i=0;i<hy.n;++i) {
    if(!std::isfinite(raw[i])||raw[i]<0)throw std::invalid_argument("curvature floor: invalid diagonal");
    max_data=std::max(max_data,static_cast<long double>(raw[i]));
    long double d=0;for(int k=hy.row_ptr[i];k<hy.row_ptr[i+1];++k)if(hy.col[k]==i)d+=hy.value[k];
    if(d<0)throw std::invalid_argument("curvature floor: negative model diagonal");
    max_model=std::max(max_model,d);
  }
  const long double scale=max_data+static_cast<long double>(lambda)*max_model;
  double floor=finite_result(std::sqrt(std::numeric_limits<double>::epsilon())*scale);
  if(scale>0&&floor==0)throw std::invalid_argument("curvature floor underflows");
  return floor;
}
}
std::unique_ptr<CompactMetric> probe_gn_preconditioner(const ModelHessian& h,double lambda,
    const std::vector<std::vector<double>>& raw_columns,const std::vector<double>& chain,double* numerical_floor) {
  if(raw_columns.empty())throw std::invalid_argument("probe metric: no columns");
  const ModelHessian hy=pullback_hessian(h,chain);
  const double scale=std::sqrt(2./raw_columns.size());
  std::vector<std::vector<double>> columns(raw_columns.size(),std::vector<double>(chain.size()));
  std::vector<double> diagonal(chain.size(),0);
  for(size_t p=0;p<columns.size();++p) {
    if(raw_columns[p].size()!=chain.size())throw std::invalid_argument("probe metric: column size");
    for(size_t i=0;i<chain.size();++i) {
      if(!std::isfinite(raw_columns[p][i]))throw std::invalid_argument("probe metric: nonfinite column");
      columns[p][i]=scale*chain[i]*raw_columns[p][i];diagonal[i]+=columns[p][i]*columns[p][i];
    }
  }
  const double floor=curvature_floor(diagonal,hy,lambda);
  if(!(floor>0))throw std::invalid_argument("probe metric: no positive scale");
  if(numerical_floor)*numerical_floor=floor;
  std::vector<Eigen::Triplet<double>> trip;
  for(int i=0;i<hy.n;++i){trip.emplace_back(i,i,floor);for(int k=hy.row_ptr[i];k<hy.row_ptr[i+1];++k)trip.emplace_back(i,hy.col[k],lambda*hy.value[k]);}
  Eigen::SparseMatrix<double> base(hy.n,hy.n);base.setFromTriplets(trip.begin(),trip.end());
  std::unique_ptr<CompactMetric> result(new CompactMetric(std::move(base)));
  for(const auto& column:columns)result->add_positive_column(column);
  return result;
}

std::vector<double> stabilized_data_diagonal(const std::vector<double>& raw,
                                           const ModelHessian& hy,double lambda) {
  const double floor=curvature_floor(raw,hy,lambda);
  std::vector<double> out=raw;
  for(double& d:out) d=std::max(d,floor);
  return out;
}
}
