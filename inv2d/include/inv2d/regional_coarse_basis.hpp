// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/mesh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inv2d {

namespace regional_basis_detail {
using Vector = std::vector<double>;

inline double inner(const Vector& a, const Vector& b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

inline void remove_span(Vector& v, const std::vector<Vector>& orthonormal) {
  // Re-orthogonalize to remove roundoff drift from nearly collinear background modes.
  for (int pass=0; pass<2; ++pass) {
    for (const auto& column : orthonormal) {
      const double coefficient = inner(v,column);
      for (size_t i=0; i<v.size(); ++i) v[i] -= coefficient*column[i];
    }
  }
}

inline bool independent(double squared_length, double original_squared_length) {
  // Drop directions below working precision in squared norm (scale-invariant).
  return squared_length > std::numeric_limits<double>::epsilon()*original_squared_length;
}

inline void append_orthonormal(Vector v, std::vector<Vector>& basis) {
  const double original = inner(v,v);
  remove_span(v,basis);
  const double remaining = inner(v,v);
  if (!independent(remaining,original)) return;
  const double norm = std::sqrt(remaining);
  for (double& x : v) x /= norm;
  basis.push_back(std::move(v));
}

inline double smooth_unit(double a) {
  a = std::max(0., std::min(1.,a));
  return a*a*(3.-2.*a);
}
}  // namespace regional_basis_detail

// Maximum squared-misfit reduction achievable by adding one regional detail after refitting existing modes.
// All inputs share the same whitening/frequency weights; bounded updates are solved by the caller's joint QP.
inline double regional_conditional_gain(const std::vector<double>& residual,
                                        const std::vector<std::vector<double>>& fitted_images,
                                        std::vector<double> detail_image) {
  using namespace regional_basis_detail;
  if (detail_image.size()!=residual.size()) throw std::invalid_argument("regional detail image size");
  std::vector<Vector> independent_images;
  for (const auto& image : fitted_images) {
    if (image.size()!=residual.size()) throw std::invalid_argument("regional nuisance image size");
    append_orthonormal(image,independent_images);
  }
  const double original = inner(detail_image,detail_image);
  remove_span(detail_image,independent_images);
  const double q2 = inner(detail_image,detail_image);
  if (!independent(q2,original)) return 0.;
  const double slope = inner(residual,detail_image);
  return slope*slope/q2;
}

// Defined on earth vertices (meters, z downward) with lumped area weights (1/3 triangle area per vertex)
// for physical L2 projection. Basis functions are peak-normalized with sparse detail support.
// Shared across frequencies and polarizations within one linearization, independent of truth or lambda.
class RegionalCoarseBasis {
 public:
  using Vector = std::vector<double>;
  RegionalCoarseBasis(const Mesh& earth, const Vector& station_x, const Vector& station_z) {
    using regional_basis_detail::smooth_unit;
    if (earth.y.empty() || earth.z.size()!=earth.y.size() || earth.tri.size()%3 ||
        station_x.size()<2 || station_x.size()!=station_z.size())
      throw std::invalid_argument("regional survey and mesh dimensions");
    mass_.assign(earth.y.size(),0.);
    for (size_t t=0; t<earth.tri.size(); t+=3) {
      const int a=earth.tri[t], b=earth.tri[t+1], c=earth.tri[t+2];
      for (int node : {a,b,c})
        if (node<0 || size_t(node)>=mass_.size()) throw std::invalid_argument("regional triangle index");
      const double area3 = std::abs((earth.y[b]-earth.y[a])*(earth.z[c]-earth.z[a])
                          -(earth.z[b]-earth.z[a])*(earth.y[c]-earth.y[a]))/6.;
      if (!(area3>0.) || !std::isfinite(area3)) throw std::invalid_argument("regional triangle area");
      for (int node : {a,b,c}) mass_[node] += area3;
    }
    for (const double area : mass_)
      if (!(area>0.) || !std::isfinite(area)) throw std::invalid_argument("regional unmeshed node");
    std::vector<std::pair<double,double>> stations;
    for (size_t i=0; i<station_x.size(); ++i) {
      if (!std::isfinite(station_x[i]) || !std::isfinite(station_z[i]))
        throw std::invalid_argument("regional station location");
      stations.emplace_back(station_x[i],station_z[i]);
    }
    std::sort(stations.begin(),stations.end());
    Vector gaps;
    for (size_t i=1; i<stations.size(); ++i) {
      const double gap = stations[i].first-stations[i-1].first;
      if (!(gap>0.)) throw std::invalid_argument("regional station spacing");
      gaps.push_back(gap);
    }
    std::sort(gaps.begin(),gaps.end());
    const double spacing = .5*(gaps[gaps.size()/2]+gaps[(gaps.size()-1)/2]);
    const double length = stations.back().first-stations.front().first;
    const double xmin=stations.front().first-spacing, xmax=stations.back().first+spacing;
    const double midx=.5*(xmin+xmax);
    Vector xcoord=earth.y, depth(mass_.size()), envelope(mass_.size()), trend_x(mass_.size()), trend_z(mass_.size());
    Vector regional_contrast(mass_.size());
    for (size_t i=0; i<mass_.size(); ++i) {
      const double x = xcoord[i];
      auto right = std::upper_bound(stations.begin(),stations.end(),std::make_pair(x,std::numeric_limits<double>::infinity()));
      double surface=stations.front().second;
      if (right==stations.end()) surface=stations.back().second;
      else if (right!=stations.begin()) {
        auto left=right-1;
        surface=left->second+(right->second-left->second)*(x-left->first)/(right->first-left->first);
      }
      depth[i]=std::max(0.,earth.z[i]-surface);
      envelope[i]=smooth_unit((x-xmin)/spacing)*smooth_unit((xmax-x)/spacing)
                 *smooth_unit(1.-depth[i]/length);
      trend_x[i]=envelope[i]*(x-stations.front().first)/length;
      trend_z[i]=envelope[i]*depth[i]/length;
      // Additive y+z ramps cannot independently shift diagonal quadrants; add a bilinear contrast mode
      // centered at profile/core midpoint with transition width set to station spacing.
      const double lateral=2.*smooth_unit(.5+(x-midx)/spacing)-1.;
      const double vertical=2.*smooth_unit(.5+(depth[i]-.5*length)/spacing)-1.;
      regional_contrast[i]=envelope[i]*lateral*vertical;
    }
    append_background(Vector(mass_.size(),1.));
    append_background(std::move(envelope));
    append_background(std::move(trend_x));
    append_background(std::move(trend_z));
    append_background(std::move(regional_contrast));
    background_=modes_.size();
    std::vector<size_t> ancestors(background_);
    std::iota(ancestors.begin(),ancestors.end(),size_t(0));
    const std::array<double,3> xs{{xmin,midx,xmax}}, zs{{0.,.5*length,length}};
    for (int j=0; j<2; ++j) for (int i=0; i<2; ++i) {
      std::vector<int> nodes;
      for (size_t n=0; n<mass_.size(); ++n)
        if (xcoord[n]>=xs[i] && xcoord[n]<xs[i+1] && depth[n]>=zs[j] && depth[n]<zs[j+1])
          nodes.push_back(static_cast<int>(n));
      append_region(xcoord,depth,nodes,{xs[i],xs[i+1],zs[j],zs[j+1]},spacing,ancestors);
    }
  }

  size_t size() const { return modes_.size(); }
  size_t background_count() const { return background_; }
  size_t node_count() const { return mass_.size(); }
  size_t parent(size_t id) const { return modes_.at(id).parent; }

  // Tree depth: 0 for background/trends, 1 for top-level regional details, incrementing for children.
  size_t depth(size_t id) const {
    if (id >= modes_.size()) throw std::out_of_range("regional mode id");
    if (id < background_) return 0;
    size_t d = 1;
    size_t cur = modes_[id].parent;
    while (cur != no_parent()) {
      ++d;
      cur = modes_.at(cur).parent;
    }
    return d;
  }

  size_t max_depth() const {
    size_t best = 0;
    for (size_t k = 0; k < modes_.size(); ++k) best = std::max(best, depth(k));
    return best;
  }

  // Returns sorted basis IDs with depth <= max_d, forming nested spaces V_0 subset ... subset V_D.
  std::vector<size_t> modes_up_to_depth(size_t max_d) const {
    std::vector<size_t> ids;
    for (size_t k = 0; k < modes_.size(); ++k)
      if (depth(k) <= max_d) ids.push_back(k);
    return ids;
  }

  double mode_dot(size_t id, const Vector& v) const {
    check_size(v);
    return dot_mode(modes_.at(id), v);
  }

  void add_mode_scaled(size_t id, double coefficient, Vector& v) const {
    check_size(v);
    add_scaled(modes_.at(id), coefficient, v);
  }

  Vector direction(size_t id) const {
    Vector out(mass_.size(),0.);
    add_scaled(modes_.at(id),1.,out);
    return out;
  }

  // Regional contrast covector in the area inner product (unit response on unit mode amplitude).
  Vector contrast(size_t id) const {
    auto out=direction(id);
    const double norm2=modes_.at(id).norm2;
    for(size_t i=0;i<out.size();++i) out[i]*=mass_[i]/norm2;
    return out;
  }

  // Divides covector entries by lumped mass to obtain the coarse-space L2 gradient.
  Vector amplitude_direction(const Vector& covector) const {
    return expand_projection(covector,{},false);
  }

  // Input is a model step (not a gradient); orthogonal projection preserves all background/trend modes.
  Vector project_step(const Vector& step, const std::vector<size_t>& active) const {
    return expand_projection(step,active,true);
  }

  std::vector<size_t> shortlist(const Vector& covector, const std::vector<size_t>& active,
                                size_t limit=1) const {
    check_size(covector);
    const auto selected=active_mask(active);
    double norm2=0.;
    for (size_t i=0; i<mass_.size(); ++i) norm2+=covector[i]*covector[i]/mass_[i];
    std::vector<std::pair<double,size_t>> scores;
    for (size_t k=background_; k<modes_.size(); ++k) {
      const auto& mode=modes_[k];
      if (selected[k] || (mode.parent!=no_parent() && !selected[mode.parent])) continue;
      const double coefficient=dot_mode(mode,covector);
      const double score=coefficient*coefficient/mode.norm2;
      if (regional_basis_detail::independent(score,norm2)) scores.emplace_back(-score,k);
    }
    const size_t count=std::min(scores.size(),limit);
    std::partial_sort(scores.begin(),scores.begin()+count,scores.end());
    std::vector<size_t> ids;
    for (size_t i=0; i<count; ++i) ids.push_back(scores[i].second);
    return ids;
  }

 private:
  static size_t no_parent() { return std::numeric_limits<size_t>::max(); }
  struct Mode {
    std::vector<int> nodes;
    Vector values;
    double norm2=0.;
    size_t parent=no_parent();
    double at(int id) const {
      const auto found=std::lower_bound(nodes.begin(),nodes.end(),id);
      return found!=nodes.end() && *found==id ? values[found-nodes.begin()] : 0.;
    }
  };
  std::vector<Mode> modes_;
  Vector mass_;
  size_t background_=0;

  void check_size(const Vector& v) const {
    if (v.size()!=mass_.size()) throw std::invalid_argument("regional vector size");
  }
  std::vector<bool> active_mask(const std::vector<size_t>& active) const {
    std::vector<bool> selected(size(),false);
    std::fill(selected.begin(),selected.begin()+background_,true);
    for (size_t id : active) selected.at(id)=true;
    return selected;
  }
  static double dot_mode(const Mode& mode, const Vector& v) {
    double dot=0.;
    for (size_t j=0; j<mode.nodes.size(); ++j) dot+=mode.values[j]*v[mode.nodes[j]];
    return dot;
  }
  static void add_scaled(const Mode& mode,double coefficient,Vector& v) {
    for (size_t j=0; j<mode.nodes.size(); ++j) v[mode.nodes[j]]+=coefficient*mode.values[j];
  }
  Vector expand_projection(Vector input,const std::vector<size_t>& active,bool primal) const {
    check_size(input);
    if (primal) for(size_t i=0;i<input.size();++i) input[i]*=mass_[i];
    auto selected=active_mask(active);
    Vector out(mass_.size(),0.);
    for(size_t k=0;k<size();++k) if(selected[k])
      add_scaled(modes_[k],dot_mode(modes_[k],input)/modes_[k].norm2,out);
    return out;
  }
  void store_mode(std::vector<int> nodes,Vector values,size_t parent) {
    double peak=0.,norm=0.;
    for(double v : values) peak=std::max(peak,std::abs(v));
    for(size_t i=0;i<nodes.size();++i) {
      values[i]/=peak;
      norm+=mass_[nodes[i]]*values[i]*values[i];
    }
    modes_.push_back({std::move(nodes),std::move(values),norm,parent});
  }
  void append_background(Vector v) {
    double original=0.;
    for(size_t i=0;i<v.size();++i) original+=mass_[i]*v[i]*v[i];
    for(int pass=0;pass<2;++pass) {
      for(const auto& mode : modes_) {
        double overlap=0.;
        for(size_t j=0;j<mode.nodes.size();++j) {
          const int i=mode.nodes[j];
          overlap+=mass_[i]*mode.values[j]*v[i];
        }
        add_scaled(mode,-overlap/mode.norm2,v);
      }
    }
    double norm2=0.;
    for(size_t i=0;i<v.size();++i) norm2+=mass_[i]*v[i]*v[i];
    if(!regional_basis_detail::independent(norm2,original)) return;
    std::vector<int> nodes(v.size()); std::iota(nodes.begin(),nodes.end(),0);
    store_mode(std::move(nodes),std::move(v),no_parent());
  }

  void append_region(const Vector& x,const Vector& z,const std::vector<int>& nodes,
                     std::array<double,4> box,double spacing,std::vector<size_t> ancestors) {
    using namespace regional_basis_detail;
    if(nodes.size()<2) return;
    const double width=box[1]-box[0],height=box[3]-box[2];
    std::vector<int> support;
    Vector bubble, weights, innovation;
    for(int i:nodes) {
      const double u=(x[i]-box[0])/width,v=(z[i]-box[2])/height;
      const double wx=smooth_unit(4.*u*(1.-u));
      const double wz=box[2]==0. ? smooth_unit(1.-v) : smooth_unit(4.*v*(1.-v));
      const double taper=wx*wz;
      if(!(taper>0.)) continue;
      support.push_back(i);
      bubble.push_back(taper);
      weights.push_back(std::sqrt(mass_[i]*taper));
      innovation.push_back(weights.back()*taper);
    }
    if(support.size()<2) return;
    // Orthogonalize against ancestors and trends under local W*bubble weights, then reapply bubble
    // so details are W-orthogonal to ancestors while keeping compact support.
    std::vector<Vector> span;
    for(size_t id:ancestors) {
      Vector restricted(support.size());
      for(size_t j=0;j<support.size();++j) restricted[j]=weights[j]*modes_[id].at(support[j]);
      append_orthonormal(std::move(restricted),span);
    }
    const double original=inner(innovation,innovation);
    remove_span(innovation,span);
    if(!independent(inner(innovation,innovation),original)) return;
    for(size_t j=0;j<support.size();++j) innovation[j]*=bubble[j]/weights[j];
    const size_t parent=ancestors.size()==background_ ? no_parent() : ancestors.back();
    ancestors.push_back(modes_.size());
    store_mode(std::move(support),std::move(innovation),parent);
    const int axis=width>=height?0:1;
    if((axis==0 ? width : height)<=spacing) return;
    const double mid=.5*(box[2*axis]+box[2*axis+1]);
    const auto& coordinate=axis==0 ? x : z;
    std::vector<int> left,right;
    for(int i:nodes) (coordinate[i]<mid ? left : right).push_back(i);
    auto left_box=box, right_box=box;
    left_box[2*axis+1]=mid; right_box[2*axis]=mid;
    append_region(x,z,left,left_box,spacing,ancestors);
    append_region(x,z,right,right_box,spacing,std::move(ancestors));
  }
};
}  // namespace inv2d
