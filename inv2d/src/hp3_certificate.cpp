// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/hp3_certificate.hpp"
#include "inv2d/field.hpp"
#include "inv2d/hp3_interval.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace inv2d {
namespace {
using namespace hp3_interval;
// Exact IEEE-754 bracketing interval for pi (ISO C++14 portable decimal literals
// matching 0x1.921fb54442d18p+1 and 0x1.921fb54442d19p+1).
const Real pi(3.1415926535897931, 3.1415926535897936);
Real range(Hp3Bounds x) { return {x.lower,x.upper}; }
Hp3Bounds bounds(Real x) { return {x.lo,x.hi}; }
Complex range(Hp3ComplexBounds x) { return {range(x.real),range(x.imag)}; }

// log(x)=2 atanh((x-1)/(x+1)); x in [1,2]. Bound the positive tail.
Real log_mantissa(double x) {
    const Real t=(Real(x)-1.)/(Real(x)+1.);
    const Real q=square(t);
    Real power=t, sum;
    for(int j=0;j<24;++j) {
        sum+=power/(2*j+1.);
        power=power*q;
    }
    return 2.*(sum+Real(0.,(power/(49.*(1.-q))).hi));
}
Real log_positive(double x) {
    if (!(x>0.) || !std::isfinite(x)) throw std::runtime_error("HP3 log range");
    int exponent;
    const double mantissa=std::frexp(x,&exponent)*2.;
    static const Real log2=log_mantissa(2.);
    return log_mantissa(mantissa)+(exponent-1.)*log2;
}
const Real& ln10() { static const Real x=log_positive(10.); return x; }
Real log_interval(Real x) { return {log_positive(x.lo).lo,log_positive(x.hi).hi}; }

Real exp_scalar(double x) {
    if (!std::isfinite(x)) throw std::runtime_error("HP3 exp range");
    if (x<0.) return 1./exp_scalar(-x);
    // Reduce to [0, 1/2], then square back. The positive Taylor tail
    // is bounded by a geometric series on the reduced interval.
    Real t=x;
    unsigned squarings=0;
    while(t.hi>.5) {t=t*.5;++squarings;}
    Real term=1.,sum=1.;
    for(int k=1;k<=22;++k) {term=term*t/k;sum+=term;}
    const Real tail=term*t/23./(1.-t/24.);
    sum+=Real(0.,tail.hi);
    for(unsigned k=0;k<squarings;++k) sum=square(sum);
    if (!sum.finite()) throw std::runtime_error("HP3 exp overflow");
    return sum;
}
Real moment(int a,int b) {
    if (a==0 && b==0) return 1.;
    if (a==0 || b==0) return Real(1.)/3.;
    return Real(1.)/(a==b ? 6. : 12.);
}
Real arctangent(double x) {
    if (x==0.) return {};
    if (x<0.) return -arctangent(-x);
    if (x>1.) {
        const Real inverse=1./Real(x);
        if (!inverse.finite()) throw std::runtime_error("HP3 atan range");
        return pi/2.-Real(arctangent(inverse.lo).lo,arctangent(inverse.hi).hi);
    }
    // Half-angle reduction makes the alternating-series tail small at x=1.
    const Real t=Real(x)/(1.+root(1.+square(x)));
    const Real q=square(t);
    Real power=t,sum;
    for(int j=0;j<24;++j) {
        sum+=(j%2 ? -power : power)/(2*j+1.);
        power=power*q;
    }
    return 2.*(sum+Real(0.,(power/49.).hi));
}
Real arctangent(Real x) { return {arctangent(x.lo).lo,arctangent(x.hi).hi}; }
Real center_angle(double x,double y) {
    if (x==0.) return y>0. ? pi/2. : -pi/2.;
    if (y==0.) return x>0. ? Real() : pi;
    if (x<0.) return (y>0. ? pi : -pi)+center_angle(-x,-y);
    if (std::abs(y)>x)
        return y>0. ? pi/2.-arctangent(Real(x)/y) : -pi/2.-arctangent(Real(x)/y);
    return arctangent(Real(y)/x);
}
Real angle(Complex z) {
    const double x=z.re.lo/2.+z.re.hi/2.,y=z.im.lo/2.+z.im.hi/2.;
    const Complex rotated=z*Complex(x,-y);
    if (rotated.re.lo<=0.) return {-pi.hi,pi.hi};
    return center_angle(x,y)+arctangent(rotated.im/rotated.re);
}
Real folded_square(Real degrees,double obs,double error) {
    const Real difference=degrees-obs;
    // Existing typed observations are already folded to a single 180-degree period.
    if (!difference.finite() || difference.lo < -720. || difference.hi >720.)
        return {0.,square(90./Real(error)).hi};
    Real distance(90.);
    for(int k=-5;k<=5;++k) {
        const Real candidate=abs(difference-180.*k);
        distance={std::min(distance.lo,candidate.lo),std::min(distance.hi,candidate.hi)};
    }
    return square(distance/error);
}
} // namespace

Hp3Bounds hp3_residual_square(Hp3ComplexBounds numerator,Hp3ComplexBounds denominator,
                             Hp3Bounds omega_mu0,bool phase,double observation,double error) {
    if (!std::isfinite(observation) || !std::isfinite(error) || !(error>0.)
        || !range(omega_mu0).finite() || !(omega_mu0.lower>0.)) return {};
    const Complex n=range(numerator),d=range(denominator);
    if (!n.re.finite() || !n.im.finite() || !d.re.finite() || !d.im.finite()) return {};
    const Real nn=norm2(n),dd=norm2(d);
    if (!(nn.lo>0.) || !(dd.lo>0.)) return {};
    try {
        if (phase) return bounds(folded_square(-(180./pi)*(angle(n)-angle(d)),observation,error));
        const Real rho=nn/dd/range(omega_mu0);
        const Real result=square((log_interval(rho)/ln10()-observation)/error);
        if (!result.finite()) return {};
        return bounds(result);
    } catch (const std::runtime_error&) { return {}; }
}

bool hp3_misfit_weight(Hp3ComplexBounds numerator,Hp3ComplexBounds denominator,
                       Hp3Bounds scale,bool phase,double obs,double error,
                       std::size_t count,double rms_target,Hp3ComplexBounds& weight) {
    const Complex n=range(numerator),d=range(denominator);
    if (!count || !std::isfinite(obs) || !std::isfinite(error) || error<=0.
        || !std::isfinite(rms_target) || rms_target<=0. || !range(scale).finite()
        || scale.lower<=0. || !n.re.finite() || !n.im.finite()
        || !d.re.finite() || !d.im.finite()) return false;
    const auto nn=norm2(n),dd=norm2(d);
    if (nn.lo<=0. || dd.lo<=0.) return false;
    try {
        const Real divisor=Real(static_cast<double>(count))*square(rms_target)*square(error);
        if (!phase) {
            const Real v=log_interval(nn/dd/range(scale))/ln10()-obs;
            const Real c=4.*v/(divisor*ln10());
            if (!c.finite()) return false;
            weight={bounds(c),{0.,0.}};
            return true;
        }
        const Real degrees=-(180./pi)*(angle(n)-angle(d))-obs;
        for(int k=-5;k<=5;++k) {
            const Real v=degrees-180.*k;
            if (v.lo>-90. && v.hi<90.) {
                const Real c=-(360./pi)*v/divisor;
                if (!c.finite()) return false;
                weight={{0.,0.},bounds(c)};
                return true;
            }
        }
    } catch(const std::runtime_error&) { return false; }
    return false;
}

Hp3Bounds hp3_conductivity(Hp3Bounds log_rho) {
    if (!range(log_rho).finite()) return {};
    try {
        const Real x=-ln10()*range(log_rho);
        return {exp_scalar(x.lo).lo,exp_scalar(x.hi).hi};
    } catch(const std::runtime_error&) { return {}; }
}

double hp3_gradient_error(const std::vector<Hp3Bounds>& a,const std::vector<double>& center) {
    if (a.size()!=center.size()) return infinity;
    Real squared;
    for(std::size_t i=0;i<a.size();++i) {
        if (!range(a[i]).finite() || !std::isfinite(center[i])) return infinity;
        squared+=square(range(a[i])-center[i]);
    }
    return root(squared).hi;
}

Hp3KktBounds hp3_kkt_bounds(const std::vector<double>& model,double lower,double upper,
    const std::vector<Hp3Bounds>& roughness,const std::array<std::vector<Hp3Bounds>,2>& g,
    const Hp3MisfitCertificate& fit,double target,const std::array<double,2>& multiplier) {
    Hp3KktBounds out;
    if (model.empty() || !std::isfinite(lower) || !std::isfinite(upper)
        || lower>=upper || roughness.size()!=model.size()) return out;
    double comp=0.;
    for(int k=0;k<2;++k) {
        if (!std::isfinite(multiplier[k]) || multiplier[k]<0.
            || hp3_budget(fit.sum_squares[k],fit.count[k],target)!=Hp3Verdict::pass
            || !range(fit.sum_squares[k]).finite() || fit.sum_squares[k].lower<0.
            || (multiplier[k]>0. && g[k].size()!=model.size())) return out;
        const Real budget=Real(static_cast<double>(fit.count[k]))*square(target);
        const Real slack=1.-range(fit.sum_squares[k])/budget;
        comp=std::max(comp,(Real(std::max(0.,slack.hi))*multiplier[k]).hi);
    }
    Real norm;
    for(std::size_t i=0;i<model.size();++i) {
        if (!std::isfinite(model[i]) || model[i]<lower || model[i]>upper
            || !range(roughness[i]).finite()) return out;
        Real residual=range(roughness[i]);
        for(int k=0;k<2;++k) if(multiplier[k]>0.) {
            if (!range(g[k][i]).finite()) return out;
            residual+=range(g[k][i])*multiplier[k];
        }
        if (!residual.finite()) return out;
        // Distance to the exact box normal, including only genuinely active faces.
        if (model[i]==lower) residual={std::min(0.,residual.lo),std::min(0.,residual.hi)};
        if (model[i]==upper) residual={std::max(0.,residual.lo),std::max(0.,residual.hi)};
        norm+=square(residual);
    }
    out.stationarity_upper=root(norm).hi;
    out.complementarity_upper=comp;
    out.available=std::isfinite(out.stationarity_upper) && std::isfinite(comp);
    return out;
}

Hp3Bounds hp3_sum_squares(Hp3Bounds a,Hp3Bounds b) {
    if (std::isnan(a.lower) || std::isnan(b.lower)
        || std::isnan(a.upper) || std::isnan(b.upper)) return {};
    const Real total=range(a)+range(b);
    return {std::max(0.,total.lo),total.hi};
}
Hp3Verdict hp3_budget(Hp3Bounds sum,std::size_t count,double rms_target) {
    if (!count || !std::isfinite(rms_target) || !(rms_target>0.))
        return Hp3Verdict::unresolved;
    const Real budget=Real(static_cast<double>(count))*square(rms_target);
    if (sum.upper<=budget.lo) return Hp3Verdict::pass;
    if (sum.lower>budget.hi) return Hp3Verdict::fail;
    return Hp3Verdict::unresolved;
}
Hp3Verdict hp3_accept_step(Hp3Verdict te,Hp3Verdict tm,Hp3Bounds change) {
    if (te==Hp3Verdict::fail || tm==Hp3Verdict::fail || change.lower>=0.)
        return Hp3Verdict::fail;
    if (te==Hp3Verdict::pass && tm==Hp3Verdict::pass && change.upper<0.)
        return Hp3Verdict::pass;
    return Hp3Verdict::unresolved;
}

Hp3Verdict hp3_accept_step(Hp3Verdict te,Hp3Verdict tm,Hp3Bounds change,
                           double alpha,double margin,double unit) {
    if (te==Hp3Verdict::fail || tm==Hp3Verdict::fail) return Hp3Verdict::fail;
    if (!(alpha>0. && alpha<=1.) || !(margin>0.) || !std::isfinite(margin)
        || !(unit>0.) || !std::isfinite(unit) || !range(change).finite()) return Hp3Verdict::unresolved;
    const Real required=-.5*Real(alpha)*margin*unit;
    if (change.lower>required.hi) return Hp3Verdict::fail;
    if (te==Hp3Verdict::pass && tm==Hp3Verdict::pass &&
        change.upper<0. && change.upper<=required.lo) return Hp3Verdict::pass;
    return Hp3Verdict::unresolved;
}

std::array<Hp3Bounds,2> hp3_normalized_constraints(const Hp3MisfitCertificate& fit,double target) {
    std::array<Hp3Bounds,2> result{{{-1.,infinity},{-1.,infinity}}};
    if (!(target>0.) || !std::isfinite(target)) return result;
    for(int k=0;k<2;++k) {
        const auto s=fit.sum_squares[k];
        if(!fit.count[k] || !std::isfinite(s.lower) || s.lower<0.
           || std::isnan(s.upper) || s.lower>s.upper) continue;
        const Real budget=Real(static_cast<double>(fit.count[k]))*square(target);
        if(!budget.finite() || budget.lo<=0.) continue;
        result[k].lower=std::max(-1.,(Real(s.lower)/budget-1.).lo);
        if(std::isfinite(s.upper)) result[k].upper=(Real(s.upper)/budget-1.).hi;
        if(hp3_budget(fit.sum_squares[k],fit.count[k],target)==Hp3Verdict::pass)
            result[k].upper=std::min(0.,result[k].upper);
    }
    return result;
}

double hp3_trial_width_target(double alpha,double margin) {
    return std::max(0.,(Real(alpha)*margin*.125).lo);
}
bool hp3_trial_precision(const Hp3MisfitCertificate& fit,double target,Hp3Bounds change,
                         double unit,double width_target) {
    if (!(width_target>0.) || !(unit>0.) || !std::isfinite(unit)) return false;
    auto narrow=[&](Hp3Bounds x) {
        return range(x).finite() && (Real(x.upper)-x.lower).hi<=width_target;
    };
    const auto g=hp3_normalized_constraints(fit,target);
    return narrow(g[0]) && narrow(g[1]) && narrow(bounds(range(change)/unit));
}

static Hp3FeasibleDirection proximal_direction(const std::vector<double>& model,double lower,double upper,
    const std::array<const std::vector<Hp3Bounds>*,3>& gradients,const std::array<Real,3>& b) {
    Hp3FeasibleDirection result;
    const auto n=model.size();
    if (!n || !std::isfinite(lower) || !std::isfinite(upper) || lower>=upper) return result;
    // The primal is min max_j (b_j + sup a_j^T p) + ||p||^2/2.
    // All iterates of the three-dimensional dual are just candidates.
    for(int j=0;j<3;++j) {
        if (!b[j].finite() || b[j].hi>0. || !gradients[j] || gradients[j]->size()!=n) return result;
        for(const auto a:*gradients[j]) if(!range(a).finite())return result;
    }
    std::vector<double> lo(n),hi(n),p(n);
    for(std::size_t i=0;i<n;++i) {
        if (!std::isfinite(model[i]) || model[i]<lower || model[i]>upper) return result;
        lo[i]=std::max(-1.,(Real(lower)-model[i]).lo);
        hi[i]=std::min(1.,(Real(upper)-model[i]).hi);
    }
    using Weights=std::array<double,3>;
    auto minimizer=[&](const Weights& w, std::vector<double>& step) {
        Weights f{{b[0].hi,b[1].hi,b[2].hi}};
        for(std::size_t i=0;i<n;++i) {
            double left=0.,right=0.;
            for(int j=0;j<3;++j) {
                left+=w[j]*(*gradients[j])[i].lower;
                right+=w[j]*(*gradients[j])[i].upper;
            }
            const double x=left>0. ? std::max(lo[i],-left) : std::min(hi[i],std::max(0.,-right));
            step[i]=x;
            for(int j=0;j<3;++j) f[j]+=x*(x<0. ? (*gradients[j])[i].lower :
                                                  (*gradients[j])[i].upper);
        }
        return f;
    };
    auto bounded_min=[](double x,double left,double right,double slope) {
        // Tangent bound on a scalar convex quadratic, checked on the whole interval.
        const Real q=.5*square(x)+Real(slope)*x;
        const Real t=Real(x)+slope;
        return (q+t*(Real(left,right)-x)).lo;
    };
    std::vector<double> probe(n);
    Weights w{{1.,0.,0.}};
    Hp3FeasibleDirection best;
    double best_positive=0.,best_upper=infinity;
    for(int sweep=0;sweep<256;++sweep) {
        const auto f=minimizer(w,p);
        if (!std::all_of(f.begin(),f.end(),[](double x){return std::isfinite(x);})) break;
        std::array<Real,3> wr,forms{{b[0].hi,b[1].hi,b[2].hi}};
        const Real sum=Real(w[0])+w[1]+w[2];
        for(int j=0;j<3;++j) wr[j]=Real(w[j])/sum;
        Real penalty,exact_dual;
        for(int j=0;j<3;++j) exact_dual+=wr[j]*b[j];
        std::vector<double> candidate(n);
        for(std::size_t i=0;i<n;++i) {
            auto& y=candidate[i];
            y=std::min(upper,std::max(lower,model[i]+p[i]));
            Real d=y==model[i] ? Real() : Real(y)-model[i];
            while(d.lo<-1. || d.hi>1.) {
                y=std::nextafter(y,model[i]);
                d=y==model[i] ? Real() : Real(y)-model[i];
            }
            penalty+=.5*square(d);
            Real slope_lo,slope_hi;
            for(int j=0;j<3;++j) {
                const auto a=(*gradients[j])[i];
                forms[j]+=range(a)*d;
                slope_lo+=wr[j]*a.lower;
                slope_hi+=wr[j]*a.upper;
            }
            if(!slope_lo.finite() || !slope_hi.finite()) return result;
            const double left_slope=slope_hi.hi,right_slope=slope_lo.lo;
            const double x=std::max(lo[i],std::min(0.,-left_slope));
            const double z=std::min(hi[i],std::max(0.,-right_slope));
            exact_dual+=std::min(bounded_min(x,lo[i],0.,left_slope),
                                 bounded_min(z,0.,hi[i],right_slope));
        }
        double worst=-infinity;
        for(const Real f_j:forms)worst=std::max(worst,(f_j+penalty).hi);
        const double proven=-worst;
        const double upper_margin=std::max(0.,-exact_dual.lo);
        if (exact_dual.finite()) best_upper=std::min(best_upper,upper_margin);
        if(std::isfinite(proven) && proven>best_positive) {
            best_positive=proven;
            best.endpoint=std::move(candidate);
        }
        if(w[0]>0. && std::isfinite(w[1]/w[0]) && std::isfinite(w[2]/w[0]))
            result.multipliers={{w[1]/w[0],w[2]/w[0]}};
        if(best_positive>0. && best_upper<= (Real(2.)*best_positive).lo) {
            result.endpoint=std::move(best.endpoint);
            result.margin=best_positive;
            break;
        }
        const auto vertex=static_cast<int>(std::max_element(f.begin(),f.end())-f.begin());
        auto slope=[&](const Weights& values) {
            double g=0.;
            for(int j=0;j<3;++j)g+=w[j]*(values[vertex]-values[j]);
            return g;
        };
        if(!(slope(f)>0.) || best_upper==0.) break;
        auto path=[&](double t) {
            Weights v;
            for(int j=0;j<3;++j) v[j]=(1.-t)*w[j];
            v[vertex]+=t;
            const double s=v[0]+v[1]+v[2];
            for(auto& x:v)x/=s;
            return v;
        };
        double l=0.,u=1.;
        if(slope(minimizer(path(1.),probe))>=0.) l=1.;
        else for(int j=0;j<48;++j) {
            const double t=l+(u-l)/2.;
            if(slope(minimizer(path(t),probe))>0.) l=t;else u=t;
        }
        const auto next=path(l+(u-l)/2.);
        if(next==w)break;
        w=next;
    }
    result.margin_upper=best_upper;
    return result;
}

Hp3FeasibleDirection hp3_feasible_direction(const std::vector<double>& model,double lower,double upper,
    const std::array<const std::vector<Hp3Bounds>*,3>& gradients,
    const std::array<Hp3Bounds,2>& constraints) {
    return proximal_direction(model,lower,upper,gradients,{{0.,range(constraints[0]),range(constraints[1])}});
}

Hp3Bounds hp3_modal_max(const std::array<Hp3Bounds,2>& constraints) {
    for(const auto g:constraints)
        if(std::isnan(g.lower) || std::isnan(g.upper) || g.lower>g.upper)return {-1.,infinity};
    return {std::max(constraints[0].lower,constraints[1].lower),
            std::max(constraints[0].upper,constraints[1].upper)};
}
Hp3Bounds hp3_common_excess(const std::array<Hp3Bounds,2>& constraints) {
    const auto v=hp3_modal_max(constraints);
    return {std::max(0.,v.lower),std::max(0.,v.upper)};
}
Hp3FeasibleDirection hp3_excess_direction(const std::vector<double>& model,double lower,double upper,
    const std::array<std::vector<Hp3Bounds>,2>& gradients,const std::array<Hp3Bounds,2>& constraints) {
    const auto v=range(hp3_modal_max(constraints));
    if(!v.finite() || !(v.hi>0.))return {};
    std::array<Real,2> b;
    for(int k=0;k<2;++k) {
        if(!range(constraints[k]).finite())return {};
        b[k]=range(constraints[k])-v;
        b[k].hi=std::min(0.,b[k].hi);
    }
    // The common proximal solver has three rows. Duplicating TE leaves
    // the two-row maximum and its exact optimum unchanged.
    return proximal_direction(model,lower,upper,{{&gradients[0],&gradients[0],&gradients[1]}},
                              {{b[0],b[0],b[1]}});
}
Hp3Verdict hp3_accept_excess(Hp3Bounds from,Hp3Bounds to,double alpha,double margin) {
    
    if(range(to).finite() && to.upper<=0.)return Hp3Verdict::pass;
    if(!range(from).finite() || !range(to).finite() || !(alpha>0. && alpha<=1.)
        || !(margin>0.) || !std::isfinite(margin))return Hp3Verdict::unresolved;
    const Real target=-.5*Real(alpha)*margin;
    const Real decrease=range(to)-range(from);
    if(decrease.lo>target.hi)return Hp3Verdict::fail;
    if(decrease.hi<0. && decrease.hi<=target.lo)return Hp3Verdict::pass;
    return Hp3Verdict::unresolved;
}
bool hp3_excess_precision(Hp3Bounds from,Hp3Bounds to,double width_target) {
    if(!range(from).finite() || !range(to).finite() || !(width_target>0.))return false;
    const Real change=range(to)-range(from);
    return (Real(change.hi)-change.lo).hi<=width_target;
}

PsRoughnessCertificate::PsRoughnessCertificate(const Mesh& mesh,double wy,double wz)
    :size_(mesh.y.size()) {
    std::vector<std::vector<GradientColumn>> map;
    gradient_jacobian(mesh,map);
    const std::vector<double> zero(size_,0.);
    Field field(mesh,zero,zero,zero);
    for (const auto& raw:field.local_patches()) {
        std::map<std::size_t,std::array<Real,6>> rows;
        for(int j=0;j<9;++j) {
            const auto& a=raw.polynomial;
            const std::array<Real,3> ds{{a[1][j],2.*Real(a[3][j]),a[4][j]}};
            const std::array<Real,3> dt{{a[2][j],a[4][j],2.*Real(a[5][j])}};
            auto add=[&](std::size_t column,double scale) {
                auto& row=rows[column];
                for(int k=0;k<3;++k) {
                    row[k]+=Real(scale)*wy*(Real(raw.ds[0])*ds[k]+Real(raw.dt[0])*dt[k]);
                    row[3+k]+=Real(scale)*wz*(Real(raw.ds[1])*ds[k]+Real(raw.dt[1])*dt[k]);
                }
            };
            if(j<3) add(raw.id[j],1.);
            else for(const auto& c:map[raw.id[(j-3)/2]]) add(c.index,(j-3)%2 ? c.dgz : c.dgy);
        }
        Patch patch;
        patch.area=raw.area;
        for(const auto& item:rows) {
            patch.columns.push_back(item.first);
            std::array<Hp3Bounds,6> row;
            for(int k=0;k<6;++k) row[k]=bounds(item.second[k]);
            patch.gradient.push_back(row);
        }
        patches_.push_back(std::move(patch));
    }
    if (patches_.size()!=mesh.tri.size()*2)
        throw std::runtime_error("incomplete PS microtriangle coverage");
}

std::vector<Hp3Bounds> PsRoughnessCertificate::gradient(const std::vector<double>& model,double unit) const {
    if (model.size()!=size_ || !std::isfinite(unit) || unit<=0.) return {};
    std::vector<Real> sum(size_);
    for(const auto& patch:patches_) {
        std::array<Real,6> field{};
        for(std::size_t j=0;j<patch.columns.size();++j)
            for(int a=0;a<6;++a)
                field[a]+=range(patch.gradient[j][a])*model[patch.columns[j]];
        std::array<Real,6> integral{};
        for(int axis:{0,3}) for(int j=0;j<3;++j) for(int k=0;k<3;++k)
            integral[axis+j]+=2.*Real(patch.area)*moment(j,k)*field[axis+k];
        for(std::size_t j=0;j<patch.columns.size();++j)
            for(int a=0;a<6;++a)
                sum[patch.columns[j]]+=range(patch.gradient[j][a])*integral[a];
    }
    std::vector<Hp3Bounds> result;
    result.reserve(size_);
    for(Real x:sum) result.push_back(bounds(x/unit));
    return result;
}

Hp3Bounds PsRoughnessCertificate::change(const std::vector<double>& from,
                                        const std::vector<double>& to) const {
    if (from.size()!=size_ || to.size()!=size_) return {-infinity,infinity};
    if (from==to) return {0.,0.};
    Real total;
    for(const auto& patch:patches_) {
        std::array<Real,6> difference{},sum{};
        for(std::size_t j=0;j<patch.columns.size();++j) {
            const auto i=patch.columns[j];
            const Real p=Real(to[i])-from[i],ab=Real(to[i])+from[i];
            for(int k=0;k<6;++k) {
                const auto row=range(patch.gradient[j][k]);
                difference[k]+=row*p;
                sum[k]+=row*ab;
            }
        }
        for(int axis:{0,3}) for(int j=0;j<3;++j) for(int k=0;k<3;++k)
            total+=Real(patch.area)*moment(j,k)*difference[axis+j]*sum[axis+k];
    }
    return total.finite()?bounds(total):Hp3Bounds{-infinity,infinity};
}
}
