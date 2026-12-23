/* Copyright (c) 2026 Peijie Wang et al.
 * SPDX-License-Identifier: LGPL-3.0-or-later
 * See LICENSE and COPYING for full terms.
 */

#ifndef MT2D_HP3_INTERVAL_H
#define MT2D_HP3_INTERVAL_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__FAST_MATH__)
#error "HP3 interval certification requires IEEE floating point arithmetic"
#endif

namespace hp3_interval {
static_assert(std::numeric_limits<double>::is_iec559,"HP3 interval certification requires IEEE binary64");
constexpr double infinity=std::numeric_limits<double>::infinity();
inline double down(double value) { return std::nextafter(value,-infinity); }
inline double up(double value) { return std::nextafter(value,infinity); }

struct Real {
    double lo=0.,hi=0.;
    Real()=default;
    Real(double value):lo(value),hi(value) {}
    Real(double lower,double upper):lo(lower),hi(upper) {}
    bool zero() const { return lo==0. && hi==0.; }
    bool finite() const { return std::isfinite(lo) && std::isfinite(hi) && lo<=hi; }
};
inline Real operator-(Real x) { return {-x.hi,-x.lo}; }
inline Real operator+(Real x,Real y) {
    if (x.zero()) return y;
    if (y.zero()) return x;
    return {down(x.lo+y.lo),up(x.hi+y.hi)};
}
inline Real operator-(Real x,Real y) { return x+-y; }
inline Real operator*(Real x,Real y) {
    if (x.zero() || y.zero()) return {};
    const auto ends=std::minmax({x.lo*y.lo,x.lo*y.hi,x.hi*y.lo,x.hi*y.hi});
    return {down(ends.first),up(ends.second)};
}
inline Real operator/(Real x,Real y) {
    if (y.lo<=0. && y.hi>=0.) throw std::runtime_error("HP3 interval divisor contains zero");
    if (x.zero()) return {};
    const auto ends=std::minmax({x.lo/y.lo,x.lo/y.hi,x.hi/y.lo,x.hi/y.hi});
    return {down(ends.first),up(ends.second)};
}
inline Real& operator+=(Real& x,Real y) { return x=x+y; }
inline Real abs(Real x) {
    if (x.hi<0.) return -x;
    return {std::max(0.,x.lo),std::max(-x.lo,x.hi)};
}
inline Real square(Real x) {
    x=abs(x);
    return {x.lo==0. ? 0. : std::max(0.,down(x.lo*x.lo)),x.hi==0. ? 0. : up(x.hi*x.hi)};
}
inline Real root(Real x) {
    if (x.hi<0.) throw std::runtime_error("negative HP3 interval square root");
    return {x.lo<=0. ? 0. : down(std::sqrt(x.lo)),x.hi==0. ? 0. : up(std::sqrt(x.hi))};
}

struct Complex {
    Real re,im;
    Complex()=default;
    Complex(Real real,Real imaginary={}):re(real),im(imaginary) {}
};
inline Complex operator+(Complex x,Complex y) { return {x.re+y.re,x.im+y.im}; }
inline Complex operator-(Complex x,Complex y) { return {x.re-y.re,x.im-y.im}; }
inline Complex operator*(Complex x,Real y) { return {x.re*y,x.im*y}; }
inline Complex operator/(Complex x,Real y) { return {x.re/y,x.im/y}; }
inline Complex operator*(Complex x,Complex y) {
    return {x.re*y.re-x.im*y.im,x.re*y.im+x.im*y.re};
}
inline Complex& operator+=(Complex& x,Complex y) { return x=x+y; }
inline Real norm2(Complex x) { return square(x.re)+square(x.im); }
inline Complex conj(Complex x) { return {x.re,-x.im}; }

} // namespace hp3_interval
#endif
