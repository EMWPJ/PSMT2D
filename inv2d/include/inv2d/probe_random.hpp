// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace inv2d {
// Six distinct response slots. Checked mixed-radix encoding is injective in
// the physical tuple; unlike XOR of small linear terms it cannot alias rows.
inline std::uint64_t physical_probe_row(int f,int n,int s,int slot){
 if(f<0||n<=0||s<0||s>=n||slot<0||slot>=6)throw std::invalid_argument("invalid physical probe key");
 const auto maximum=std::numeric_limits<std::uint64_t>::max();
 const std::uint64_t ff=f,nn=n,ss=s;
 if(ff>(maximum-ss)/nn)throw std::overflow_error("probe row overflow");
 const auto station=ff*nn+ss;
 if(station>(maximum-static_cast<std::uint64_t>(slot))/6)throw std::overflow_error("probe slot overflow");
 return station*6+static_cast<std::uint64_t>(slot);
}
inline std::uint64_t probe_mix64(std::uint64_t x){
 x^=x>>30;x*=UINT64_C(0xbf58476d1ce4e5b9);x^=x>>27;
 x*=UINT64_C(0x94d049bb133111eb);return x^(x>>31);
}
// For fixed probe, this is a bijection of the checked physical row counter.
inline std::uint64_t probe_counter(int f,int n,int s,int slot,int p){
 if(p<0)throw std::invalid_argument("negative probe index");
 return probe_mix64(physical_probe_row(f,n,s,slot)^probe_mix64(static_cast<std::uint64_t>(p)+UINT64_C(0x9e3779b97f4a7c15)));
}
inline double data_probe_sign(int f,int n,int s,int slot,int p){return (probe_counter(f,n,s,slot,p)&1)?1.:-1.;}
}
