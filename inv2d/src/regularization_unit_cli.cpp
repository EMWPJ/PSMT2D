// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

// Computes the PS unit-shift regularization energy for multilevel lambda scaling.
#include "inv2d/meshio.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
int main(int argc,char**argv) {
  if(argc!=3) {std::cerr<<"usage: inv2d_regularization_unit mesh obs.dat\n";return 1;}
  try {
    inv2d::ForwardMesh m;std::string error;
    if(!inv2d::read_mesh(argv[1],m,error))throw std::runtime_error(error);
    auto data=inv2d::read_modem_list(argv[2],error);
    if(!error.empty())throw std::runtime_error(error);
    std::vector<double> sx;std::vector<std::pair<double,double>> points;
    for(int id:m.station) {sx.push_back(m.y.at(id));points.emplace_back(m.y.at(id),m.z.at(id));}
    auto survey=inv2d::check_survey(data,sx);
    if(!survey.ok)throw std::runtime_error(survey.reason);
    std::sort(points.begin(),points.end());inv2d::PSSurveyDomain domain;
    for(auto p:points){domain.survey_x.push_back(p.first);domain.survey_z.push_back(p.second);}
    std::vector<int> used(m.y.size()),map(m.y.size(),-1);
    for(size_t t=0;t<m.attr.size();++t)if(m.attr[t]>0)for(int k=0;k<3;++k)used.at(m.tri[3*t+k])=1;
    inv2d::Mesh earth;
    for(size_t i=0;i<used.size();++i)if(used[i]){map[i]=earth.y.size();earth.y.push_back(m.y[i]);earth.z.push_back(m.z[i]);}
    for(size_t t=0;t<m.attr.size();++t)if(m.attr[t]>0)for(int k=0;k<3;++k)earth.tri.push_back(map.at(m.tri[3*t+k]));
    inv2d::PSRegularization r(earth,survey.length_m,1,1,0,&domain);
    std::cout<<std::setprecision(17)<<r.unit_shift_energy()<<"\n";
  }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 2;}
}
