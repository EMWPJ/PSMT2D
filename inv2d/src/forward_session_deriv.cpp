// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Certificate, JVP, VJP, frequency-band adjoint, and probing methods for HP3DataSession.

#include "forward_session_internal.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/probe_random.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace inv2d {
using namespace fwd_internal;

std::array<hp3_interval::Real,9> HP3DataSession::Impl::certificate_weights(const CertificateSample& sample) const {
  using namespace hp3_interval;
  const auto& patch=certificate_patches.at(sample.patch);
  const Real dy=Real(sample.y)-patch.origin[0],dz=Real(sample.z)-patch.origin[1];
  const Real a=dy*patch.ds[0]+dz*patch.ds[1],b=dy*patch.dt[0]+dz*patch.dt[1];
  const Real basis[6]={1.,a,b,square(a),a*b,square(b)};
  std::array<Real,9> out{};
  for(int j=0;j<9;++j) for(int k=0;k<6;++k)out[j]+=basis[k]*patch.polynomial[k][j];
  return out;
}
int HP3DataSession::Impl::prepare_certificate_material(std::string& error) {
  using namespace hp3_interval;
  if(certificate_material_ready)return 0;
  if(!map.field || nv!=static_cast<int>(model.size()) || nq!=static_cast<int>(mesh.attr.size()*100)) {
    error="HP3 gradient certificate requires a nodal PS material map";return 1;
  }
  certificate_patches=map.field->local_patches();
  if(certificate_patches.size()!=map.earth.tri.size()*2) {
    error="HP3 PS certificate has incomplete microtriangle coverage";return 1;
  }
  std::vector<Real> values(map.m.size()),gy(map.m.size()),gz(map.m.size());
  for(int v=0;v<nv;++v) if(map.remap[v]>=0)values[map.remap[v]]=model[v];
  for(std::size_t i=0;i<values.size();++i) for(const auto& col:map.jac[i]) {
    gy[i]+=values[col.index]*col.dgy;gz[i]+=values[col.index]*col.dgz;
  }
  certificate_samples.assign(nq,{});
  certificate_quad.resize(2*static_cast<std::size_t>(nq));
  int earth=0;
  for(std::size_t t=0;t<mesh.attr.size();++t) {
    if(mesh.attr[t]<0) {
      for(int q=0;q<100;++q) certificate_quad[2*(100*t+q)]=
          certificate_quad[2*(100*t+q)+1]=map.sigma_quad.at(100*t+q);
      continue;
    }
    const int i=map.remap[mesh.tri[3*t]],j=map.remap[mesh.tri[3*t+1]],k=map.remap[mesh.tri[3*t+2]];
    for(int q=0;q<100;++q) {
      auto& sample=certificate_samples[100*t+q];
      material_point(map.earth.y[i],map.earth.z[i],map.earth.y[j],map.earth.z[j],
                     map.earth.y[k],map.earth.z[k],q,true,sample.y,sample.z);
      int parent=earth;
      int local=map.field->local_patch_at(parent,sample.y,sample.z);
      // Match the production value lookup when its parent is insufficient.
      if(local<0) for(parent=0;parent<static_cast<int>(map.earth.tri.size()/3);++parent) {
        local=map.field->local_patch_at(parent,sample.y,sample.z);
        if(local>=0)break;
      }
      if(local<0) {error="HP3 PS sample could not be located";return 1;}
      sample.patch=6*parent+local;
      const auto w=certificate_weights(sample);
      const auto& patch=certificate_patches.at(sample.patch);
      Real m;
      for(int v=0;v<3;++v) {
        const auto id=patch.id[v];
        m+=w[v]*values[id]+w[3+2*v]*gy[id]+w[4+2*v]*gz[id];
      }
      const auto sigma=hp3_conductivity({m.lo,m.hi});
      if(!(sigma.lower>0.) || !std::isfinite(sigma.upper)) {
        error="HP3 PS quadrature conductivity interval unavailable";return 1;
      }
      certificate_quad[2*(100*t+q)]=sigma.lower;
      certificate_quad[2*(100*t+q)+1]=sigma.upper;
    }
    ++earth;
  }
  certificate_station_ids=mesh.station;
  std::sort(certificate_station_ids.begin(),certificate_station_ids.end());
  if(certificate_station_ids.size()!=static_cast<std::size_t>(ns) ||
      std::adjacent_find(certificate_station_ids.begin(),certificate_station_ids.end())!=certificate_station_ids.end()) {
    error="HP3 certificate station indexing differs from retained bank";return 1;
  }
  certificate_station.resize(2*static_cast<std::size_t>(ns));
  for(int i=0;i<ns;++i) {
    const auto id=certificate_station_ids[i];
    if(id<0 || id>=nv || map.remap[id]<0) {error="HP3 station lacks an earth PS node";return 1;}
    const auto sigma=hp3_conductivity({model[id],model[id]});
    if(!(sigma.lower>0.) || !std::isfinite(sigma.upper)) {
      error="HP3 PS station conductivity interval unavailable";return 1;
    }
    certificate_station[2*i]=sigma.lower;certificate_station[2*i+1]=sigma.upper;
  }
  certificate_material_ready=true;
  return 0;
}
std::vector<Hp3Bounds> HP3DataSession::Impl::map_certificate_gradient(const std::vector<hp3_interval::Real>& quad,
                                              const std::vector<hp3_interval::Real>& station) const {
  using namespace hp3_interval;
  std::vector<Real> earth(map.m.size());
  for(std::size_t q=0;q<quad.size();++q) {
    const auto& sample=certificate_samples[q];
    if(sample.patch<0 || quad[q].zero())continue;
    const auto w=certificate_weights(sample);
    const auto& patch=certificate_patches[sample.patch];
    for(int v=0;v<3;++v) {
      const auto id=patch.id[v];
      earth[id]+=quad[q]*w[v];
      for(const auto& col:map.jac[id])
        earth[col.index]+=quad[q]*(w[3+2*v]*col.dgy+w[4+2*v]*col.dgz);
    }
  }
  std::vector<Hp3Bounds> out(nv,{0.,0.});
  for(int i=0;i<nv;++i)if(map.remap[i]>=0)out[i]={earth[map.remap[i]].lo,earth[map.remap[i]].hi};
  for(int i=0;i<ns;++i) {
    auto& v=out[certificate_station_ids[i]];
    const Real x=Real(v.lower,v.upper)+station[i];
    v={x.lo,x.hi};
  }
  return out;
}

int HP3DataSession::certify_misfit(const std::vector<double>& m,Hp3MisfitCertificate& result,
                                   std::string& error,bool refine) {
  return certify(m,result,0.,nullptr,{},error,refine);
}
int HP3DataSession::certify_gradient(const std::vector<double>& m,double target,
    Hp3MisfitCertificate& fit,Hp3GradientCertificate& gradient,std::string& error,
    const Hp3AdjointObserver& observer,bool refine) {
  return certify(m,fit,target,&gradient,observer,error,refine);
}
int HP3DataSession::certify(const std::vector<double>& m,Hp3MisfitCertificate& result,double target,
    Hp3GradientCertificate* gradient,const Hp3AdjointObserver& observer,std::string& error,bool refine) {
  using namespace hp3_interval;
  result={};if(gradient)*gradient={};error.clear();
  try {
    Impl& s=*impl_;
    if(s.identity(error))return 1;
    if(m!=s.model){error="HP3 enclosure requires the exact retained model";return 1;}
    using Enclosure=int(*)(int,int,int,double*,double*);
    using Export=void(*)(void*,int,const double*,const double*,double,double);
    using PsEnclosure=int(*)(int,int,int,int,double*,double*,const double*,const double*,const double*,
        double*,double*,Export,void*);
    auto enclose=reinterpret_cast<Enclosure>(dlsym(s.pin,"mt2d_session_hp3_enclosure"));
    auto ps_enclose=reinterpret_cast<PsEnclosure>(dlsym(s.pin,refine ?
        "mt2d_session_hp3_ps_refined_enclosure" : "mt2d_session_hp3_ps_enclosure"));
    const bool nodal=!s.cells && !s.q1 && !s.ps;
    if(nodal && (!ps_enclose || s.prepare_certificate_material(error))) {
      if(error.empty())error=refine ? "HP3 library lacks the refined PS enclosure interface" :
          "HP3 library lacks the nodal PS enclosure interface";
      return 1;
    }
    if(!nodal && (gradient || !enclose)) {error="HP3 certificate interface unavailable for this material";return 1;}
    EnvGuard env(s.request.work_dir);s.environment(env);
    for(auto& sum:result.sum_squares)sum={0.,0.};
    std::vector<std::vector<std::size_t>> rows[2];
    for(auto& mode:rows)mode.resize(s.freqs.size());
    for(std::size_t i=0;i<s.data.size();++i) {
      int index,slot;double scale,value;
      if(s.datum_row(i,index,slot,scale,value,error))return 1;
      const int mode=slot/2;
      rows[mode].at(index/s.ns).push_back(i);
      ++result.count[mode];
    }
    std::vector<double> boxes(static_cast<std::size_t>(s.ns)*8);
    for(int mode=0;mode<2;++mode) {
      std::vector<Real> quad(gradient?s.nq:0),station(gradient?s.ns:0);
      std::vector<double> q(2*quad.size()),v(2*station.size());
      bool complete=true,called_adjoint=false;
      for(std::size_t f=0;f<s.freqs.size();++f) {
        if(rows[mode][f].empty())continue;
        double stats[4]{};
        Hp3FrequencyCertificate system;
        system.frequency=s.freqs[f];system.mode=mode;
        const int rc=nodal ? ps_enclose(static_cast<int>(f),mode,s.ns,s.nq,boxes.data(),stats,
            s.certificate_quad.data(),s.certificate_station.data(),nullptr,nullptr,nullptr,nullptr,nullptr) :
            enclose(static_cast<int>(f),mode,s.ns,boxes.data(),stats);
        if(rc==0) {
          system.residual_upper=stats[0];system.coercivity_lower=stats[1];system.available=true;
        }
        result.systems.push_back(system);
        std::vector<Real> weights(gradient ? 4*s.ns : 0);
        bool smooth=system.available;
        for(const auto i:rows[mode][f]) {
          const auto& datum=s.data[i];
          const auto id=s.observation_rows[i]%s.ns;
          const bool phase=datum.q==Quantity::PhaseTe || datum.q==Quantity::PhaseTm;
          Hp3Bounds squared;
          if(system.available) {
            const double* x=boxes.data()+8*id;
            const Hp3ComplexBounds n{{x[0],x[1]},{x[2],x[3]}},d{{x[4],x[5]},{x[6],x[7]}};
            const Hp3Bounds scale{stats[2],stats[3]};
            squared=hp3_residual_square(n,d,scale,phase,datum.value,datum.sigma);
            if(gradient) {
              Hp3ComplexBounds w;
              if(!hp3_misfit_weight(n,d,scale,phase,datum.value,datum.sigma,result.count[mode],target,w))
                smooth=false;
              else {
                weights[4*id]+=Real(w.real.lower,w.real.upper);
                weights[4*id+2]+=Real(w.imag.lower,w.imag.upper);
              }
            }
          }
          result.sum_squares[mode]=hp3_sum_squares(result.sum_squares[mode],squared);
        }
        if(!gradient)continue;
        Hp3AdjointSystemCertificate adj;
        adj.frequency=s.freqs[f];adj.mode=mode;
        if(smooth) {
          std::vector<double> draw(4*s.ns);
          for(int i=0;i<s.ns;++i) {
            const auto r=weights[4*i],im=weights[4*i+2];
            draw[4*i]=r.lo;draw[4*i+1]=r.hi;draw[4*i+2]=im.lo;draw[4*i+3]=im.hi;
          }
          auto capture=[](void* user,int ndof,const double* rhs,const double* residual,double c,double r) {
            auto& out=*static_cast<Hp3AdjointSystemCertificate*>(user);
            out.rhs_upper=c;out.residual_upper=r;
            out.rhs.reserve(ndof);out.residual.reserve(ndof);
            for(int i=0;i<ndof;++i) {
              const auto a=rhs+4*i,b=residual+4*i;
              out.rhs.push_back({{a[0],a[1]},{a[2],a[3]}});
              out.residual.push_back({{b[0],b[1]},{b[2],b[3]}});
            }
          };
          if(!called_adjoint){++s.adjoints;called_adjoint=true;}
          if(ps_enclose(static_cast<int>(f),mode,s.ns,s.nq,boxes.data(),stats,s.certificate_quad.data(),
                s.certificate_station.data(),draw.data(),q.data(),v.data(),capture,&adj)==0
             && std::isfinite(adj.rhs_upper) && std::isfinite(adj.residual_upper)) {
            adj.available=true;
            for(int i=0;i<s.nq;++i)quad[i]+=Real(q[2*i],q[2*i+1]);
            for(int i=0;i<s.ns;++i)station[i]+=Real(v[2*i],v[2*i+1]);
          }
        }
        complete=complete && adj.available;
        if(observer)observer(adj);
        Hp3AdjointSystemCertificate summary;
        summary.frequency=adj.frequency;summary.mode=adj.mode;
        summary.rhs_upper=adj.rhs_upper;summary.residual_upper=adj.residual_upper;
        summary.available=adj.available;
        gradient->systems.push_back(std::move(summary));
      }
      if(gradient && complete && result.count[mode])
        gradient->gradient[mode]=s.map_certificate_gradient(quad,station);
    }
    return 0;
  } catch(const std::exception& ex) { error=ex.what();return 1; }
}
int HP3DataSession::jvp(const std::vector<double>&at,const std::vector<double>&direction,std::vector<double>&out,std::string&error){
  return jvp_selected(at,direction,{},out,error);
}

int HP3DataSession::jvp_selected(const std::vector<double>&at,const std::vector<double>&direction,
    const std::vector<int>& selected,std::vector<double>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model || direction.size()!=s.model.size()){error="HP3 JVP requires the exact retained model and full nodal direction";return 1;}
    for(double v:direction)if(!std::isfinite(v)){error="nonfinite HP3 direction";return 1;}
    if (!selected.empty() && (selected.size()!=s.freqs.size() || !s.selected_jv ||
        std::any_of(selected.begin(),selected.end(),[](int value) {return value<0;}) ||
        std::none_of(selected.begin(),selected.end(),[](int value) {return value>0;}))) {
      error="invalid frequency selection or unavailable HP3 selected tangent";
      return 1;
    }
    const bool fast_nodal_ps = (!s.ps && !s.q1 && !s.cells &&
        !s.map.ps_quad_w.empty() && s.map.ps_quad_hp3 &&
        s.map.ps_quad_w.size() == (s.map.earth.tri.size() / 3) * 100 * 9);
    if (fast_nodal_ps) {
      if (s.ws_jvp_dq.size() != static_cast<size_t>(s.nq)) {
        s.ws_jvp_dq.assign(static_cast<size_t>(s.nq), 0.0);
      }
    } else {
      s.ws_jvp_dq.assign(static_cast<size_t>(s.nq), 0.0);
    }
    s.ws_jvp_dv.assign(static_cast<size_t>(s.nv), 0.0);
    std::vector<double>& dq = s.ws_jvp_dq;
    std::vector<double>& dv = s.ws_jvp_dv;
    const double ln10=std::log(10.);
    if(s.ps){
      for(size_t t=0;t<s.mesh.attr.size();++t)if(s.ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=s.ps_cache.qbase[t]+q,k=t*100+q;dq[k]=-ln10*s.qsigma[k]*ps_row_value(s.ps->basis,s.ps_cache.qparent[row],s.ps_cache.qw.data()+9*row,direction);}
      for(int v=0;v<s.nv;++v)if(s.ps_cache.vparent[v]>=0)dv[v]=-ln10*s.vsigma[v]*ps_row_value(s.ps->basis,s.ps_cache.vparent[v],s.ps_cache.vw.data()+9*v,direction);
    }else if(s.q1){
      for(int k=0;k<s.nq;++k)if(s.q1quad[k].ids[0]>=0){double value=0;for(int j=0;j<4;++j)value+=s.q1quad[k].weights[j]*direction[s.q1quad[k].ids[j]];dq[k]=-ln10*s.qsigma[k]*value;}
      for(int k=0;k<s.nv;++k)if(s.q1vert[k].ids[0]>=0){double value=0;for(int j=0;j<4;++j)value+=s.q1vert[k].weights[j]*direction[s.q1vert[k].ids[j]];dv[k]=-ln10*s.vsigma[k]*value;}
    }else if(s.cells){
      for(int k=0;k<s.nq;++k)if(s.qcell[k]>=0)dq[k]=-ln10*s.qsigma[k]*direction[s.qcell[k]];
      for(int k=0;k<s.nv;++k)if(s.vcell[k]>=0)dv[k]=-ln10*s.vsigma[k]*direction[s.vcell[k]];
    }else{
    const size_t ne = s.map.m.size();
    s.ws_jvp_md.assign(ne, 0.0);
    s.ws_jvp_gy.assign(ne, 0.0);
    s.ws_jvp_gz.assign(ne, 0.0);
    std::vector<double>& md = s.ws_jvp_md;
    std::vector<double>& gy = s.ws_jvp_gy;
    std::vector<double>& gz = s.ws_jvp_gz;
    for(size_t i=0;i<direction.size();i++)if(s.map.remap[i]>=0)md[s.map.remap[i]]=direction[i];
    const size_t n_et = s.map.earth.tri.size() / 3;
    if (!s.map.ps_quad_w.empty() && s.map.ps_quad_hp3 && s.map.ps_quad_w.size() == n_et * 100 * 9) {
      for (size_t i = 0; i < ne; ++i) {
        double yv = 0.0, zv = 0.0;
        for (const auto& col : s.map.jac[i]) {
          const double mv = md[static_cast<size_t>(col.index)];
          yv += mv * col.dgy;
          zv += mv * col.dgz;
        }
        gy[i] = yv;
        gz[i] = zv;
      }
      if (s.map.earth_tri_id.size() != n_et) {
        s.map.earth_tri_id.clear();
        s.map.earth_tri_id.reserve(n_et);
        for (size_t t = 0; t < s.mesh.attr.size(); ++t) {
          if (s.mesh.attr[t] >= 0) s.map.earth_tri_id.push_back(static_cast<int>(t));
        }
      }
      const int* et_to_t = s.map.earth_tri_id.data();
      const int* etri = s.map.earth.tri.data();
      const double* md_p = md.data();
      const double* gy_p = gy.data();
      const double* gz_p = gz.data();
      const double* pw_p = s.map.ps_quad_w.data();
      const double* sq_p = s.map.sigma_quad.data();
      double* dq_p = dq.data();
      const int nworkers = inv2d_worker_threads();

      parallel_for_range(n_et, nworkers, [&](size_t beg, size_t end) {
        for (size_t et = beg; et < end; ++et) {
          const int v0 = etri[3 * et];
          const int v1 = etri[3 * et + 1];
          const int v2 = etri[3 * et + 2];
          const double m0 = md_p[v0], m1 = md_p[v1], m2 = md_p[v2];
          const double gy0 = gy_p[v0], gz0 = gz_p[v0];
          const double gy1 = gy_p[v1], gz1 = gz_p[v1];
          const double gy2 = gy_p[v2], gz2 = gz_p[v2];
          const double* w = pw_p + et * 900;
          const size_t kbase = static_cast<size_t>(et_to_t[et]) * 100;
          const double* sqk = sq_p + kbase;
          double* dqk = dq_p + kbase;
          for (int q = 0; q < 100; ++q, w += 9) {
            const double dm = w[0] * m0 + w[1] * m1 + w[2] * m2 +
                              w[3] * gy0 + w[4] * gz0 +
                              w[5] * gy1 + w[6] * gz1 +
                              w[7] * gy2 + w[8] * gz2;
            dqk[q] = -ln10 * sqk[q] * dm;
          }
        }
      });
    } else {
      vertex_gradients(s.map.earth,md,gy,gz);Field tangent(s.map.earth,md,gy,gz);
      int et=0;
      for(size_t t=0;t<s.mesh.attr.size();t++)if(s.mesh.attr[t]>=0){
        int id[3]={s.map.remap[s.mesh.tri[3*t]],s.map.remap[s.mesh.tri[3*t+1]],s.map.remap[s.mesh.tri[3*t+2]]};
        for(int q=0;q<100;q++){
          double x,z,dm;material_point(s.map.earth.y[id[0]],s.map.earth.z[id[0]],s.map.earth.y[id[1]],s.map.earth.z[id[1]],s.map.earth.y[id[2]],s.map.earth.z[id[2]],q,true,x,z);
          if(!tangent.value_in_triangle(et,x,z,dm)){error="HP3 tangent point outside PS cell";return 1;}
          dq[t*100+q]=-ln10*s.map.sigma_quad[t*100+q]*dm;
        }
        ++et;
      }
    }
    for(int id:s.mesh.station)dv[id]=-ln10/s.mesh.rho[id]*direction[id];
    }
    s.ws_jvp_raw.assign(static_cast<size_t>(s.ns)*s.freqs.size()*6, 0.0);
    std::vector<double>& raw = s.ws_jvp_raw;
    EnvGuard env(s.request.work_dir);s.environment(env);++s.jvps;
    if (!selected.empty()) {
      if (s.selected_jv(dq.data(),s.nq,dv.data(),s.nv,raw.data(),s.ns,
                        static_cast<int>(s.freqs.size()),selected.data())) {
        error="HP3 selected tangent failed";return 1;
      }
    } else if (s.survey_jv && s.freqs.size()>1) {
      if (s.survey_jv(dq.data(),s.nq,dv.data(),s.nv,raw.data(),s.ns,static_cast<int>(s.freqs.size()))) {
        error="HP3 retained survey tangent failed";return 1;
      }
    } else {
      for (std::size_t f=0;f<s.freqs.size();++f)
        if (s.jv(static_cast<int>(f),dq.data(),s.nq,dv.data(),s.nv,raw.data()+f*s.ns*6,s.ns)) {
          error="HP3 retained-factor tangent failed";return 1;
        }
    }
    out.resize(s.data.size());
    for(size_t d=0;d<s.data.size();d++){
      int index,slot;double scale,value;if(s.datum_row(d,index,slot,scale,value,error))return 1;
      out[d]=raw[static_cast<size_t>(index)*6+slot]*scale/s.data[d].sigma;
      if(!std::isfinite(out[d])){error="nonfinite HP3 weighted tangent";return 1;}
    }
    return 0;
  }catch(const std::exception& ex){error=ex.what();return 1;}
}


int HP3DataSession::vjp(const std::vector<double>&at,const std::vector<double>&weights,
    std::vector<double>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model||weights.size()!=s.data.size()){error="HP3 VJP requires exact retained model and weighted-data shape";return 1;}
    std::vector<double>draw;
    if (s.data_covector_draw(weights,draw,error)) return 1;
    return s.raw_adjoint(draw,out,error);
  }catch(const std::exception&ex){error=ex.what();return 1;}
}

int HP3DataSession::vjp_by_frequency_band(const std::vector<double>& at,const std::vector<double>& weights,
    const std::vector<int>& bands,std::vector<std::vector<double>>& columns,std::string& error) {
  error.clear();columns.clear();
  try {
    Impl& s=*impl_;
    if (s.identity(error) || !s.valid_bands(bands,error)) return 1;
    if (at!=s.model) {error="HP3 frequency-band VJP requires exact retained model";return 1;}
    std::vector<double> draw;
    if (s.data_covector_draw(weights,draw,error)) return 1;
    return s.grouped_adjoint(draw,bands,columns,error);
  } catch (const std::exception& ex) {error=ex.what();return 1;}
}
int HP3DataSession::set_gradient_frequency_bands(const std::vector<int>& bands,std::string& error) {
  error.clear();
  Impl& s=*impl_;
  if (bands==s.gradient_bands) return 0;
  if (!bands.empty()) {
    if (!s.valid_bands(bands,error) || s.pin_library(error)) return 1;
    if (!s.band_jt) {error="HP3 library lacks retained frequency-band adjoint";return 1;}
  }
  s.gradient_bands=bands;
  s.band_columns.clear();
  s.have_gradient=false;
  return 0;
}
const std::vector<std::vector<double>>& HP3DataSession::gradient_frequency_bands() const {
  static const std::vector<std::vector<double>> empty;
  const Impl& s=*impl_;
  return (s.have_gradient && s.ready && s.epoch==mt2d_wrapper_epoch)?s.band_columns:empty;
}

int HP3DataSession::probe_columns(const std::vector<double>&at,int count,
    std::vector<std::vector<double>>&out,std::string&error){
  error.clear();out.clear();
  try{
    Impl& s=*impl_;if(s.identity(error))return 1;
    if(at!=s.model || count<0){error="HP3 probes require the exact retained model and a nonnegative column count";return 1;}
    std::vector<std::vector<double>> columns;
    columns.reserve(static_cast<size_t>(count));
    std::vector<double> draw(static_cast<size_t>(s.ns)*s.freqs.size()*6);
    for (int p=0;p<count;++p) {
      std::fill(draw.begin(),draw.end(),0.);
      double ignored=0.;
      if (contribute_phi_draw(s.predictions,s.ns,s.freqs,s.data,draw.data(),-1,ignored,error,p)) return 1;
      std::vector<double> raw;
      if (s.raw_adjoint(draw,raw,error)) return 1;
      columns.push_back(std::move(raw));
    }
    out=std::move(columns);return 0;
  }catch(const std::exception&ex){error=ex.what();return 1;}
}

}  // namespace inv2d
