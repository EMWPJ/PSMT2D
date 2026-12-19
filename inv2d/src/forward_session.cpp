// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Retained-factor HP3DataSession core lifecycle, forward/adjoint evaluation,
// and parameterized session wrappers (RectCells, RectQ1, PSControlBasis).

#include "forward_session_internal.hpp"
#include "inv2d/phase.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
using namespace fwd_internal;

HP3DataSession::Impl::Impl(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r)
    :mesh(std::move(m)),data(std::move(d)),freqs(std::move(f)),request(std::move(r)) {
  request.lib_path=absolute_path(request.lib_path);request.work_dir=absolute_path(request.work_dir);
}
HP3DataSession::Impl::~Impl(){
  if(pin){if(epoch!=0 && epoch==mt2d_wrapper_epoch && close){close();++mt2d_wrapper_epoch;}dlclose(pin);}
}
int HP3DataSession::Impl::identity(std::string& error) const {
  if(!ready || epoch!=mt2d_wrapper_epoch){error="HP3 session invalidated by another forward call";return 1;}
  return 0;
}
void HP3DataSession::Impl::environment(EnvGuard& env) const {
  env.set("MT2D_QUASI_STATIC","1");
  env.set("MT2D_PARDISO_MODE","c6");
  env.set("MT2D_PARDISO_FACTORS","2");env.set("MT2D_AIR_DTN","0");
}
int HP3DataSession::Impl::pin_library(std::string& error){
  if(pin){if(info&&jt&&jv&&close)return 0;error="HP3 library lacks retained-factor session API";return 1;}
  pin=dlopen(request.lib_path.c_str(),RTLD_NOW);
  if(!pin){error="cannot pin HP3 library";return 1;}
  info=reinterpret_cast<Info>(dlsym(pin,"mt2d_session_info"));
  jt=reinterpret_cast<JT>(dlsym(pin,"mt2d_session_jt"));jv=reinterpret_cast<JV>(dlsym(pin,"mt2d_session_jv"));
  band_jt=reinterpret_cast<BandJT>(dlsym(pin,"mt2d_session_survey_jt_bands"));
  survey_jt=reinterpret_cast<SurveyJT>(dlsym(pin,"mt2d_session_survey_jt"));
  survey_jv=reinterpret_cast<SurveyJV>(dlsym(pin,"mt2d_session_survey_jv"));
  selected_jv=reinterpret_cast<SelectedJV>(dlsym(pin,"mt2d_session_survey_jv_selected"));
  close=reinterpret_cast<Close>(dlsym(pin,"mt2d_session_close"));
  if(!info||!jt||!jv||!close){error="HP3 library lacks retained-factor session API";return 1;}
  return 0;
}
int HP3DataSession::Impl::datum_row(size_t d,int& index,int& slot,double& raw_scale,double& value,std::string&error) const {
  const Datum& one=data[d];
  index=observation_rows[d];
  const Prediction* p=&predictions[index];
  switch(one.q){
    case Quantity::Log10RhoTe:slot=0;value=std::log10(p->rho_te);raw_scale=1/(std::log(10.)*p->rho_te);break;
    case Quantity::PhaseTe:slot=1;value=p->phase_te;raw_scale=-1;break;
    case Quantity::Log10RhoTm:slot=2;value=std::log10(p->rho_tm);raw_scale=1/(std::log(10.)*p->rho_tm);break;
    case Quantity::PhaseTm:slot=3;value=p->phase_tm;raw_scale=-1;break;
    default:error="HP3 session supports TE/TM observations only";return 1;
  }
  if(!std::isfinite(value)||!std::isfinite(raw_scale)){error="nonfinite HP3 session prediction";return 1;}
  return 0;
}
int HP3DataSession::Impl::index_observations(std::string& error) {
  if (predictions.size()!=freqs.size()*static_cast<std::size_t>(ns)) {
    error="HP3 prediction shape mismatch";return 1;
  }
  if (!observation_rows.empty()) return 0;
  std::vector<int> rows;
  rows.reserve(data.size());
  for (const Datum& datum:data) {
    const int f=nearest_frequency(freqs,datum.freq_hz);
    int row=-1;
    double distance=1.;
    if (f>=0) for (int s=0;s<ns;++s) {
      const int k=f*ns+s;
      const double dy=std::abs(predictions[k].y_m-datum.x_m);
      if (dy<=distance && (row<0 || dy<distance)) {
        row=k;distance=dy;
      }
    }
    if (row<0) {
      error="HP3 session observation does not match a prediction";return 1;
    }
    rows.push_back(row);
  }
  observation_rows=std::move(rows);
  return 0;
}
int HP3DataSession::Impl::forward(const std::vector<double>& full,std::string&error){
  if(ready && identity(error))return 1;
  if(!valid_element_orders(mesh,request,error)||!q1_preflight(mesh,freqs,request,error)||!ps_control_preflight(mesh,freqs,request,error))return 1;
  if(request.forward_discretization!="hp3" || request.geometric_sigma || request.dp1_log10 || request.element_log10 || request.nlevel || request.lattice_grid || (request.cell_model && !cells) || (request.q1_model && !q1) || (request.ps_control_model && !ps)){
    error="HP3 session requires nodal PS hp3 material";return 1;
  }
  if(full.size()!=(ps?static_cast<size_t>(ps->basis.parameter_count()):q1?static_cast<size_t>(q1->size()):cells?static_cast<size_t>(cells->size()):mesh.rho.size()) || data.empty() || freqs.empty()){error="HP3 session model/data shape mismatch";return 1;}
  for(const Datum& d:data)if(d.q==Quantity::TipperRe||d.q==Quantity::TipperIm || !(d.sigma>0) || !std::isfinite(d.sigma)||!std::isfinite(d.value)){
    error="HP3 session requires finite positive-error TE/TM observations";return 1;
  }
  if(ps)for(double m:full)if(!cell_material_representable(m)){error="unrepresentable PS control";return 1;}
  if(q1)for(double m:full)if(!cell_material_representable(m)){error="unrepresentable Q1 material";return 1;}
  if(cells){
    if(!cell_material_representable(cells->background_log10)){
      error="unrepresentable rectangular-cell background material";return 1;
    }
    for(double m:full)if(!cell_material_representable(m)){
      error="unrepresentable rectangular-cell material";return 1;
    }
  }
  std::vector<double> next_rho(full.size());
  for(size_t i=0;i<full.size();i++){
    const double rho=std::pow(10.,full[i]);if(!std::isfinite(full[i])||!std::isfinite(rho)||!(rho>0)){error="nonfinite HP3 session model";return 1;}
    next_rho[i]=rho;
  }
  if(request.cell_cut_quadrature && !cells){error="cut quadrature requires RectCells session";return 1;}
  if(request.cell_cut_quadrature||q1||ps){
    if(mesh.station.empty()||!std::isfinite(request.side_sigma)||!(request.side_sigma>0)||!std::isfinite(request.side_depth_left)||!std::isfinite(request.side_depth_right)){error="invalid cut boundary/stations";return 1;}
    for(double rho:mesh.rho)if(!std::isfinite(rho)||!(rho>0)){error="invalid cut mesh resistivity";return 1;}
    for(double f:freqs)if(!std::isfinite(f)||!(f>0)){error="invalid cut frequency";return 1;}
    for(const Datum& d:data){
      if(!std::isfinite(d.x_m)||!std::isfinite(d.freq_hz)||nearest_frequency(freqs,d.freq_hz)<0||static_cast<int>(d.q)<0||static_cast<int>(d.q)>3){error="cut observation does not match TE/TM geometry";return 1;}
      bool matched=false;for(int v:mesh.station)if(v>=0&&static_cast<size_t>(v)<mesh.y.size()&&std::abs(mesh.y[v]-d.x_m)<=1.)matched=true;
      if(!matched){error="cut observation does not match a station";return 1;}
    }
  }
  if(ps){
    PSControlModel next{ps->basis,full};
    if(ps_cache.qbase.empty()&&!prepare_ps_cache(mesh,next,ps_cache,error))return 1;
    if(!valid_ps_samples(next,ps_cache,error))return 1;
  }
  if(q1){if(prepare_q1(error))return 1;}
  if(cells){if(prepare_cells(error))return 1;}
  if(pin_library(error))return 1;
  if(request.cell_cut_quadrature){typedef int(*Capability)();auto cap=reinterpret_cast<Capability>(dlsym(pin,"mt2d_hp3_adjoint_version"));if(!cap||cap()!=2){error="HP3 SIGQ3 capability unavailable";return 1;}}
  std::vector<int> te,tm;active_modes(data,freqs,te,tm);
  ready=false;have_gradient=false;gradient.clear();band_columns.clear();model.clear();
  certificate_material_ready=false;
  if(ps){
    ps->log10_rho=full;model=full;nq=static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.y.size());qsigma.assign(nq,0);vsigma.assign(nv,0);
    for(size_t t=0;t<mesh.attr.size();++t)if(ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=ps_cache.qbase[t]+q;qsigma[t*100+q]=std::pow(10.,-ps_row_value(ps->basis,ps_cache.qparent[row],ps_cache.qw.data()+9*row,full));}
    for(int v=0;v<nv;++v)if(ps_cache.vparent[v]>=0)vsigma[v]=std::pow(10.,-ps_row_value(ps->basis,ps_cache.vparent[v],ps_cache.vw.data()+9*v,full));
  }else if(q1){
    q1->log10_rho=full;model=full;
    for(int k=0;k<nq;++k)qsigma[k]=q1quad[k].ids[0]>=0?std::pow(10.,-q1_stencil_value(q1quad[k],model,q1->bg_log10_rho)):0;
    for(int k=0;k<nv;++k)vsigma[k]=q1vert[k].ids[0]>=0?std::pow(10.,-q1_stencil_value(q1vert[k],model,q1->bg_log10_rho)):0;
  }else if(cells){
    cells->log10_rho=full;request.cell_model=cells.get();model=full;
    for(int k=0;k<nq;++k)if(qcell[k]>=0)qsigma[k]=std::pow(10.,-model[qcell[k]]);
    for(int k=0;k<nv;++k)if(vcell[k]>=0)vsigma[k]=std::pow(10.,-model[vcell[k]]);
  }
  else mesh.rho=std::move(next_rho);
  ++forwards;
  int rc=run_forward_impl(mesh,freqs,request,predictions,error,nullptr,0,nullptr,nullptr,nullptr,nullptr,0,nullptr,nullptr,te.data(),tm.data(),true,cells?&qcell:nullptr,cells?&vcell:nullptr,cut_packet.get(),cut_packet?&cut_orders:nullptr,q1?&q1quad:nullptr,q1?&q1vert:nullptr,ps?&ps_cache:nullptr, (cells||q1||ps)?nullptr:&map);
  epoch=mt2d_wrapper_epoch;
  if(rc)return rc;
  int nf=0;const int expected_nq=cells?static_cast<int>(qcell.size()):static_cast<int>(mesh.attr.size())*100;
  if(info(&nf,&ns,&nq,&nv)!=0 || nf!=static_cast<int>(freqs.size()) || ns<1 || nv!=static_cast<int>(mesh.rho.size()) || nq!=expected_nq){
    error="HP3 retained factor bank dimensions mismatch";return 1;
  }
  model=full;
  if(index_observations(error))return 1;
  residual.resize(data.size());phi=0;
  for(size_t d=0;d<data.size();d++){
    int index,slot;double scale,value;
    if(datum_row(d,index,slot,scale,value,error))return 1;
    bool phase=slot==1||slot==3;
    // Match the established wrapped residual, with sign chosen for dphi=2 J_w^T r.
    residual[d]=-(phase?phase_delta(data[d].value,value):data[d].value-value)/data[d].sigma;
    phi+=residual[d]*residual[d];
  }
  ready=true;return 0;
}
int HP3DataSession::Impl::prepare_q1(std::string&error){
  (void)error;
  if(q1quad.empty()){
    nq=static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.y.size());q1quad.resize(nq);q1vert.resize(nv);
    for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0){int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
      for(int v:{a,b,c})q1vert[v]=q1_stencil(*q1,mesh.y[v],mesh.z[v]);
      for(int q=0;q<100;++q){double y,z;material_point(mesh.y[a],mesh.z[a],mesh.y[b],mesh.z[b],mesh.y[c],mesh.z[c],q,true,y,z);q1quad[t*100+q]=q1_stencil(*q1,y,z);}
    }
  }
  qsigma.assign(nq,0);vsigma.assign(nv,0);return 0;
}
int HP3DataSession::Impl::prepare_cells(std::string&error){
  if(mesh.y.size()!=mesh.z.size() || mesh.y.size()!=mesh.rho.size() || mesh.tri.size()!=mesh.attr.size()*3){
    error="cell session geometry shape mismatch";return 1;
  }
  for(int v:mesh.tri)if(v<0 || static_cast<size_t>(v)>=mesh.y.size()){
    error="cell session triangle vertex out of bounds";return 1;
  }
  if(request.cell_cut_quadrature)for(int v:mesh.station){
    if(v<0||static_cast<size_t>(v)>=mesh.y.size()){error="invalid cut station";return 1;}
    bool earth=false;for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0)for(int j=0;j<3;++j)earth=earth||mesh.tri[3*t+j]==v;
    if(!earth){error="cut station has no underground support";return 1;}
  }
  // Geometry-only assignments survive every model update. Air is never a parameter.
  if(qcell.empty()){
    if(request.cell_cut_quadrature){try{cut_orders=request.element_orders.empty()?fixed_hp3_cut_orders(mesh):request.element_orders;cut_order_fingerprint=order_hash(cut_orders);cut_packet.reset(new RectCellQuadrature(build_rect_cell_quadrature(mesh,*cells,cut_orders)));}catch(const std::exception& ex){error=ex.what();return 1;}if(cut_packet->total_points()>static_cast<size_t>(std::numeric_limits<int>::max())){error="cut quadrature exceeds native integer capacity";return 1;}}
    nq=cut_packet?static_cast<int>(cut_packet->total_points()):static_cast<int>(mesh.attr.size())*100;nv=static_cast<int>(mesh.rho.size());
    qcell.assign(nq,-1);vcell.assign(nv,-1);if(cut_packet)qcell=cut_packet->cell;
    for(size_t t=0;t<mesh.attr.size();++t)if(mesh.attr[t]>=0){
      int a=mesh.tri[3*t],b=mesh.tri[3*t+1],c=mesh.tri[3*t+2];
      for(int v:{a,b,c})vcell[v]=cells->cell_at(mesh.y[v],mesh.z[v]);
      if(!cut_packet)for(int q=0;q<100;++q){double y,z;material_point(mesh.y[a],mesh.z[a],mesh.y[b],mesh.z[b],mesh.y[c],mesh.z[c],q,true,y,z);qcell[t*100+q]=cells->cell_at(y,z);}
    }
  }
  if(cut_packet && (order_hash(cut_orders)!=cut_order_fingerprint || (!request.element_orders.empty()&&cut_orders!=request.element_orders))){error="cut geometry/order cache fingerprint mismatch";return 1;}
  qsigma.assign(nq,0.);vsigma.assign(nv,0.);
  return 0;
}
int HP3DataSession::Impl::material_transpose(const std::vector<double>&dq,const std::vector<double>&dv,std::vector<double>&out,std::string&error){
  if(ps){out.assign(ps->basis.parameter_count(),0.);const double ln10=std::log(10.);
    for(size_t t=0;t<mesh.attr.size();++t)if(ps_cache.qbase[t]>=0)for(int q=0;q<100;++q){size_t row=ps_cache.qbase[t]+q,k=t*100+q;ps_row_scatter(ps->basis,ps_cache.qparent[row],ps_cache.qw.data()+9*row,-ln10*qsigma[k]*dq[k],out);}
    for(int v=0;v<nv;++v)if(ps_cache.vparent[v]>=0)ps_row_scatter(ps->basis,ps_cache.vparent[v],ps_cache.vw.data()+9*v,-ln10*vsigma[v]*dv[v],out);return 0;
  }
  if(q1){out.assign(q1->size(),0.);const double ln10=std::log(10.);for(int k=0;k<nq;++k)if(q1quad[k].ids[0]>=0)for(int j=0;j<4;++j)out[q1quad[k].ids[j]]-=ln10*qsigma[k]*dq[k]*q1quad[k].weights[j];for(int k=0;k<nv;++k)if(q1vert[k].ids[0]>=0)for(int j=0;j<4;++j)out[q1vert[k].ids[j]]-=ln10*vsigma[k]*dv[k]*q1vert[k].weights[j];return 0;}
  if(!cells){std::vector<double>unused;return apply_sigma_deriv(map,mesh,0.,0.,dq,dv,unused,error,nullptr,&out,true,true);}
  out.assign(cells->size(),0.);const double ln10=std::log(10.);
  for(int k=0;k<nq;++k)if(qcell[k]>=0)out[qcell[k]]-=ln10*qsigma[k]*dq[k];
  // Include every native direct vertex term, not just a presumed station subset.
  for(int k=0;k<nv;++k)if(vcell[k]>=0)out[vcell[k]]-=ln10*vsigma[k]*dv[k];
  return 0;
}
bool HP3DataSession::Impl::valid_bands(const std::vector<int>& bands,std::string& error) const {
  if (bands.empty() || bands.size()!=freqs.size()) {
    error="HP3 frequency partition must contain one label per retained frequency";return false;
  }
  std::vector<bool> present(bands.size(),false);
  for (int b:bands) {
    if (b<0 || static_cast<size_t>(b)>=bands.size()) {
      error="HP3 frequency band out of range";return false;
    }
    present[b]=true;
  }
  const auto first_empty=std::find(present.begin(),present.end(),false);
  if (std::find(first_empty,present.end(),true)!=present.end()) {
    error="HP3 frequency bands must have contiguous labels";return false;
  }
  return true;
}
int HP3DataSession::Impl::data_covector_draw(const std::vector<double>& weights,std::vector<double>& draw,std::string& error) {
  if (weights.size()!=data.size()) {error="HP3 VJP data covector size mismatch";return 1;}
  draw.assign(static_cast<size_t>(ns)*freqs.size()*6,0.);
  for (size_t d=0;d<data.size();++d) {
    int index,slot;double scale,value;
    if (datum_row(d,index,slot,scale,value,error)) return 1;
    auto& entry=draw[static_cast<size_t>(index)*6+slot];
    entry+=weights[d]*scale/data[d].sigma;
    if (!std::isfinite(entry)) {error="nonfinite HP3 VJP data covector";return 1;}
  }
  return 0;
}
// Labels and retained-model identity are checked by the caller.
int HP3DataSession::Impl::grouped_adjoint(const std::vector<double>& draw,const std::vector<int>& bands,
    std::vector<std::vector<double>>& columns,std::string& error) {
  if (!band_jt) {error="HP3 library lacks retained frequency-band adjoint";return 1;}
  const int count=*std::max_element(bands.begin(),bands.end())+1;
  std::vector<std::vector<double>> quad(count),vertex(count),next(count);
  std::vector<double*> qp(count),vp(count);
  for (int b=0;b<count;++b) {
    quad[b].resize(nq);vertex[b].resize(nv);
    qp[b]=quad[b].data();vp[b]=vertex[b].data();
  }
  EnvGuard env(request.work_dir);
  environment(env);
  ++adjoints;
  if (band_jt(draw.data(),ns,static_cast<int>(freqs.size()),bands.data(),count,qp.data(),nq,vp.data(),nv)) {
    error="HP3 retained frequency-band adjoint failed";return 1;
  }
  for (int b=0;b<count;++b) if (material_transpose(quad[b],vertex[b],next[b],error)) return 1;
  columns.swap(next);
  return 0;
}
int HP3DataSession::Impl::raw_adjoint(const std::vector<double>& draw, std::vector<double>& out, std::string& error) {
  ws_adj_dq.assign(static_cast<size_t>(nq), 0.0);
  ws_adj_dv.assign(static_cast<size_t>(nv), 0.0);
  EnvGuard env(request.work_dir);
  environment(env);
  ++adjoints;
  if (survey_jt && freqs.size()>1) {
    if (survey_jt(draw.data(),ns,static_cast<int>(freqs.size()),ws_adj_dq.data(),nq,ws_adj_dv.data(),nv)) {
      error="HP3 retained survey adjoint failed";return 1;
    }
  } else {
    std::vector<double> q(nq),v(nv);
    for (std::size_t f=0;f<freqs.size();++f) {
      if (jt(static_cast<int>(f),draw.data()+f*ns*6,ns,q.data(),nq,v.data(),nv)) {
        error="HP3 retained-factor adjoint failed";return 1;
      }
      for (int k=0;k<nq;++k) ws_adj_dq[k]+=q[k];
      for (int k=0;k<nv;++k) ws_adj_dv[k]+=v[k];
    }
  }
  return material_transpose(ws_adj_dq,ws_adj_dv,out,error);
}
int HP3DataSession::Impl::adjoint(std::string&error){
  if(identity(error))return 1;
  if(have_gradient)return 0;
  ws_adj_draw.assign(static_cast<size_t>(ns)*freqs.size()*6, 0.0);
  for (std::size_t d=0;d<data.size();++d) {
    int index,slot;double scale,value;
    if (datum_row(d,index,slot,scale,value,error)) return 1;
    ws_adj_draw[static_cast<std::size_t>(index)*6+slot]+=2.*residual[d]*scale/data[d].sigma;
  }
  if (gradient_bands.empty()) {
    if (raw_adjoint(ws_adj_draw,gradient,error)) return 1;
  } else {
    if (grouped_adjoint(ws_adj_draw,gradient_bands,band_columns,error)) return 1;
    gradient.assign(model.size(),0.);
    for (auto& column:band_columns) for (size_t i=0;i<gradient.size();++i) {
      gradient[i]+=column[i];
      column[i]*=.5; // draw contains the gradient of ||r||^2; expose J_w^T r.
    }
  }
  have_gradient=true;return 0;
}

HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectCells&c)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){
  c.validate();impl_->cells.reset(new RectCells(c));impl_->request.cell_model=impl_->cells.get();
}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectQ1&q)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){q.validate();impl_->q1.reset(new RectQ1(q));impl_->request.q1_model=impl_->q1.get();}
HP3DataSession::HP3DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const PSControlBasis&basis)
  :impl_(new Impl(std::move(m),std::move(d),std::move(f),std::move(r))){
  // The explicit immutable basis is authoritative; caller-owned material objects
  // are never retained. Conflicting overrides still fail the normal preflight.
  if(impl_->request.ps_control_model)throw std::invalid_argument("session PS basis requires no raw PS model override");
  PSControlModel model{basis,std::vector<double>(basis.parameter_count(),2.)};auto check=impl_->request;check.ps_control_model=&model;std::string error;
  if(!valid_element_orders(impl_->mesh,check,error)||!ps_control_preflight(impl_->mesh,impl_->freqs,check,error))throw std::invalid_argument(error);
  impl_->ps.reset(new PSControlModel(std::move(model)));impl_->request.ps_control_model=impl_->ps.get();
}
HP3CellDataSession::HP3CellDataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectCells&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3CellDataSession::~HP3CellDataSession()=default;
int HP3CellDataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3CellDataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3CellDataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3CellDataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3CellDataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3CellDataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3CellDataSession::jvp_calls()const{return session_->jvp_calls();}
HP3Q1DataSession::HP3Q1DataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const RectQ1&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3Q1DataSession::~HP3Q1DataSession()=default;
int HP3Q1DataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3Q1DataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3Q1DataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3Q1DataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3Q1DataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3Q1DataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3Q1DataSession::jvp_calls()const{return session_->jvp_calls();}
HP3PSControlDataSession::HP3PSControlDataSession(ForwardMesh m,std::vector<Datum>d,std::vector<double>f,ForwardRequest r,const PSControlBasis&c)
 :session_(new HP3DataSession(std::move(m),std::move(d),std::move(f),std::move(r),c)){}
HP3PSControlDataSession::~HP3PSControlDataSession()=default;
int HP3PSControlDataSession::evaluate(const std::vector<double>&m,bool a,double&p,std::vector<double>&g,std::vector<double>&r,std::vector<Prediction>&v,std::string&e){return session_->evaluate(m,a,p,g,r,v,e);}
int HP3PSControlDataSession::jvp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->jvp(m,d,o,e);}
int HP3PSControlDataSession::vjp(const std::vector<double>&m,const std::vector<double>&d,std::vector<double>&o,std::string&e){return session_->vjp(m,d,o,e);}
int HP3PSControlDataSession::probe_columns(const std::vector<double>&m,int n,std::vector<std::vector<double>>&o,std::string&e){return session_->probe_columns(m,n,o,e);}
std::size_t HP3PSControlDataSession::full_forward_calls()const{return session_->full_forward_calls();}
std::size_t HP3PSControlDataSession::adjoint_calls()const{return session_->adjoint_calls();}
std::size_t HP3PSControlDataSession::jvp_calls()const{return session_->jvp_calls();}
HP3DataSession::~HP3DataSession()=default;
std::size_t HP3DataSession::full_forward_calls()const{return impl_->forwards;}
std::size_t HP3DataSession::adjoint_calls()const{return impl_->adjoints;}
std::size_t HP3DataSession::jvp_calls()const{return impl_->jvps;}
bool HP3DataSession::supports_selected_jvp(std::string& error) {
  error.clear();
  if (impl_->pin_library(error)) return false;
  if (impl_->selected_jv) return true;
  error = "HP3 forward library missing frequency-selected back-solve API";
  return false;
}
int HP3DataSession::evaluate(const std::vector<double>&m,bool with_gradient,double&phi,std::vector<double>&g,
    std::vector<double>&r,std::vector<Prediction>&p,std::string&error){
  error.clear();g.clear();r.clear();p.clear();
  try{
    if(impl_->ready && impl_->identity(error))return 1;
    if(!impl_->ready || m!=impl_->model){if(impl_->forward(m,error))return 1;}
    if(with_gradient && impl_->adjoint(error))return 1;
    phi=impl_->phi;r=impl_->residual;p=impl_->predictions;if(with_gradient)g=impl_->gradient;
    return 0;
  }catch(const std::exception& ex){error=ex.what();return 1;}
}

}  // namespace inv2d
