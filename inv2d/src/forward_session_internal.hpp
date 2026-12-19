// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

#include "inv2d/forward_internal.hpp"
#include "inv2d/hp3_interval.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace inv2d {

struct HP3DataSession::Impl {
  typedef int (*Info)(int*,int*,int*,int*);
  typedef int (*JT)(int,const double*,int,double*,int,double*,int);
  typedef int (*JV)(int,const double*,int,const double*,int,double*,int);
  typedef int (*SurveyJT)(const double*,int,int,double*,int,double*,int);
  typedef int (*SurveyJV)(const double*,int,const double*,int,double*,int,int);
  typedef void (*Close)();
  using BandJT=int(*)(const double*,int,int,const int*,int,double* const*,int,double* const*,int);
  using SelectedJV=int(*)(const double*,int,const double*,int,double*,int,int,const int*);

  ForwardMesh mesh;
  std::vector<Datum> data;
  std::vector<double> freqs, model, gradient, residual;
  ForwardRequest request;
  std::vector<Prediction> predictions;
  std::vector<int> observation_rows;
  fwd_internal::SigmaMap map;
  std::unique_ptr<RectCells> cells;
  std::unique_ptr<RectQ1> q1;
  std::unique_ptr<PSControlModel> ps;
  fwd_internal::PSControlCache ps_cache;
  std::vector<fwd_internal::Q1Stencil> q1quad, q1vert;
  std::vector<int> qcell, vcell;
  std::unique_ptr<RectCellQuadrature> cut_packet;
  std::vector<int> cut_orders;
  std::string cut_order_fingerprint;
  std::vector<double> qsigma, vsigma;
  struct CertificateSample { int patch=-1; double y=0.,z=0.; };
  std::vector<PSLocalPatch> certificate_patches;
  std::vector<CertificateSample> certificate_samples;
  std::vector<double> certificate_quad, certificate_station;
  std::vector<int> certificate_station_ids;
  bool certificate_material_ready=false;

  void* pin=nullptr;
  Info info=nullptr; JT jt=nullptr; JV jv=nullptr; Close close=nullptr;
  SurveyJT survey_jt=nullptr;
  BandJT band_jt=nullptr;
  std::vector<int> gradient_bands;
  std::vector<std::vector<double>> band_columns;
  SurveyJV survey_jv=nullptr;
  SelectedJV selected_jv=nullptr;
  std::size_t epoch=0, forwards=0, adjoints=0, jvps=0;
  int ns=0, nq=0, nv=0;
  bool ready=false, have_gradient=false;
  double phi=0;

  // Reusable scratch buffers to avoid per-call 8 MB mmap/munmap page-fault churn in JVP/VJP.
  std::vector<double> ws_jvp_dq, ws_jvp_dv, ws_jvp_raw, ws_jvp_md, ws_jvp_gy, ws_jvp_gz;
  std::vector<double> ws_adj_dq, ws_adj_dv, ws_adj_draw;

  Impl(ForwardMesh m, std::vector<Datum> d, std::vector<double> f, ForwardRequest r);
  ~Impl();
  std::array<hp3_interval::Real,9> certificate_weights(const CertificateSample& sample) const;
  int prepare_certificate_material(std::string& error);
  std::vector<Hp3Bounds> map_certificate_gradient(const std::vector<hp3_interval::Real>& quad,
                                                  const std::vector<hp3_interval::Real>& station) const;
  int identity(std::string& error) const;
  void environment(fwd_internal::EnvGuard& env) const;
  int pin_library(std::string& error);
  int datum_row(size_t d, int& index, int& slot, double& raw_scale, double& value, std::string& error) const;
  int index_observations(std::string& error);
  int forward(const std::vector<double>& full, std::string& error);
  int prepare_q1(std::string& error);
  int prepare_cells(std::string& error);
  int material_transpose(const std::vector<double>& dq, const std::vector<double>& dv,
                         std::vector<double>& out, std::string& error);
  bool valid_bands(const std::vector<int>& bands, std::string& error) const;
  int data_covector_draw(const std::vector<double>& weights, std::vector<double>& draw, std::string& error);
  int grouped_adjoint(const std::vector<double>& draw, const std::vector<int>& bands,
                      std::vector<std::vector<double>>& out, std::string& error);
  int raw_adjoint(const std::vector<double>& draw, std::vector<double>& out, std::string& error);
  int adjoint(std::string& error);
};

}  // namespace inv2d
