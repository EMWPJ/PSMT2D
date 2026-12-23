// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/rect_cell_quadrature.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/rect_cells.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace inv2d {
namespace {
using Real=long double;
struct Point { Real y,z; std::array<Real,3> b; };
using Polygon=std::vector<Point>;
[[noreturn]] void invalid(const char* reason){throw std::invalid_argument(reason);}
Real cross(const Point& a,const Point& b,const Point& c){return (b.y-a.y)*(c.z-a.z)-(b.z-a.z)*(c.y-a.y);}
// No geometric epsilon: a representable, positive-area sliver is material.
Polygon clip(const Polygon& input,int axis,Real edge,bool lower){
  Polygon out;if(input.empty())return out;
  auto coordinate=[&](const Point& p){return axis?p.z:p.y;};
  auto inside=[&](const Point& p){return lower?coordinate(p)>=edge:coordinate(p)<=edge;};
  Point a=input.back();bool ia=inside(a);
  for(const auto& b:input){const bool ib=inside(b);if(ia!=ib){Real t=(edge-coordinate(a))/(coordinate(b)-coordinate(a));Point p;
      p.y=a.y+t*(b.y-a.y);p.z=a.z+t*(b.z-a.z);for(int j=0;j<3;++j)p.b[j]=a.b[j]+t*(b.b[j]-a.b[j]);
      if(axis)p.z=edge;else p.y=edge;out.push_back(p);
    }if(ib)out.push_back(b);a=b;ia=ib;
  }return out;
}
Polygon rectangle(Polygon p,Real y0,Real y1,Real z0,Real z1){
  if(!(y1>y0&&z1>z0))return {};
  p=clip(p,0,y0,true);p=clip(p,0,y1,false);p=clip(p,1,z0,true);return clip(p,1,z1,false);
}
// Full precision 5-point Gauss-Legendre, mapped to [0,1]. Duffy's
// Jacobian adds one degree: degree-eight polynomials need degree-nine in u.
constexpr Real nodes[5]={-0.906179845938663992797626878299393L,-0.538469310105683091036314420700209L,0,
                         0.538469310105683091036314420700209L,0.906179845938663992797626878299393L};
constexpr Real gauss_w[5]={0.236926885056189087514264040719917L,0.478628670499366468041291514835638L,
                          0.568888888888888888888888888888889L,0.478628670499366468041291514835638L,
                          0.236926885056189087514264040719917L};
constexpr Real nodes3[3]={-0.774596669241483377035853079956480L,0,0.774596669241483377035853079956480L};
constexpr Real weights3[3]={0.555555555555555555555555555555556L,0.888888888888888888888888888888889L,0.555555555555555555555555555555556L};
void append(const Polygon& poly,int owner,Real parent_twice_area,int n,RectCellQuadrature& out,Real& covered){
  const Real* rule_nodes=n==3?nodes3:nodes;
  const Real* rule_weights=n==3?weights3:gauss_w;
  for(size_t t=1;t+1<poly.size();++t){const Point& a=poly[0];const Point& b=poly[t];const Point& c=poly[t+1];
    const Real ratio=std::abs(cross(a,b,c))/parent_twice_area;if(ratio==0)continue;
    if(!std::isfinite(ratio)||ratio<0)invalid("RectCellQuadrature: invalid subtriangle area");covered+=ratio;
    for(int i=0;i<n;++i)for(int j=0;j<n;++j){const Real u=(rule_nodes[i]+1)/2,v=(rule_nodes[j]+1)/2;
      const Real l[3]={(1-u)*(1-v),u,(1-u)*v};
      const double w=static_cast<double>(ratio*rule_weights[i]*rule_weights[j]*(1-u)/2);
      const double y=static_cast<double>(l[0]*a.y+l[1]*b.y+l[2]*c.y),z=static_cast<double>(l[0]*a.z+l[1]*b.z+l[2]*c.z);
      if(!(w>0)||!std::isfinite(w)||!std::isfinite(y)||!std::isfinite(z))invalid("RectCellQuadrature: nonrepresentable point or weight");
      for(int k=0;k<3;++k){double value=static_cast<double>(l[0]*a.b[k]+l[1]*b.b[k]+l[2]*c.b[k]);
        if(!std::isfinite(value)||value < -64*std::numeric_limits<double>::epsilon()||value>1+64*std::numeric_limits<double>::epsilon())invalid("RectCellQuadrature: invalid barycentric coordinate");out.bary.push_back(value);
      }
      out.weights.push_back(w);out.y.push_back(y);out.z.push_back(z);out.cell.push_back(owner);
    }
  }
}
}
RectCellQuadrature build_rect_cell_quadrature(const ForwardMesh& mesh,const RectCells& cells){
  return build_rect_cell_quadrature(mesh,cells,std::vector<int>(mesh.tri.size()/3,4));
}
RectCellQuadrature build_rect_cell_quadrature(const ForwardMesh& mesh,const RectCells& cells,
                                            const std::vector<int>& orders){
  cells.validate();
  if(mesh.y.size()!=mesh.z.size()||mesh.tri.size()%3||mesh.attr.size()!=mesh.tri.size()/3)
    invalid("RectCellQuadrature: inconsistent mesh arrays");
  if(orders.size()!=mesh.attr.size())invalid("RectCellQuadrature: order count differs from triangle count");
  for(int order:orders)if(order!=2&&order!=4)invalid("RectCellQuadrature: element order must be 2 or 4");
  for(size_t i=0;i<mesh.y.size();++i)if(!std::isfinite(mesh.y[i])||!std::isfinite(mesh.z[i]))invalid("RectCellQuadrature: nonfinite vertex");
  for(int v:mesh.tri)if(v<0||static_cast<size_t>(v)>=mesh.y.size())invalid("RectCellQuadrature: invalid triangle vertex");
  RectCellQuadrature out;out.offsets.reserve(mesh.attr.size()+1);out.offsets.push_back(0);
  const int ny=static_cast<int>(cells.y_edges.size()-1);
  for(size_t t=0;t<mesh.attr.size();++t){Polygon parent;for(int k=0;k<3;++k){const int v=mesh.tri[3*t+k];Point p{mesh.y[v],mesh.z[v],{{0,0,0}}};p.b[k]=1;parent.push_back(p);}
    const Real area=std::abs(cross(parent[0],parent[1],parent[2]));
    if(!(area>0)||!std::isfinite(area))invalid("RectCellQuadrature: degenerate triangle");
    Real covered=0;const int n=orders[t]==2?3:5;
    if(mesh.attr[t]<0)append(parent,-1,area,n,out,covered);
    else {
      Real ymin=parent[0].y,ymax=ymin,zmin=parent[0].z,zmax=zmin;
      for(const auto& p:parent){ymin=std::min(ymin,p.y);ymax=std::max(ymax,p.y);zmin=std::min(zmin,p.z);zmax=std::max(zmax,p.z);}
      const Real gy0=cells.y_edges.front(),gy1=cells.y_edges.back(),gz0=cells.z_edges.front(),gz1=cells.z_edges.back();
      auto add=[&](Real y0,Real y1,Real z0,Real z1,int owner){append(rectangle(parent,y0,y1,z0,z1),owner,area,n,out,covered);};
      // Disjoint exterior strips: left/right span all z; top/bottom only grid y.
      add(ymin,std::min(ymax,gy0),zmin,zmax,-1);add(std::max(ymin,gy1),ymax,zmin,zmax,-1);
      add(std::max(ymin,gy0),std::min(ymax,gy1),zmin,std::min(zmax,gz0),-1);
      add(std::max(ymin,gy0),std::min(ymax,gy1),std::max(zmin,gz1),zmax,-1);
      const auto& ys=cells.y_edges;const auto& zs=cells.z_edges;
      size_t iy=std::upper_bound(ys.begin(),ys.end(),ymin)-ys.begin();if(iy) --iy;
      size_t iz0=std::upper_bound(zs.begin(),zs.end(),zmin)-zs.begin();if(iz0)--iz0;
      for(;iy+1<ys.size()&&ys[iy]<ymax;++iy)for(size_t iz=iz0;iz+1<zs.size()&&zs[iz]<zmax;++iz)
        add(ys[iy],ys[iy+1],zs[iz],zs[iz+1],static_cast<int>(iz)*ny+static_cast<int>(iy));
    }
    // Long-double geometry, double serialization. Never repair missing area by
    // renormalizing: that would silently change an interface's physical measure.
    if(std::abs(covered-1)>4096*std::numeric_limits<double>::epsilon())invalid("RectCellQuadrature: triangle area coverage failed");
    out.offsets.push_back(static_cast<uint64_t>(out.total_points()));
  }
  return out;
}
}
