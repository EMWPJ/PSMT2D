// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/ps_control.hpp"
#include "inv2d/field.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
namespace inv2d {
namespace {
using P=std::array<double,2>;
void require(bool p,const char*s){if(!p)throw std::invalid_argument(s);}
long double cross(P a,P b){return (long double)a[0]*b[1]-(long double)a[1]*b[0];}
P sub(P a,P b){return {{a[0]-b[0],a[1]-b[1]}};}
P at(const Mesh&m,int i){return {{m.y[i],m.z[i]}};}
void finite_vector(const std::vector<double>&v,size_t n){require(v.size()==n,"PS control vector size");for(double x:v)require(std::isfinite(x),"PS control nonfinite vector");}
constexpr double containment_tolerance=1e-8; // Match legacy PS boundary-roundoff containment; never clip.
}
struct PSControlBasis::Data {
 Mesh mesh;
 std::vector<PSControlPatch> patches;
 std::vector<double> radii;
 struct Box{double lo[2],hi[2];};
 struct Node{Box box;int left=-1,right=-1,begin=0,end=0;};
 std::vector<Box> boxes;
 std::vector<Node> nodes;
 std::vector<int> order;
 explicit Data(const Mesh&input):mesh(input){
  const size_t n=mesh.y.size();require(n>0&&n<=size_t(std::numeric_limits<int>::max()/3),"PS control vertex count");finite_vector(mesh.y,n);finite_vector(mesh.z,n);require(!mesh.tri.empty()&&mesh.tri.size()%3==0&&mesh.tri.size()/3<=size_t(std::numeric_limits<int>::max()/6),"PS control triangles");
  const int nt=int(mesh.tri.size()/3);std::vector<P>center(nt);std::map<std::pair<int,int>,std::vector<int>>edges;std::set<std::array<int,3>>unique;std::vector<std::map<int,std::vector<int>>>links(n);
  boxes.resize(nt);for(int t=0;t<nt;++t){int ids[3];for(int k=0;k<3;++k){ids[k]=mesh.tri[3*t+k];require(ids[k]>=0&&size_t(ids[k])<n,"PS control triangle index");}require(ids[0]!=ids[1]&&ids[0]!=ids[2]&&ids[1]!=ids[2],"PS control repeated vertex");std::array<int,3>key={{ids[0],ids[1],ids[2]}};std::sort(key.begin(),key.end());require(unique.insert(key).second,"PS control duplicate triangle");P a=at(mesh,ids[0]),b=at(mesh,ids[1]),c=at(mesh,ids[2]);long double det=cross(sub(b,a),sub(c,a));require(det!=0&&std::isfinite(double(det)),"PS control degenerate triangle");
   // Match Field's exact addition order for its centroid, preserving source geometry.
   center[t]={{(a[0]+b[0]+c[0])/3,(a[1]+b[1]+c[1])/3}};require(std::isfinite(center[t][0])&&std::isfinite(center[t][1]),"PS control nonfinite centroid");
   for(int d=0;d<2;++d){boxes[t].lo[d]=std::min({a[d],b[d],c[d]});boxes[t].hi[d]=std::max({a[d],b[d],c[d]});}
   for(int k=0;k<3;++k){int i=ids[k],j=ids[(k+1)%3],l=ids[(k+2)%3];auto edge=std::minmax(i,j);edges[{edge.first,edge.second}].push_back(t);links[i][j].push_back(l);links[i][l].push_back(j);}
  }
  for(const auto&link:links){require(!link.empty(),"PS control orphan vertex");int ends=0;for(const auto&v:link){require(v.second.size()==1||v.second.size()==2,"PS control nonmanifold vertex");ends+=v.second.size()==1;}require(ends==0||ends==2,"PS control invalid vertex fan");std::set<int>seen;std::vector<int>todo(1,link.begin()->first);while(!todo.empty()){int v=todo.back();todo.pop_back();if(!seen.insert(v).second)continue;for(int w:link.at(v))todo.push_back(w);}require(seen.size()==link.size(),"PS control disconnected vertex fan");}
  for(const auto&e:edges){require(e.second.size()<=2,"PS control nonmanifold edge");if(e.second.size()==2){P a=at(mesh,e.first.first),b=at(mesh,e.first.second),g=center[e.second[0]],d=sub(center[e.second[1]],g),v=sub(b,a);long double det=cross(d,v);require(det!=0,"PS control degenerate centroid line");P off=sub(a,g);long double tt=cross(off,v)/det,ss=cross(off,d)/det;require(tt>0&&tt<1&&ss>0&&ss<1,"PS control centroid line misses edge; legacy fallback forbidden");// Replay Field's double solve too: a long-double success cannot license its fallback.
 double dd=d[0]*(-v[1])-(-v[0])*d[1];require(std::abs(dd)>0&&std::isfinite(dd),"PS control legacy centroid solve degenerate");double st=(d[0]*off[1]-d[1]*off[0])/dd,rt=((-v[1])*off[0]-(-v[0])*off[1])/dd;require(st>0&&st<1&&rt>0&&rt<1,"PS control legacy centroid solve fallback forbidden");}}
  std::vector<double>zero(n);Field source(mesh,zero,zero,zero);auto old=source.local_patches();require(old.size()==size_t(nt)*6,"PS control requires six nondegenerate microtriangles");radii.assign(n,0);
  for(const auto&p:old){require(p.parent>=0&&p.parent<nt&&p.area>0&&std::isfinite(p.area),"PS control invalid microtriangle");double det=p.ds[0]*p.dt[1]-p.ds[1]*p.dt[0];require(det!=0&&std::isfinite(det),"PS control microtriangle inverse");P a=p.origin,b={{a[0]+p.dt[1]/det,a[1]-p.dt[0]/det}},c={{a[0]-p.ds[1]/det,a[1]+p.ds[0]/det}};int i=-1;for(int k:p.id)if(mesh.y[k]==a[0]&&mesh.z[k]==a[1])i=k;require(i>=0,"PS control missing micro origin");for(P q:{b,c})radii[i]=std::max(radii[i],.5*std::hypot(q[0]-a[0],q[1]-a[1]));}
  for(double&r:radii){r=std::nextafter(r,std::numeric_limits<double>::infinity());require(r>0&&std::isfinite(r),"PS control invalid radius");}
  patches.reserve(old.size());const double uy[3]={1,-.5,-.5},uz[3]={0,std::sqrt(3.)/2,-std::sqrt(3.)/2};
  for(size_t t=0;t<old.size();++t){const auto&p=old[t];require(p.parent==int(t/6),"PS control patch ordering");PSControlPatch q;q.parent=p.parent;q.area=p.area;q.origin=p.origin;q.grad_s=p.ds;q.grad_t=p.dt;for(int k=0;k<3;++k){q.id[k]=p.id[k];require(q.id[k]==mesh.tri[3*q.parent+k],"PS control parent ordering");for(int j=0;j<3;++j)for(int d=0;d<6;++d){q.polynomial[d][3*k+j]=p.polynomial[d][k]/3+p.polynomial[d][3+2*k]*uy[j]/(3*radii[p.id[k]])+p.polynomial[d][4+2*k]*uz[j]/(3*radii[p.id[k]]);require(std::isfinite(q.polynomial[d][3*k+j]),"PS control nonfinite polynomial");}}patches.push_back(q);}
  order.resize(nt);std::iota(order.begin(),order.end(),0);nodes.reserve(size_t(nt)*2);build(0,nt);
 }
 int build(int begin,int end){Node node;node.begin=begin;node.end=end;node.box=boxes[order[begin]];for(int i=begin+1;i<end;++i)for(int d=0;d<2;++d){node.box.lo[d]=std::min(node.box.lo[d],boxes[order[i]].lo[d]);node.box.hi[d]=std::max(node.box.hi[d],boxes[order[i]].hi[d]);}int index=int(nodes.size());nodes.push_back(node);if(end-begin>8){int axis=node.box.hi[0]-node.box.lo[0]>=node.box.hi[1]-node.box.lo[1]?0:1;std::stable_sort(order.begin()+begin,order.begin()+end,[&](int i,int j){double a=boxes[i].lo[axis]/2+boxes[i].hi[axis]/2,b=boxes[j].lo[axis]/2+boxes[j].hi[axis]/2;return a<b||(a==b&&i<j);});int mid=begin+(end-begin)/2,left=build(begin,mid),right=build(mid,end);nodes[index].left=left;nodes[index].right=right;}return index;}
 bool parent_contains(int t,double y,double z)const {P a=at(mesh,mesh.tri[3*t]),b=at(mesh,mesh.tri[3*t+1]),c=at(mesh,mesh.tri[3*t+2]),v={{y-a[0],z-a[1]}};long double det=cross(sub(b,a),sub(c,a)),s=cross(v,sub(c,a))/det,u=cross(sub(b,a),v)/det;return s>=-containment_tolerance&&u>=-containment_tolerance&&s+u<=1+containment_tolerance;}
 bool in_box(const Box&b,double y,double z)const{double p[2]={y,z},width=(b.hi[0]-b.lo[0])+(b.hi[1]-b.lo[1]);for(int d=0;d<2;++d){double pad=containment_tolerance*width+64*std::numeric_limits<double>::epsilon()*std::max(std::abs(b.lo[d]),std::abs(b.hi[d]));if(p[d]<b.lo[d]-pad||p[d]>b.hi[d]+pad)return false;}return true;}
 int query(int i,double y,double z)const{const Node&node=nodes[i];if(!in_box(node.box,y,z))return -1;if(node.left<0){for(int j=node.begin;j<node.end;++j)if(parent_contains(order[j],y,z))return order[j];return -1;}int a=query(node.left,y,z);return a>=0?a:query(node.right,y,z);}
};
PSControlBasis::PSControlBasis(const Mesh&m):data_(std::make_shared<const Data>(m)){}
int PSControlBasis::vertex_count()const{return int(data_->mesh.y.size());}
int PSControlBasis::parameter_count()const{return 3*vertex_count();}
const Mesh&PSControlBasis::mesh()const{return data_->mesh;}
const std::vector<PSControlPatch>&PSControlBasis::patches()const{return data_->patches;}
const std::vector<double>&PSControlBasis::radii()const{return data_->radii;}
std::vector<double>PSControlBasis::lift(const std::vector<double>&m,const std::vector<double>&gy,const std::vector<double>&gz)const{size_t n=vertex_count();finite_vector(m,n);finite_vector(gy,n);finite_vector(gz,n);std::vector<double>c(3*n);for(size_t i=0;i<n;++i){double r=data_->radii[i],s=std::sqrt(3.)*r;c[3*i]=m[i]+2*r*gy[i];c[3*i+1]=m[i]-r*gy[i]+s*gz[i];c[3*i+2]=m[i]-r*gy[i]-s*gz[i];}finite_vector(c,3*n);return c;}
void PSControlBasis::hermite(const std::vector<double>&c,std::vector<double>&m,std::vector<double>&gy,std::vector<double>&gz)const{size_t n=vertex_count();finite_vector(c,3*n);std::vector<double>a(n),b(n),d(n);for(size_t i=0;i<n;++i){double r=data_->radii[i];a[i]=(c[3*i]+c[3*i+1]+c[3*i+2])/3;b[i]=(2*c[3*i]-c[3*i+1]-c[3*i+2])/(6*r);d[i]=(c[3*i+1]-c[3*i+2])/(2*std::sqrt(3.)*r);}finite_vector(a,n);finite_vector(b,n);finite_vector(d,n);m.swap(a);gy.swap(b);gz.swap(d);}
int PSControlBasis::locate(double y,double z,int hint)const{require(std::isfinite(y)&&std::isfinite(z),"PS control nonfinite point");if(hint>=0&&hint<int(data_->boxes.size())&&data_->parent_contains(hint,y,z))return hint;return data_->query(0,y,z);}
bool PSControlBasis::weights(int parent,double y,double z,std::array<double,9>&w,std::array<double,9>*dy,std::array<double,9>*dz)const{
 require(parent>=0&&parent<int(data_->boxes.size()),"PS control parent index");require(std::isfinite(y)&&std::isfinite(z),"PS control nonfinite point");
 for(int i=0;i<6;++i){const auto&p=data_->patches[6*parent+i];double a=y-p.origin[0],b=z-p.origin[1],s=a*p.grad_s[0]+b*p.grad_s[1],t=a*p.grad_t[0]+b*p.grad_t[1];if(s< -containment_tolerance||t< -containment_tolerance||s+t>1+containment_tolerance)continue;
  double mon[6]={1,s,t,s*s,s*t,t*t},ss[6]={0,1,0,2*s,t,0},tt[6]={0,0,1,0,s,2*t};std::array<double,9>v{},vy{},vz{};double sum=0,norm=0;for(int j=0;j<9;++j){double ds=0,dt=0;for(int d=0;d<6;++d){v[j]+=p.polynomial[d][j]*mon[d];ds+=p.polynomial[d][j]*ss[d];dt+=p.polynomial[d][j]*tt[d];}vy[j]=ds*p.grad_s[0]+dt*p.grad_t[0];vz[j]=ds*p.grad_s[1]+dt*p.grad_t[1];require(std::isfinite(v[j])&&std::isfinite(vy[j])&&std::isfinite(vz[j]),"PS control invalid point row");require(v[j]>=-8*containment_tolerance,"PS control negative point row");sum+=v[j];norm+=std::abs(v[j]);}require(std::abs(sum-1)<=256*std::numeric_limits<double>::epsilon()*(1+norm),"PS control point partition");w=v;if(dy)*dy=vy;if(dz)*dz=vz;return true;
 }return false;
}
}
