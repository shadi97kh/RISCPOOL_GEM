// Double precision, no fast math. One independent envelope/root query per thread.
#define MAXN 64
__device__ double tr(double q,double r){return r*q/(1.0-q+r*q);}
__device__ double g(double q,double x,double p,double r){return fabs(r-1)<.5 ? (p-x)*q+p*(r-1)*q*(1-q)/(1+(r-1)*q) : p*tr(q,r)-x*q;}
__device__ double env(const double*l,const double*u,const double*x,const double*p,int n,double al,double au,int t,int side,double r,double *qout,double *aout){
 bool maximum=side==0; double a=((r>=1)==maximum)?au:al; double z=a*(r-1);
 for(int i=0;i<n;i++){
  double ll=l[i],uu=u[i]; if(i==t){if(side==0)uu=ll;else ll=uu;}
  double gl=g(ll,x[i],p[i],r),gu=g(uu,x[i],p[i],r);double q=((maximum&&gu>gl)||(!maximum&&gu<gl))?uu:ll;
  if(r>0 && r!=1 && x[i]>0 && p[i]>0 && uu>ll){
   double v=log(p[i])+log(r)-log(x[i]);double dl=v-2*log1p((r-1)*ll),du=v-2*log1p((r-1)*uu);
   if(dl*du<0 && ((maximum&&r>1)||(!maximum&&r<1))){double qs=expm1(.5*v)/(r-1);q=fmin(uu,fmax(ll,qs));}
  }
  z+=g(q,x[i],p[i],r);if(qout)qout[i]=q;
 }
 if(aout)*aout=a;return z;
}
__device__ int root(const double*l,const double*u,const double*x,const double*p,int n,double al,double au,int t,int side,double*out,double*q){
 double lo=0,hi=1;double fl=env(l,u,x,p,n,al,au,t,side,lo,0,0),fh=env(l,u,x,p,n,al,au,t,side,hi,0,0);
 if(!(fl<0))return 2;
 for(int k=0;k<1024&&fh<0;k++){hi*=2;fh=env(l,u,x,p,n,al,au,t,side,hi,0,0);}
 if(!isfinite(hi)||!(fh>=0))return 2;
 for(int k=0;k<160;k++){double mid=lo+(hi-lo)*.5; if(mid==lo||mid==hi)break;double f=env(l,u,x,p,n,al,au,t,side,mid,0,0);if(f<0)lo=mid;else hi=mid;if(hi-lo<=2e-11*fmax(mid,1e-300)/8)break;}
 double mid=(lo+hi)*.5,a;double f=env(l,u,x,p,n,al,au,t,side,mid,q,&a);double scale=fmax(al,au);double sx=0,sp=0;for(int i=0;i<n;i++){sx+=x[i];sp+=p[i];}scale=fmax(scale,fmax(sx,sp));
 if(!isfinite(f)||fabs(f)/scale>1e-10||env(l,u,x,p,n,al,au,t,side,lo,0,0)>0||env(l,u,x,p,n,al,au,t,side,hi,0,0)<0)return 2;
 out[0]=side==0?fmax(0.,tr(l[t],lo)-1e-10):fmin(1.,tr(u[t],hi)+1e-10);out[1]=a;out[2]=lo;out[3]=hi;out[4]=fabs(f)/scale;return 0;
}
extern "C" __global__ void responses(const double *in,double*out,int batch,int n,int k){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=batch*k*2)return;int b=idx/(k*2),side=idx%2,j=(idx/2)%k;int stride=4*n+2+k;const double *v=in+b*stride;double *o=out+idx*(n+6);int t=(int)v[4*n+2+j];o[5]=root(v,v+n,v+2*n,v+3*n,n,v[4*n],v[4*n+1],t,side,o,o+6);
}
__device__ int calenv(const double*l,const double*u,const double*x,const double*p,int n,double a,int t,double*lo,double*hi){double v[5],q[MAXN];if(root(l,u,x,p,n,a,a,t,0,v,q))return 2;*lo=v[0];if(root(l,u,x,p,n,a,a,t,1,v,q))return 2;*hi=v[0];return 0;}
extern "C" __global__ void calibrate(const double*in,double*out,int batch,int n){
 int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=batch)return;const double*v=in+b*(4*n+5);const double*l=v,*u=v+n,*x=v+2*n,*p=v+3*n;double al=v[4*n],au=v[4*n+1],cl=v[4*n+3],cu=v[4*n+4];int t=(int)v[4*n+2];double*o=out+3*b;o[0]=al;o[1]=au;o[2]=0;bool noop=true;for(int i=0;i<n;i++)if(x[i]!=p[i])noop=false;
 if(noop){if(cu<l[t]||cl>u[t])o[2]=1;return;}
 double ll,lu,ul,uu;if(calenv(l,u,x,p,n,al,t,&ll,&lu)||calenv(l,u,x,p,n,au,t,&ul,&uu)){o[2]=2;return;}
 if(uu<cl||ll>cu){o[2]=1;return;}
 if(lu<cl){double a=log(al),b=log(au);for(int j=0;j<64&&b-a>1e-6;j++){double mid=(a+b)*.5,lo,hi;if(calenv(l,u,x,p,n,exp(mid),t,&lo,&hi)){o[2]=2;return;}if(hi>=cl)b=mid;else a=mid;}o[0]=exp(a);}
 if(ul>cu){double a=log(al),b=log(au);for(int j=0;j<64&&b-a>1e-6;j++){double mid=(a+b)*.5,lo,hi;if(calenv(l,u,x,p,n,exp(mid),t,&lo,&hi)){o[2]=2;return;}if(lo<=cu)a=mid;else b=mid;}o[1]=exp(b);}
 if(o[0]>o[1])o[2]=1;
}
