#define G_ARM 1
#include <math.h>
/* Stage 351B-R1. 342G Tag6C3 policy, capacity 924, exact mixed-state scan.
 * C kernels use caller-owned state & scratch; diagnostic shadow is optional and
 * never required by inference. No mutable model state held in this library. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#define N 924
#define TABLE 2079
#define CACHE 2088
#define LANES 384
static int enabled=0,active=0;
static uint64_t allocations=0,entries=0,frees=0;
void *__real_malloc(size_t);void *__real_calloc(size_t,size_t);void *__real_realloc(void*,size_t);void __real_free(void*);
void *__wrap_malloc(size_t n){if(active)allocations++;return __real_malloc(n);}
void *__wrap_calloc(size_t n,size_t s){if(active)allocations++;return __real_calloc(n,s);}
void *__wrap_realloc(void*p,size_t n){if(active)allocations++;return __real_realloc(p,n);}
void __wrap_free(void*p){if(active)frees++;__real_free(p);}
uint64_t pk_frees(void){return frees;}
static inline void begin(void){if(enabled){active++;entries++;}}
static inline void end(void){if(active)active--;}
void pk_guard(int en){enabled=en;active=0;}
void pk_reset(void){allocations=entries=frees=0;}
uint64_t pk_allocs(void){return allocations;}
uint64_t pk_calls(void){return entries;}
__attribute__((noinline)) void pk_positive(void){begin();void* (*volatile f)(size_t)=malloc;void *p=f(64);if(p){*(volatile char*)p=1;free(p);}end();}
#ifdef NEUTRAL_TEST
static const float conf[5][8]={{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f},
{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f},
{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f},
{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f},
{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f}};
#else
static const float conf[5][8]={{0x0.0p+0f,0x1.2da85c0000000p-1f,0x1.de1db80000000p-1f,0x1.2da85c0000000p+0f,0x1.5e36b60000000p+0f,0x1.85e30a0000000p+0f,0x1.a76e180000000p+0f,0x1.c47c8a0000000p+0f},
{0x0.0p+0f,0x1.62e4300000000p-1f,0x1.193ea80000000p+0f,0x1.62e4300000000p+0f,0x1.9c04200000000p+0f,0x1.cab0c00000000p+0f,0x1.f2272a0000000p+0f,0x1.0a2b240000000p+1f},
{0x0.0p+0f,0x1.9820040000000p-1f,0x1.436e740000000p+0f,0x1.9820040000000p+0f,0x1.d9d18a0000000p+0f,0x1.07bf3a0000000p+1f,0x1.1e701e0000000p+1f,0x1.3218020000000p+1f},
{0x0.0p+0f,0x1.cd5bd60000000p-1f,0x1.6d9e400000000p+0f,0x1.cd5bd60000000p+0f,0x1.0bcf7a0000000p+1f,0x1.2a26160000000p+1f,0x1.43cca80000000p+1f,0x1.5a04e20000000p+1f},
{0x0.0p+0f,0x1.0a2b240000000p-1f,0x1.a5ddfc0000000p-1f,0x1.0a2b240000000p+0f,0x1.3503180000000p+0f,0x1.5804900000000p+0f,0x1.759d600000000p+0f,0x1.8f40b60000000p+0f}};
#endif
static inline uint32_t mix(uint32_t x){x=(x^(x>>16))*0x45d9f3bu;x=(x^(x>>16))*0x45d9f3bu;return x^(x>>16);}
static inline uint32_t read3(const uint8_t*p){return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16);}
static inline void write3(uint8_t*p,uint32_t v){p[0]=(uint8_t)v;p[1]=(uint8_t)(v>>8);p[2]=(uint8_t)(v>>16);}
static unsigned enc17(unsigned w){return (w&1u)|((w>>2)<<1);}
static unsigned dec17(unsigned p,unsigned i){if(!p)return 0;unsigned low=((p^i)&1u)?((i+923u)%924u)&3u:i&3u;return (p&1u)|((p&~1u)<<1)|(low&2u);}
static uint32_t read18(const uint8_t*b,unsigned i){unsigned p=i*17/8,s=i*17%8;return dec17(((b[p]|((uint32_t)b[p+1]<<8)|((uint32_t)b[p+2]<<16))>>s)&131071u,i);}
static void write18(uint8_t*b,unsigned i,uint32_t v){unsigned p=i*17/8,s=i*17%8;uint32_t w=b[p]|((uint32_t)b[p+1]<<8)|((uint32_t)b[p+2]<<16);w=(w&~(131071u<<s))|(enc17(v)<<s);b[p]=w;b[p+1]=w>>8;b[p+2]=w>>16;}
uint32_t pk_read(const uint8_t*b,unsigned i){return read18(b,i);}
void pk_write(uint8_t*b,unsigned i,uint32_t v){write18(b,i,v);}
static int ck(const uint8_t*h,uint16_t*k){uint32_t v=0;int n=h[4];for(int j=0;j<n;j++){v|=(uint32_t)h[3-j]<<(8*j);k[j]=(uint16_t)mix(v^(0x9e3779b1u*(j+1)));}return n;}
static void nk(uint32_t q,uint16_t*k){k[0]=(uint16_t)mix((q&4095u)^0x452821e6u);k[1]=(uint16_t)mix((q>>12)^0x38d01377u);}
static unsigned addr(uint16_t k,int view,unsigned*tag){*tag=(k&63u)|((unsigned)view<<6);return k%N;}
/* Diagnostic metrics only: hits, aliases, probes, conflicts, correct positions. */
typedef struct {uint64_t hits,aliases,probes,conflicts,correct;} stats;
typedef struct {uint8_t id[4];float val[4],raw[4];int n;} sparse;
static int lookup(const uint8_t*b,const uint16_t*k,int n,int view,sparse*out,const int32_t*shadow,stats*m){int hits=0;for(int j=0;j<n;j++){unsigned tag,ix=addr(k[j],view,&tag);int32_t key=k[j]|(view<<16);for(int t=0;t<2;t++){unsigned p=(ix+t)%N;uint32_t v=read18(b,p),c=v>>15;if(m){m->probes++;m->conflicts+=c&&shadow[p]!=key;}if(c&&(v&127u)==tag){hits++;if(m){m->hits++;m->aliases+=shadow[p]!=key;}if(out){unsigned id=(v>>7)&255u;int a=0;while(a<out->n&&out->id[a]!=id)a++;if(a==out->n){out->id[a]=(uint8_t)id;out->val[a]=0;out->raw[a]=0;out->n++;}out->val[a]+=conf[view?4:j][c];out->raw[a]+=conf[1][c];}break;}}}return hits;}
__attribute__((noinline)) static void admit(uint8_t*b,const uint16_t*k,int n,int view,uint8_t target,int miss,int32_t*shadow){if(view&&!miss)return;for(int j=0;j<n;j++){unsigned tag,ix=addr(k[j],view,&tag);unsigned p[2]={ix,(ix+1)%N};uint32_t v[2]={read18(b,p[0]),read18(b,p[1])};unsigned c[2]={v[0]>>15,v[1]>>15};int match0=c[0]&&(v[0]&127u)==tag,match1=c[1]&&(v[1]&127u)==tag;int q=match0?0:match1?1:(c[0]<=c[1]?0:1);unsigned count=c[q];uint32_t w=v[q];if(view&&count>=2)continue;if((match0||match1)&&((w>>7)&255u)==target)w=(w&0x7fffu)|((count<7?count+1:7)<<15);else if(count<=1){w=tag|((uint32_t)target<<7)|(1u<<15);if(shadow)shadow[p[q]]=k[j]|(view<<16);}else w=(w&0x7fffu)|((count-1)<<15);write18(b,p[q],w);}}
__attribute__((noinline,optimize("Os"))) static int admit_static(uint8_t*b,const uint16_t*k,int n,uint8_t target,int32_t*shadow){
 int miss=1,saved=0;unsigned pos[4];uint32_t orig[4];
 for(int j=0;j<n;j++){unsigned tag,ix=addr(k[j],0,&tag);unsigned p[2]={ix,(ix+1)%N};uint32_t v[2]={read18(b,p[0]),read18(b,p[1])};unsigned c[2]={v[0]>>15,v[1]>>15};int m0=c[0]&&(v[0]&127u)==tag,m1=c[1]&&(v[1]&127u)==tag;int q=m0?0:m1?1:(c[0]<=c[1]?0:1);unsigned count=c[q];uint32_t w=v[q];
 if(miss){uint32_t v0=v[0],v1=v[1];for(int a=0;a<saved;a++){if(pos[a]==p[0])v0=orig[a];if(pos[a]==p[1])v1=orig[a];}miss=!(((v0>>15)&&(v0&127u)==tag)||((v1>>15)&&(v1&127u)==tag));if(miss){int a=0;while(a<saved&&pos[a]!=p[q])a++;if(a==saved){pos[saved]=p[q];orig[saved++]=v[q];}}}
 if((m0||m1)&&((w>>7)&255u)==target)w=(w&0x7fffu)|((count<7?count+1:7)<<15);else if(count<=1){w=tag|((uint32_t)target<<7)|(1u<<15);if(shadow)shadow[p[q]]=k[j];}else w=(w&0x7fffu)|((count-1)<<15);write18(b,p[q],w);
 }return miss;
}

/* Inherited NumPy float32 pairwise signature reduction. */
static inline uint16_t band(const float*x,const float*q){uint16_t bits=0;for(int k=0;k<16;k++){const float*w=q+48*k;float a[8];for(int j=0;j<8;j++)a[j]=x[j]*w[j];for(int i=8;i<48;i+=8)for(int j=0;j<8;j++)a[j]+=x[i+j]*w[i+j];float sum=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));if(sum>=0.0f)bits|=(uint16_t)(1u<<k);}return bits;}
static inline __m512 exp16(__m512 x);
static inline double lse393h(const float *x){
 __m512 m=_mm512_loadu_ps(x); for(int k=16;k<128;k+=16)m=_mm512_max_ps(m,_mm512_loadu_ps(x+k));
 float mx=_mm512_reduce_max_ps(m); __m512 mv=_mm512_set1_ps(mx),s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
 for(int k=0;k<128;k+=64){s0=_mm512_add_ps(s0,exp16(_mm512_sub_ps(_mm512_loadu_ps(x+k),mv)));s1=_mm512_add_ps(s1,exp16(_mm512_sub_ps(_mm512_loadu_ps(x+k+16),mv)));s2=_mm512_add_ps(s2,exp16(_mm512_sub_ps(_mm512_loadu_ps(x+k+32),mv)));s3=_mm512_add_ps(s3,exp16(_mm512_sub_ps(_mm512_loadu_ps(x+k+48),mv)));}
 float sum=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0,s1),_mm512_add_ps(s2,s3)));
 return (double)mx+log((double)sum);
}
static inline void mass393g(float*z,const float*base){
 double c=lse393h(base)-lse393h(z);
 for(int k=0;k<128;k++)z[k]=(float)((double)z[k]+c);
}
typedef struct {float delta[256]; uint32_t armed, fired, slots;} trace396e;
/* 396F: degree-five near-minimax approximation on [-ln2/2, ln2/2]. */
static inline __attribute__((always_inline)) __m512 exp396f(__m512 x){
 __m512 n=_mm512_roundscale_ps(_mm512_mul_ps(x,_mm512_set1_ps(1.4426950408889634f)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
 __m512 r=_mm512_sub_ps(_mm512_sub_ps(x,_mm512_mul_ps(n,_mm512_set1_ps(0.693145751953125f))),_mm512_mul_ps(n,_mm512_set1_ps(1.428606765330187e-6f)));
 __m512 p=_mm512_set1_ps(0.00836915f);
 p=_mm512_add_ps(_mm512_mul_ps(p,r),_mm512_set1_ps(0.04191751f));
 p=_mm512_add_ps(_mm512_mul_ps(p,r),_mm512_set1_ps(0.16666505f));
 p=_mm512_add_ps(_mm512_mul_ps(p,r),_mm512_set1_ps(0.49998869f));
 p=_mm512_add_ps(_mm512_mul_ps(p,r),_mm512_set1_ps(1.00000001f));
 p=_mm512_add_ps(_mm512_mul_ps(p,r),_mm512_set1_ps(1.00000008f));
 return _mm512_maskz_scalef_ps(_mm512_cmp_ps_mask(x,_mm512_set1_ps(-104.f),_CMP_GE_OQ),p,n);
}
void exp396f_probe(const float*x,float*y,int n){for(int i=0;i<n;i+=16)_mm512_storeu_ps(y+i,exp396f(_mm512_loadu_ps(x+i)));}
static __attribute__((noinline,cold)) void bucket396e(uint8_t*state,unsigned x,unsigned y,float*z,int arm,int ref,trace396e*tr){if(x<128)return;float b[4],real[256];memcpy(b,state,16);memcpy(real,z,1024);unsigned fire=0;for(unsigned k=128;k<256;k++){unsigned j=(k-128)>>5;float d=b[arm==4?(j+1)&3:j];real[k]+=b[j];z[k]+=d;if(tr)tr->delta[k]=d;fire|=d!=0.f;}
 __m512 m=_mm512_loadu_ps(real);for(int k=16;k<256;k+=16)m=_mm512_max_ps(m,_mm512_loadu_ps(real+k));__m512 mx=_mm512_set1_ps(_mm512_reduce_max_ps(m));
 __m512 sum=_mm512_setzero_ps(),g0=sum,g1=sum,g2=sum,g3=sum;
 for(int k=0;k<128;k+=16)sum=_mm512_add_ps(sum,exp396f(_mm512_sub_ps(_mm512_loadu_ps(real+k),mx)));
 #define MASS(K) exp396f(_mm512_sub_ps(_mm512_loadu_ps(real+(K)),mx))
 g0=_mm512_add_ps(MASS(128),MASS(144));g1=_mm512_add_ps(MASS(160),MASS(176));g2=_mm512_add_ps(MASS(192),MASS(208));g3=_mm512_add_ps(MASS(224),MASS(240));
 #undef MASS
 sum=_mm512_add_ps(sum,_mm512_add_ps(_mm512_add_ps(g0,g1),_mm512_add_ps(g2,g3)));
 float den=_mm512_reduce_add_ps(sum),gr[4]={_mm512_reduce_add_ps(g0),_mm512_reduce_add_ps(g1),_mm512_reduce_add_ps(g2),_mm512_reduce_add_ps(g3)};float norm=0;for(int j=0;j<4;j++){gr[j]/=den;if(y>=128&&((y-128)>>5)==(unsigned)j)gr[j]-=1.f;norm+=gr[j]*gr[j];}float scale=fminf(1.f,1.f/fmaxf(sqrtf(norm),1e-20f));for(int j=0;j<4;j++){float v=(1.f-.20f*.005f)*b[j]-.20f*(gr[j]*scale);b[j]=fminf(8.f,fmaxf(-8.f,v));}memcpy(state,b,16);if(tr){tr->armed=1;tr->fired=fire;}}

static inline int16_t qstep(int16_t q,float retain,float delta,int limit){float v=roundf(retain*(float)q)+roundf(4096.f*delta);return (int16_t)fmaxf(-limit,fminf(limit,v));}
static inline void mass_h(const float *z,float *p,float *peak){
 __m512 m=_mm512_loadu_ps(z);for(int k=16;k<256;k+=16)m=_mm512_max_ps(m,_mm512_loadu_ps(z+k));__m512 mx=_mm512_set1_ps(_mm512_reduce_max_ps(m));
 __m512 sum=_mm512_setzero_ps(),g0=sum,g1=sum,g2=sum,g3=sum;
 for(int k=0;k<128;k+=16)sum=_mm512_add_ps(sum,exp396f(_mm512_sub_ps(_mm512_loadu_ps(z+k),mx)));
 #define MH(K) exp396f(_mm512_sub_ps(_mm512_loadu_ps(z+(K)),mx))
 g0=_mm512_add_ps(MH(128),MH(144));g1=_mm512_add_ps(MH(160),MH(176));g2=_mm512_add_ps(MH(192),MH(208));g3=_mm512_add_ps(MH(224),MH(240));
 #undef MH
 sum=_mm512_add_ps(sum,_mm512_add_ps(_mm512_add_ps(g0,g1),_mm512_add_ps(g2,g3)));
 float den=_mm512_reduce_add_ps(sum);p[0]=_mm512_reduce_add_ps(g0)/den;p[1]=_mm512_reduce_add_ps(g1)/den;p[2]=_mm512_reduce_add_ps(g2)/den;p[3]=_mm512_reduce_add_ps(g3)/den;if(peak)*peak=1.f/den;
}



/* 24-byte packed adaptation; exact row sum in integer units. */
#if M_ARM == 1
#define C_SCALE 4096.f
#define C_LIMIT 32767
#define ASCII_OFF 8
#define T_OFF 16
#define T_COLS 2
#else
#define C_SCALE 64.f
#define C_LIMIT 127
#define ASCII_OFF 4
#define T_OFF 8
#define T_COLS 4
#endif
static inline unsigned cb4(unsigned x){return (x-128u)>>5;}
static inline int clipi(int x,int lim){return x>lim?lim:(x< -lim?-lim:x);}
static inline int qdelta(int q,float retention,float delta,float scale,int lim){return clipi((int)roundf(retention*(float)q)+(int)roundf(scale*delta),lim);}
static inline unsigned tc(unsigned j){return T_COLS==2?j>>1:j;}
static void compact_base(uint8_t *state,unsigned x,unsigned y,float *z){
#if M_ARM == 1
 int16_t c[4],r[2];memcpy(c,state,8);memcpy(r,state+12,4);
#else
 int8_t c[4];memcpy(c,state,4);
#endif
 if(x<128){
#if M_ARM == 1
  for(int k=0;k<2;k++)r[k]=qstep(r[k],.990f,0,16384);memcpy(state+12,r,4);
#endif
  return;
 }
 float real[256],p[4],gr[4],b[4];memcpy(real,z,1024);
 for(int j=0;j<4;j++)b[j]=c[j]/C_SCALE;
 for(unsigned k=128;k<256;k++)real[k]+=b[cb4(k)];
 mass_h(real,p,NULL);float norm=0.f;for(int j=0;j<4;j++){gr[j]=p[j]-(y>=128&&cb4(y)==(unsigned)j?1.f:0.f);norm+=gr[j]*gr[j];}
 float scale=fminf(1.f,1.f/fmaxf(sqrtf(norm),1e-20f));for(int j=0;j<4;j++)c[j]=qdelta(c[j],.999f,-.20f*(gr[j]*scale),C_SCALE,C_LIMIT);
#if M_ARM == 1
 memcpy(state,c,8);float sign=x>=192?1.f:-1.f;float delta[4]={sign*(r[0]/4096.f),sign*(r[1]/4096.f),0.f,0.f};
 for(unsigned k=128;k<256;k++)real[k]=z[k]+(b[cb4(k)]+delta[cb4(k)]);
 mass_h(real,p,NULL);for(int k=0;k<2;k++){float gr=sign*((y>=128&&cb4(y)==(unsigned)k?1.f:0.f)-p[k]);r[k]=qstep(r[k],.990f,.10f*gr,16384);}memcpy(state+12,r,4);
#else
 memcpy(state,c,4);
#endif
 memcpy(z+128,real+128,512);
}
static void transition_m(uint8_t *state,unsigned x,unsigned y,float*z,int variant){
 if(x<128)return;unsigned row=cb4(x);int8_t *t=(int8_t*)(state+T_OFF);float real[256],p[4],gr[T_COLS];memcpy(real,z,1024);
 /* variant 2 is the compact reference; 3 explicitly forces zero. */
 if(variant==2)return;
 unsigned shown=variant==1?((row+1)&3u):row;
 for(unsigned k=128;k<256;k++){unsigned j=tc(cb4(k));float a=variant==3?0.f:t[row*T_COLS+j]/128.f;float b=variant==3?0.f:t[shown*T_COLS+j]/128.f;real[k]+=a;z[k]+=b;}
 if(variant==3)return;
 mass_h(real,p,NULL);float avg=0.f;int q[T_COLS],sum=0;
 for(unsigned j=0;j<T_COLS;j++){float prob=T_COLS==2?p[2*j]+p[2*j+1]:p[j];gr[j]=(y>=128&&tc(cb4(y))==j?1.f:0.f)-prob;avg+=gr[j];}avg/=T_COLS;
 for(unsigned j=0;j<T_COLS;j++){q[j]=qdelta(t[row*T_COLS+j],.990f,.10f*(gr[j]-avg),128.f,127);sum+=q[j];}
 /* Symmetric saturation and deterministic correction guarantee exact zero row sum. */
 while(sum){for(unsigned j=0;j<T_COLS&&sum;j++){int d=sum>0?-1:1;if(q[j]+d>=-127&&q[j]+d<=127){q[j]+=d;sum+=d;}}}
 for(unsigned j=0;j<T_COLS;j++)t[row*T_COLS+j]=(int8_t)q[j];
}
static void role_k(uint8_t *state,unsigned x,unsigned y,float*z,int variant){compact_base(state,x,y,z);transition_m(state,x,y,z,variant);}
void transition_m_probe(uint8_t *s,unsigned x,unsigned y,float *z,int variant){transition_m(s,x,y,z,variant);}

static void step_cache(uint8_t*b,uint8_t byte,const uint16_t*sig,float*z,float gc,float gs,int32_t*shadow,stats*m,int target,uint8_t*bucket,int variant){uint8_t*h=b+TABLE;uint16_t a[4],n[2];int ac=ck(h,a),nc=h[4]?2:0;uint32_t q=(uint32_t)h[5]|((uint32_t)h[6]<<8)|((uint32_t)h[7]<<16);nk(q,n);int miss=admit_static(b,a,ac,byte,shadow);admit(b,n,nc,1,byte,miss,shadow);h[0]=h[1];h[1]=h[2];h[2]=h[3];h[3]=byte;if(h[4]<4)h[4]++;q=((sig[0]^(sig[0]>>12))&4095u)|(((sig[1]^(sig[1]>>12))&4095u)<<12);h[5]=(uint8_t)q;h[6]=(uint8_t)(q>>8);h[7]=(uint8_t)(q>>16);ac=ck(h,a);nk(q,n);sparse sp;sp.n=0;int hits=lookup(b,a,ac,0,&sp,shadow,m);float g=gc;if(!hits){lookup(b,n,2,1,&sp,shadow,m);g=gs;}int correct=0,changed=0;float adjusted[128];memcpy(adjusted,z,sizeof adjusted);
 for(int i=0;i<sp.n;i++){unsigned id=sp.id[i];if(id<128){adjusted[id]+=sp.val[i]*g;z[id]+=sp.raw[i]*g;changed|=adjusted[id]!=z[id];}else z[id]+=sp.raw[i]*g;correct|=id==target;}
 if(changed)mass393g(adjusted,z);
 /* Keep the exact original 396F update on its baseline logits. The ASCII
    mass is preserved mathematically; applying the correction last also
    avoids accumulated finite-precision drift in the bucket state. */
 /* unified FP32 adaptive tail applied after cache */
 if(changed)memcpy(z,adjusted,sizeof adjusted);
 if(m)m->correct+=correct;}
void pk_apply(uint8_t*buf,const int64_t*ids,const float*x,const float*q,float*logits,int batch,int length,float gc,float gs,int32_t*shadow,stats*m,const int64_t*targets,uint16_t*sigs){begin();for(int i=0;i<batch;i++)for(int t=0;t<length;t++){int j=i*length+t;uint16_t sig[2]={band(x+48*j,q),band(x+48*j,q+768)};if(sigs){sigs[2*j]=sig[0];sigs[2*j+1]=sig[1];}step_cache(buf+i*CACHE,(uint8_t)ids[j],sig,logits+256*j,gc,gs,shadow?shadow+i*N:NULL,m,targets?(int)targets[j]:-1,NULL,2);}end();}
void pk_prepare(const uint8_t*buf,const int64_t*ids,const float*emb,float*w,int batch,int length){begin();for(int i=0;i<batch;i++){const uint8_t*h=buf+i*CACHE+TABLE;int n=h[4]<3?h[4]:3;for(int t=0;t<length;t++)for(int d=0;d<48;d++){float*p=w+((i*length+t)*48+d)*4;for(int j=0;j<4;j++){int at=t+j-3;p[j]=at>=0?emb[ids[i*length+at]*48+d]:(at>=-n?emb[h[4+at]*48+d]:0.0f);}}}end();}
/* The torch sum over key axis has four lane accumulators, then sequential fold.
 * This preserves the FP32 arithmetic before rounding at every upper step. */
static inline __m256 reduce8(const __m256*s,const float*k){__m256 p[8];for(int j=0;j<8;j++)p[j]=_mm256_mul_ps(s[j],_mm256_set1_ps(k[j]));return _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p[0],p[4]),_mm256_add_ps(p[1],p[5])),_mm256_add_ps(p[2],p[6])),_mm256_add_ps(p[3],p[7]));}
void pk_scan(void*state,const float*q,const float*k,const float*v,const float*a,const float*beta,float*y,int batch,int length,int half){begin();for(int i=0;i<batch;i++)for(int h=0;h<6;h++){__m256 s[8];for(int j=0;j<8;j++){size_t p=i*LANES+h*64+j*8;s[j]=half?_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)((uint16_t*)state+p))):_mm256_loadu_ps((float*)state+p);}for(int t=0;t<length;t++){size_t g=(i*length+t)*6+h,p=g*8;__m256 err=_mm256_mul_ps(_mm256_set1_ps(beta[g]),_mm256_sub_ps(_mm256_loadu_ps(v+p),reduce8(s,k+p)));__m256 aa=_mm256_set1_ps(a[g]);for(int j=0;j<8;j++){s[j]=_mm256_add_ps(_mm256_mul_ps(aa,s[j]),_mm256_mul_ps(_mm256_set1_ps(k[p+j]),err));if(half)s[j]=_mm256_cvtph_ps(_mm256_cvtps_ph(s[j],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}_mm256_storeu_ps(y+p,reduce8(s,q+p));}for(int j=0;j<8;j++){size_t p=i*LANES+h*64+j*8;if(half)_mm_storeu_si128((__m128i*)((uint16_t*)state+p),_mm256_cvtps_ph(s[j],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));else _mm256_storeu_ps((float*)state+p,s[j]);}}end();}

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <fenv.h>
#include <immintrin.h>
static inline void watch(int v){if(v)begin();else end();}
typedef struct {int8_t b[4][256]; _Float16 s[4];} I8;
typedef struct {_Float16 b[4][256];} F16;
_Static_assert(sizeof(I8)==1032,"I8 state");
_Static_assert(sizeof(F16)==2048,"F16 state");
size_t ttt_size(int mode){return mode==8?sizeof(I8):mode==16?sizeof(F16):0;}
void ttt_init(void *p,int mode){memset(p,0,ttt_size(mode));if(mode==8)for(int k=0;k<4;k++)((I8*)p)->s[k]=1;}
int ttt_bank(int b,int first){if(first||b<=32)return 1;if((b>=65&&b<=90)||(b>=97&&b<=122))return 0;return b<128?2:3;}
/* NumPy's contiguous float32 pairwise sum reduction, 128-element leaf. */
static float psum(const float *x,int n){if(n<=128){float a[8];for(int j=0;j<8;j++)a[j]=x[j];for(int i=8;i<n;i+=8)for(int j=0;j<8;j++)a[j]+=x[i+j];return ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));}return psum(x,n/2)+psum(x+n/2,n/2);}
static void active_bank(const void *s,int mode,int k,float *b){if(mode==8){const I8*p=s;float scale=p->s[k];for(int i=0;i<256;i++)b[i]=p->b[k][i]*scale;}else{const F16*p=s;for(int i=0;i<256;i++)b[i]=p->b[k][i];}}
static void store(void *s,int mode,int k,const float *b,const float *d){float n[256];for(int i=0;i<256;i++)n[i]=b[i]+d[i];if(mode==8){I8*p=s;float max=0;for(int i=0;i<256;i++)if(fabsf(n[i])>max)max=fabsf(n[i]);p->s[k]=(_Float16)fmaxf(max/127.f,0x1p-24f);float scale=p->s[k];for(int i=0;i<256;i++){float q=nearbyintf(n[i]/scale);p->b[k][i]=(int8_t)fmaxf(-127.f,fminf(127.f,q));}}else{F16*p=s;for(int i=0;i<256;i++)p->b[k][i]=(_Float16)n[i];}}
static void delta(const float *y,const float *b,int target,float *d){float p[256],sq[256],max=y[0];for(int i=1;i<256;i++)if(y[i]>max)max=y[i];for(int i=0;i<256;i++)p[i]=expf(y[i]-max);float sum=psum(p,256);for(int i=0;i<256;i++)p[i]/=sum;p[target]-=1.f;for(int i=0;i<256;i++)sq[i]=p[i]*p[i];float clip=fminf(1.f,1.f/fmaxf(sqrtf(psum(sq,256)),1e-20f));for(int i=0;i<256;i++){float grad=p[i]*clip;d[i]=(-.005f*b[i])-(.20f*grad);}}

/* Vector exp on non-positive softmax arguments. Double-precision range
   reduction and degree-11 Taylor on [-ln2/2,ln2/2]; round once to FP32.
   Explicit no reciprocal replacement for reference normalization or scale. */
static inline __m512d exp8d(__m512d x){
    __m512d q=_mm512_roundscale_pd(_mm512_mul_pd(x,_mm512_set1_pd(1.4426950408889634074)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    __m512d r=_mm512_sub_pd(x,_mm512_mul_pd(q,_mm512_set1_pd(0.69314718055994530942)));
    __m512d p=_mm512_set1_pd(1.0/39916800.0);
#define COEF(c) p=_mm512_add_pd(_mm512_mul_pd(p,r),_mm512_set1_pd(c))
    COEF(1.0/3628800.0); COEF(1.0/362880.0); COEF(1.0/40320.0); COEF(1.0/5040.0); COEF(1.0/720.0); COEF(1.0/120.0); COEF(1.0/24.0); COEF(1.0/6.0); COEF(0.5); COEF(1.0); COEF(1.0);
#undef COEF
    return _mm512_scalef_pd(p,q);
}
static inline __m512 exp16(__m512 x){
    __m256 lo=_mm512_cvtpd_ps(exp8d(_mm512_cvtps_pd(_mm512_castps512_ps256(x))));
    __m256 hi=_mm512_cvtpd_ps(exp8d(_mm512_cvtps_pd(_mm512_extractf32x8_ps(x,1))));
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo),hi,1);
}
void ttt_exp16(const float*x,float*y){_mm512_storeu_ps(y,exp16(_mm512_loadu_ps(x)));}
static inline __m512 loadbank(const void*s,int mode,int k,int i){
    if(mode==8){const I8*p=s;return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(p->b[k]+i)))),_mm512_set1_ps((float)p->s[k]));}
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(((const F16*)s)->b[k]+i)));
}
static void predict(const void*s,int mode,int k,const float*z,float*y){
    for(int i=0;i<256;i+=16)_mm512_storeu_ps(y+i,_mm512_add_ps(_mm512_loadu_ps(z+i),loadbank(s,mode,k,i)));
}
/* Preserve NumPy pairwise summation order (8 lanes per 128-element leaf).
   Reassociation of gradient L2 or reciprocal scale changes FP16/INT8 states. */
static inline __m256 addpair(__m256 a,__m512 v){return _mm256_add_ps(_mm256_add_ps(a,_mm512_castps512_ps256(v)),_mm512_extractf32x8_ps(v,1));}
static inline __m256 startpair(__m512 v){return _mm256_add_ps(_mm512_castps512_ps256(v),_mm512_extractf32x8_ps(v,1));}
static inline float sum8(__m256 a){float t[8];_mm256_storeu_ps(t,a);return ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));}
static void observe(void*s,int mode,int k,const float*y,int t){
    __m512 mx=_mm512_loadu_ps(y);
    for(int i=1;i<16;i++)mx=_mm512_max_ps(mx,_mm512_loadu_ps(y+16*i));
    __m512 m=_mm512_set1_ps(_mm512_reduce_max_ps(mx));
    __m256 a0,a1;
    __m512 p0=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+0),m));
    a0=startpair(p0);
    __m512 p1=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+16),m));
    a0=addpair(a0,p1);
    __m512 p2=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+32),m));
    a0=addpair(a0,p2);
    __m512 p3=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+48),m));
    a0=addpair(a0,p3);
    __m512 p4=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+64),m));
    a0=addpair(a0,p4);
    __m512 p5=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+80),m));
    a0=addpair(a0,p5);
    __m512 p6=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+96),m));
    a0=addpair(a0,p6);
    __m512 p7=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+112),m));
    a0=addpair(a0,p7);
    __m512 p8=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+128),m));
    a1=startpair(p8);
    __m512 p9=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+144),m));
    a1=addpair(a1,p9);
    __m512 p10=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+160),m));
    a1=addpair(a1,p10);
    __m512 p11=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+176),m));
    a1=addpair(a1,p11);
    __m512 p12=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+192),m));
    a1=addpair(a1,p12);
    __m512 p13=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+208),m));
    a1=addpair(a1,p13);
    __m512 p14=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+224),m));
    a1=addpair(a1,p14);
    __m512 p15=exp16(_mm512_sub_ps(_mm512_loadu_ps(y+240),m));
    a1=addpair(a1,p15);
    __m512 sum=_mm512_set1_ps(sum8(a0)+sum8(a1));
    const unsigned mask=1u<<(t%16); const int block=t/16;
    p0=_mm512_div_ps(p0,sum); p0=_mm512_mask_sub_ps(p0,(__mmask16)(block==0?mask:0),p0,_mm512_set1_ps(1.f));
    a0=startpair(_mm512_mul_ps(p0,p0));
    p1=_mm512_div_ps(p1,sum); p1=_mm512_mask_sub_ps(p1,(__mmask16)(block==1?mask:0),p1,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p1,p1));
    p2=_mm512_div_ps(p2,sum); p2=_mm512_mask_sub_ps(p2,(__mmask16)(block==2?mask:0),p2,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p2,p2));
    p3=_mm512_div_ps(p3,sum); p3=_mm512_mask_sub_ps(p3,(__mmask16)(block==3?mask:0),p3,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p3,p3));
    p4=_mm512_div_ps(p4,sum); p4=_mm512_mask_sub_ps(p4,(__mmask16)(block==4?mask:0),p4,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p4,p4));
    p5=_mm512_div_ps(p5,sum); p5=_mm512_mask_sub_ps(p5,(__mmask16)(block==5?mask:0),p5,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p5,p5));
    p6=_mm512_div_ps(p6,sum); p6=_mm512_mask_sub_ps(p6,(__mmask16)(block==6?mask:0),p6,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p6,p6));
    p7=_mm512_div_ps(p7,sum); p7=_mm512_mask_sub_ps(p7,(__mmask16)(block==7?mask:0),p7,_mm512_set1_ps(1.f));
    a0=addpair(a0,_mm512_mul_ps(p7,p7));
    p8=_mm512_div_ps(p8,sum); p8=_mm512_mask_sub_ps(p8,(__mmask16)(block==8?mask:0),p8,_mm512_set1_ps(1.f));
    a1=startpair(_mm512_mul_ps(p8,p8));
    p9=_mm512_div_ps(p9,sum); p9=_mm512_mask_sub_ps(p9,(__mmask16)(block==9?mask:0),p9,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p9,p9));
    p10=_mm512_div_ps(p10,sum); p10=_mm512_mask_sub_ps(p10,(__mmask16)(block==10?mask:0),p10,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p10,p10));
    p11=_mm512_div_ps(p11,sum); p11=_mm512_mask_sub_ps(p11,(__mmask16)(block==11?mask:0),p11,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p11,p11));
    p12=_mm512_div_ps(p12,sum); p12=_mm512_mask_sub_ps(p12,(__mmask16)(block==12?mask:0),p12,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p12,p12));
    p13=_mm512_div_ps(p13,sum); p13=_mm512_mask_sub_ps(p13,(__mmask16)(block==13?mask:0),p13,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p13,p13));
    p14=_mm512_div_ps(p14,sum); p14=_mm512_mask_sub_ps(p14,(__mmask16)(block==14?mask:0),p14,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p14,p14));
    p15=_mm512_div_ps(p15,sum); p15=_mm512_mask_sub_ps(p15,(__mmask16)(block==15?mask:0),p15,_mm512_set1_ps(1.f));
    a1=addpair(a1,_mm512_mul_ps(p15,p15));
    __m512 clip=_mm512_set1_ps(fminf(1.f,1.f/fmaxf(sqrtf(sum8(a0)+sum8(a1)),1e-20f)));
    __m512 decay=_mm512_set1_ps(-.005f),lr=_mm512_set1_ps(.20f);
    mx=_mm512_setzero_ps();
    if(mode==16){
      {__m512 b=loadbank(s,16,k,0); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p0,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+0),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,16); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p1,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+16),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,32); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p2,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+32),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,48); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p3,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+48),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,64); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p4,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+64),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,80); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p5,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+80),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,96); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p6,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+96),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,112); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p7,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+112),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,128); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p8,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+128),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,144); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p9,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+144),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,160); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p10,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+160),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,176); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p11,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+176),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,192); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p12,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+192),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,208); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p13,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+208),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,224); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p14,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+224),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
      {__m512 b=loadbank(s,16,k,240); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,b),_mm512_mul_ps(lr,_mm512_mul_ps(p15,clip))); _mm256_storeu_si256((__m256i*)(((F16*)s)->b[k]+240),_mm512_cvtps_ph(_mm512_add_ps(b,d),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC));}
    }else{ I8*b=s;
      {__m512 w=loadbank(s,8,k,0); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p0,clip))); p0=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p0));}
      {__m512 w=loadbank(s,8,k,16); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p1,clip))); p1=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p1));}
      {__m512 w=loadbank(s,8,k,32); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p2,clip))); p2=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p2));}
      {__m512 w=loadbank(s,8,k,48); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p3,clip))); p3=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p3));}
      {__m512 w=loadbank(s,8,k,64); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p4,clip))); p4=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p4));}
      {__m512 w=loadbank(s,8,k,80); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p5,clip))); p5=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p5));}
      {__m512 w=loadbank(s,8,k,96); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p6,clip))); p6=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p6));}
      {__m512 w=loadbank(s,8,k,112); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p7,clip))); p7=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p7));}
      {__m512 w=loadbank(s,8,k,128); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p8,clip))); p8=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p8));}
      {__m512 w=loadbank(s,8,k,144); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p9,clip))); p9=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p9));}
      {__m512 w=loadbank(s,8,k,160); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p10,clip))); p10=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p10));}
      {__m512 w=loadbank(s,8,k,176); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p11,clip))); p11=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p11));}
      {__m512 w=loadbank(s,8,k,192); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p12,clip))); p12=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p12));}
      {__m512 w=loadbank(s,8,k,208); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p13,clip))); p13=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p13));}
      {__m512 w=loadbank(s,8,k,224); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p14,clip))); p14=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p14));}
      {__m512 w=loadbank(s,8,k,240); __m512 d=_mm512_sub_ps(_mm512_mul_ps(decay,w),_mm512_mul_ps(lr,_mm512_mul_ps(p15,clip))); p15=_mm512_add_ps(w,d); mx=_mm512_max_ps(mx,_mm512_andnot_ps(_mm512_set1_ps(-0.f),p15));}
      b->s[k]=(_Float16)fmaxf(_mm512_reduce_max_ps(mx)/127.f,0x1p-24f);__m512 scale=_mm512_set1_ps((float)b->s[k]);
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p0,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+0),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p1,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+16),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p2,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+32),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p3,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+48),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p4,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+64),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p5,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+80),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p6,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+96),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p7,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+112),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p8,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+128),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p9,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+144),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p10,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+160),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p11,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+176),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p12,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+192),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p13,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+208),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p14,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+224),_mm512_cvtsepi32_epi8(v));}
      {__m512i v=_mm512_cvtps_epi32(_mm512_div_ps(p15,scale));v=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),v));_mm_storeu_si128((__m128i*)(b->b[k]+240),_mm512_cvtsepi32_epi8(v));}
    }
}
void ttt_predict(const void*s,int mode,int k,const float*z,float*y){watch(1);predict(s,mode,k,z,y);watch(0);}
void ttt_observe(void*s,int mode,int k,const float*y,int t){watch(1);observe(s,mode,k,y,t);watch(0);}
void ttt_run(void*s,int mode,const float*z,const uint8_t*input,const uint8_t*target,float*out,int n,int first){watch(1);for(int t=0;t<n;t++){int k=ttt_bank(input[t],first&&t==0);predict(s,mode,k,z+256*t,out+256*t);observe(s,mode,k,out+256*t,target[t]);}watch(0);}


/* 351D: all learned tensor operations execute in C. Storage offsets match 351B. */
typedef struct {float norm1[48],norm2[48],proj[156][48],pb[156],out[48][48],up[352][48],down[48][176];} BlockWeights;
typedef struct {float gc,gs,embedding[256][48],stem[48][4],sb[48];BlockWeights block[4];float norm[48],head[256][48];} Weights;
/* 351E: serialized FP32 non-GEMV weights, fixed-width offset table, and
 * rowwise quantized matrices. No expanded weight matrix in the engine. */
#ifndef PTQ_ARM
#error PTQ_ARM must be 8 or 4
#endif
typedef struct {float norm1[48],norm2[48],pb[156];} PackedBlock;
typedef struct {float gc,gs,stem[48][4],sb[48];PackedBlock block[4];float norm[48];uint32_t offsets[18];uint32_t format;} PackedWeights;
size_t ptq_header_size(void){return sizeof(PackedWeights);}
int ptq_format(void){return PTQ_ARM;}
/* Caller-owned aligned transient workspace, bound once per thread. All lanes
 * read during a step are overwritten first. No prediction history in scratch. */
typedef struct {_Alignas(64) float x[48],n[48],pr[156],read[48],o[48],up[352],ff[176],a[6],beta[6],conv[48];} Scratch;
static _Thread_local Scratch *bound_scratch __attribute__((tls_model("initial-exec")));
size_t full_scratch_size(void){return sizeof(Scratch);}
int full_bind_scratch(Scratch*p){if(p&&((uintptr_t)p&63))return -1;bound_scratch=p;return 0;}
typedef struct {float lower[2][384];uint16_t upper[2][384];uint8_t cache[2088];} Back924;
_Static_assert(sizeof(Back924)==6696,"Back924");
_Static_assert(sizeof(Weights)==166418*4,"Weights");
_Static_assert(offsetof(Back924,cache)==4608,"layout");
size_t full_state_size(int mode){return mode==0?sizeof(Back924)+24:0;}
size_t full_weight_size(void){return sizeof(Weights);}
void full_init(void*p,int mode){memset(p,0,full_state_size(mode));}
/* Torch contiguous sum: AVX2 lanes, four partial accumulators, tail vectors
   accumulate in lane group zero; sequential horizontal fold. Verified on
   independent random 48/176-element synthetic reduction fixtures. */
static inline float dot924(const float*a,const float*b,int n){
 __m256 x0=_mm256_setzero_ps(),x1=x0,x2=x0,x3=x0;int i=0;
 for(;i+31<n;i+=32){x0=_mm256_add_ps(x0,_mm256_mul_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i)));x1=_mm256_add_ps(x1,_mm256_mul_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8)));x2=_mm256_add_ps(x2,_mm256_mul_ps(_mm256_loadu_ps(a+i+16),_mm256_loadu_ps(b+i+16)));x3=_mm256_add_ps(x3,_mm256_mul_ps(_mm256_loadu_ps(a+i+24),_mm256_loadu_ps(b+i+24)));}
 for(;i<n;i+=8)x0=_mm256_add_ps(x0,_mm256_mul_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i)));
 float t[8];_mm256_storeu_ps(t,_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(x0,x1),x2),x3));float s=0;for(int j=0;j<8;j++)s+=t[j];return s;
}
/* Oracle-compatible FP32 vector exp polynomial, matching the installed
 * SLEEF u10 operation order; explicit FMAs reproduce its existing rounding.
 * Compiler contraction remains disabled throughout the backbone. */
static inline __m512 exp_oracle(__m512 x){
 __m512i q=_mm512_cvtps_epi32(_mm512_mul_ps(x,_mm512_set1_ps(0x1.715476p+0f)));
 __m512 qf=_mm512_cvtepi32_ps(q);
 __m512 r=_mm512_fmadd_ps(qf,_mm512_set1_ps(-0x1.62e4p-1f),x);
 r=_mm512_fmadd_ps(qf,_mm512_set1_ps(-0x1.7f7d1cp-20f),r);
 __m512 p=_mm512_set1_ps(0x1.a057b4p-13f);
 p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0x1.6d2d92p-10f));
 p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0x1.11114cp-7f));
 p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0x1.5554f4p-5f));
 p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0x1.555556p-3f));
 p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0.5f));
 p=_mm512_add_ps(_mm512_fmadd_ps(_mm512_mul_ps(r,r),p,r),_mm512_set1_ps(1.f));
 __m512i h=_mm512_srai_epi32(q,1),b=_mm512_set1_epi32(127);
 p=_mm512_mul_ps(p,_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(h,b),23)));
 p=_mm512_mul_ps(p,_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_sub_epi32(q,h),b),23)));
 p=_mm512_mask_mov_ps(p,_mm512_cmp_ps_mask(x,_mm512_set1_ps(-104.f),_CMP_LT_OQ),_mm512_setzero_ps());
 return _mm512_mask_mov_ps(p,_mm512_cmp_ps_mask(x,_mm512_set1_ps(100.f),_CMP_GT_OQ),_mm512_set1_ps(INFINITY));
}
static inline __m512 silu_vec(__m512 x){return _mm512_div_ps(x,_mm512_add_ps(_mm512_set1_ps(1.f),exp_oracle(_mm512_sub_ps(_mm512_setzero_ps(),x))));}
static inline __m512 sigmoid_vec(__m512 x){return _mm512_div_ps(_mm512_set1_ps(1.f),_mm512_add_ps(_mm512_set1_ps(1.f),exp_oracle(_mm512_sub_ps(_mm512_setzero_ps(),x))));}
static inline float sig924(float x){return 1.f/(1.f+expf(-x));}
static inline float silu924(float x){return x/(1.f+expf(-x));}
static inline void norm924(const float*x,const float*w,float*y){float s=1.f/sqrtf(dot924(x,x,48)/48.f+1e-5f);for(int i=0;i<48;i++)y[i]=(x[i]*s)*w[i];}
/* Dequantize one row into fixed stack scratch. Every FP32 product and
 * reduction follows dot924 exactly; no FMA reassociation or scale hoisting. */
static inline void mv924(const PackedWeights*w,int matrix,const float*x,float*y,int out,int in,const float*b){
 const uint8_t*p=(const uint8_t*)w+w->offsets[matrix];
 const uint8_t*mask=p;
 if(PTQ_ARM==4)p+=((out+31)/32)*4;
 _Alignas(64) float decoded[192];
 for(int i=0;i<out;i++){
  int i8=PTQ_ARM==8 || ((mask[i/8]>>(i%8))&1);
  if(i8){float scale;memcpy(&scale,p,4);p+=4;__m512 sc=_mm512_set1_ps(scale);
   for(int j=0;j<in;j+=16){__m128i q=_mm_loadu_si128((const __m128i*)(p+j));_mm512_store_ps(decoded+j,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),sc));}p+=in;
  }else{
   /* One scale per row, exact nibble payload, no group padding. */
   float scale;memcpy(&scale,p,4);p+=4;__m512 sc=_mm512_set1_ps(scale);
   for(int j=0;j<in;j+=16){
    __m128i q=_mm_loadl_epi64((const __m128i*)(p+j/2));
    __m128i lo=_mm_and_si128(q,_mm_set1_epi8(15)),hi=_mm_and_si128(_mm_srli_epi16(q,4),_mm_set1_epi8(15));
    lo=_mm_sub_epi8(_mm_xor_si128(lo,_mm_set1_epi8(8)),_mm_set1_epi8(8));hi=_mm_sub_epi8(_mm_xor_si128(hi,_mm_set1_epi8(8)),_mm_set1_epi8(8));
    _mm512_store_ps(decoded+j,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_unpacklo_epi8(lo,hi))),sc));
   }p+=in/2;
  }
  y[i]=dot924(decoded,x,in)+(b?b[i]:0.f);
 }
}
static inline void norm8_924(float*x){float s=0;for(int i=0;i<8;i++)s+=x[i]*x[i];s=fmaxf(sqrtf(s),1e-6f);for(int i=0;i<8;i++)x[i]/=s;}
/* Embedding rows are INT8 in both formats, with fixed 52-byte stride.
 * Decode only the four byte rows used by the causal stem. */
static inline void embedding924(const PackedWeights*w,uint8_t id,float*dst){
 const uint8_t*p=(const uint8_t*)w+w->offsets[17]+(PTQ_ARM==4?32:0)+52*(unsigned)id;
 float scale;memcpy(&scale,p,4);p+=4;__m512 sc=_mm512_set1_ps(scale);
 for(int j=0;j<48;j+=16){__m128i q=_mm_loadu_si128((const __m128i*)(p+j));_mm512_storeu_ps(dst+j,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),sc));}
}

static _Thread_local uint64_t ec_n,ec_skip,ec_probe;
void ec_reset(void){ec_n=ec_skip=ec_probe=0;}
uint64_t ec_total(void){return ec_n;}
uint64_t ec_skipped(void){return ec_skip;}
uint64_t ec_probes(void){return ec_probe;}
static double ec_lse(const float*z){double m=z[0],sum=0.;for(int k=1;k<256;k++)if(z[k]>m)m=z[k];for(int k=0;k<256;k++)sum+=exp((double)z[k]-m);return m+log(sum);}
static int ec_conf(const float*z){double m=z[0],sum=0.,weighted=0.;for(int k=1;k<256;k++)if(z[k]>m)m=z[k];for(int k=0;k<256;k++){double d=(double)z[k]-m,p=exp(d);sum+=p;weighted+=p*d;}return 1./sum>=.90 && (log(sum)-weighted/sum)/log(2.)<=.50;}

static void base924(const PackedWeights*w,Back924*s,const float*Q,int id,float*z,int32_t*shadow,stats*m,int target,int stem_scalar_tail,Scratch*ws,int variant){
 float *x=ws->x,*n=ws->n,*pr=ws->pr,*read=ws->read,*o=ws->o,*up=ws->up,*ff=ws->ff,*a=ws->a,*beta=ws->beta;const uint8_t*h=s->cache+TABLE;int nprev=h[4]<3?h[4]:3;
 _Alignas(64) float em[4][48];for(int j=0;j<3;j++)embedding924(w,h[j+1],em[j]);embedding924(w,(uint8_t)id,em[3]);float *conv=ws->conv;for(int d=0;d<48;d++){float u[4];for(int j=0;j<3;j++)u[j]=(j<3-nprev?0.f:em[j][d])*w->stem[d][j];u[3]=em[3][d]*w->stem[d][3];float c=(((u[0]+u[1])+u[2])+u[3])+w->sb[d];conv[d]=c;}for(int d=0;d<32;d+=16)_mm512_storeu_ps(x+d,_mm512_add_ps(_mm512_loadu_ps(em[3]+d),silu_vec(_mm512_loadu_ps(conv+d))));if(stem_scalar_tail){for(int d=32;d<48;d++)x[d]=em[3][d]+silu924(conv[d]);}else _mm512_storeu_ps(x+32,_mm512_add_ps(_mm512_loadu_ps(em[3]+32),silu_vec(_mm512_loadu_ps(conv+32))));
 for(int l=0;l<4;l++){const PackedBlock*b=&w->block[l];norm924(x,b->norm1,n);mv924(w,l*4,n,pr,156,48,b->pb);for(int j=0;j<6;j++){norm8_924(pr+8*j);norm8_924(pr+48+8*j);a[j]=sig924(pr[144+j]);beta[j]=sig924(pr[150+j]);}
  /* Same half conversion and reduce8 arithmetic as frozen pk_scan. */
  for(int hi=0;hi<6;hi++){__m256 st[8];int half=l>=2;float *fp=half?NULL:s->lower[l];uint16_t*hp=half?s->upper[l-2]:NULL;const float*q=pr+hi*8,*k=q+48,*v=k+48;
   for(int j=0;j<8;j++){int p=hi*64+j*8;st[j]=half?_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(hp+p))):_mm256_loadu_ps(fp+p);}
   __m256 er=_mm256_mul_ps(_mm256_set1_ps(beta[hi]),_mm256_sub_ps(_mm256_loadu_ps(v),reduce8(st,k))),aa=_mm256_set1_ps(a[hi]);
   for(int j=0;j<8;j++){st[j]=_mm256_add_ps(_mm256_mul_ps(aa,st[j]),_mm256_mul_ps(_mm256_set1_ps(k[j]),er));int p=hi*64+j*8;if(half){__m128i hh=_mm256_cvtps_ph(st[j],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);_mm_storeu_si128((__m128i*)(hp+p),hh);st[j]=_mm256_cvtph_ps(hh);}else _mm256_storeu_ps(fp+p,st[j]);}
   _mm256_storeu_ps(read+8*hi,reduce8(st,q));}
  mv924(w,l*4+1,read,o,48,48,NULL);for(int i=0;i<48;i++)x[i]+=o[i];norm924(x,b->norm2,n);mv924(w,l*4+2,n,up,352,48,NULL);for(int i=0;i<160;i+=16)_mm512_storeu_ps(ff+i,_mm512_mul_ps(silu_vec(_mm512_loadu_ps(up+i)),_mm512_loadu_ps(up+i+176)));for(int i=160;i<176;i++)ff[i]=silu924(up[i])*up[i+176];mv924(w,l*4+3,ff,o,48,176,NULL);for(int i=0;i<48;i++)x[i]+=o[i];
 }
 norm924(x,w->norm,n);mv924(w,16,n,z,256,48,NULL);uint16_t sig[2]={band(n,Q),band(n,Q+768)};step_cache(s->cache,(uint8_t)id,sig,z,w->gc,w->gs,shadow,m,target,(uint8_t*)s+sizeof(Back924),variant);
}
/* Targets only read after producing logits. They are used by optional audit
   and post-prediction TTT observation, never to compute current prediction. */
/* batch_rows/row_index are immutable session layout, not learned state.
 * Keep layout fixed on resume. They mirror oracle TensorIterator scalar tail
 * selection. Ordinary independent streaming uses full_run (one row). */
/* Dedicated one-byte dispatch; exact output head and TTT prediction in-place.
 * Public call signature unchanged, but weights must be initialized with pack.
 * The optional audit shadow and state bytes retain their R2 contracts. */
static inline float clipj(float x,float m){return fmaxf(-m,fminf(m,x));}
static inline float synj(unsigned b){return ((b>=33&&b<=47)||(b>=58&&b<=64)||(b>=91&&b<=96)||(b>=123&&b<=126))?1.f:((b>=48&&b<=57)||(b>=65&&b<=90)||(b>=97&&b<=122))?-1.f:0.f;}
static inline float wsj(unsigned b){return b<=32||b==127?1.f:-1.f;}
static inline float casej(unsigned b){return ((b>=48&&b<=57)||(b>=65&&b<=90))?1.f:(b>=97&&b<=122)?-1.f:0.f;}
static double lsej(const float *z){double m=z[0],s=0.;for(unsigned k=1;k<128;k++)if(z[k]>m)m=z[k];for(unsigned k=0;k<128;k++)s+=exp((double)z[k]-m);return m+log(s);}
static void ascii_j(uint8_t *state,float *z,unsigned target,int sham){
 int16_t q[2];memcpy(q,state,4);float a[2]={q[0]/4096.f,q[1]/4096.f};float real[128],out[128],d[128],center[128];float mu=0.f;
 #if 0
 double sum=0.;for(unsigned k=0;k<128;k++)sum+=(double)z[k];mu=(float)(sum/128.);
 #endif
 for(unsigned k=0;k<128;k++){
 #if 1
 center[k]=synj(k);real[k]=z[k]+(a[0]*center[k]+a[1]*wsj(k));d[k]=real[k]-z[k];
 #else
 center[k]=z[k]-mu;real[k]=mu+(1.f+a[0])*center[k]+a[1]*casej(k);d[k]=real[k]-z[k];
 #endif
 }
 /* Exact identity at zero state avoids FP32 recentering noise. */
 if(a[0]==0.f&&a[1]==0.f){memcpy(real,z,sizeof real);memset(d,0,sizeof d);}
 double l0=lsej(z);float shift=(float)(lsej(real)-l0);for(unsigned k=0;k<128;k++)real[k]-=shift;
 if(sham){
 for(unsigned k=0;k<128;k++)out[k]=z[k]+d[k^85u];float sc=(float)(lsej(out)-l0);for(unsigned k=0;k<128;k++)out[k]-=sc;
 }else{memcpy(out,real,sizeof out);}
 /* Emit prediction first; use the real-action gradient in both arms and controls. */
 memcpy(z,out,sizeof out);
 if(target<128){double l=lsej(real),g0=0.,g1=0.;for(unsigned k=0;k<128;k++){double q=exp((double)real[k]-l);g0+=q*center[k];
 #if 1
 g1+=q*wsj(k);
 #else
 g1+=q*casej(k);
 #endif
 }
 #if 1
 q[0]=qstep(q[0],.995f,.02f*(float)(center[target]-g0),6144);q[1]=qstep(q[1],.995f,.02f*(float)(wsj(target)-g1),6144);
 #else
 a[0]=clipj(.995f*a[0]+.005f*clipj((float)(center[target]-g0),4.f),.25f);a[1]=clipj(.995f*a[1]+.02f*(float)(casej(target)-g1),1.5f);
 #endif
 }else{q[0]=qstep(q[0],.995f,0,6144);q[1]=qstep(q[1],.995f,0,6144);}
 memcpy(state,q,4);
}


/* 399E-B: all adaptive updates in canonical trajectory; SHAM changes only emission. */


static double e_lse(const float*z,int lo,int hi){double mx=z[lo],sum=0.;for(int i=lo+1;i<hi;i++)if(z[i]>mx)mx=z[i];for(int i=lo;i<hi;i++)sum+=exp((double)z[i]-mx);return mx+log(sum);}
static float eclip(float x,float lo,float hi){return fminf(hi,fmaxf(lo,x));}
static void e_extra_staged(uint8_t*tail,uint8_t*gap,unsigned x,unsigned y,float*z,int variant){
 float c[4],r[2],ac[2],at[2],nm[2],base[256],real[256],p[4],gr[4];int8_t*tr=(int8_t*)(gap+24);
 memcpy(c,tail,16);memcpy(r,tail+16,8);memcpy(ac,gap,8);memcpy(at,gap+8,8);memcpy(nm,gap+16,8);memcpy(base,z,1024);
 /* FP32 M-A coarse and role; same order, separate canonical probabilities. */
 if(x>=128){memcpy(real,z,1024);for(int k=128;k<256;k++)real[k]+=c[cb4(k)];mass_h(real,p,NULL);float norm=0.f;for(int j=0;j<4;j++){gr[j]=p[j]-(y>=128&&cb4(y)==(unsigned)j?1.f:0.f);norm+=gr[j]*gr[j];}float scale=fminf(1.f,1.f/fmaxf(sqrtf(norm),1e-20f));float sign=x>=192?1.f:-1.f;
 for(int k=128;k<256;k++){unsigned j=cb4(k);real[k]=z[k]+(c[j]+(j<2?sign*r[j]:0.f));}mass_h(real,p,NULL);for(int j=0;j<4;j++)c[j]=eclip(.999f*c[j]-.20f*(gr[j]*scale),-8,8);for(int j=0;j<2;j++)r[j]=eclip(.990f*r[j]+.10f*sign*((y>=128&&cb4(y)==(unsigned)j?1.f:0.f)-p[j]),-4,4);memcpy(z+128,real+128,512);
 }else for(int j=0;j<2;j++)r[j]*=.990f;
 /* M ASCII contrast, then N-A case/temperature, partition conserved. */
 for(int pass=0;pass<2;pass++){float *a=pass?at:ac,center[128],other[128];double sum=0;for(int k=0;k<128;k++)sum+=z[k];float mu=(float)(sum/128.);memcpy(real,z,1024);for(int k=0;k<128;k++){center[k]=pass?casej(k):synj(k);other[k]=pass?z[k]-mu:wsj(k);real[k]=z[k]+(a[0]*center[k]+a[1]*other[k]);}if(a[0]!=0||a[1]!=0){float shift=(float)(e_lse(real,0,128)-e_lse(z,0,128));for(int k=0;k<128;k++)z[k]=real[k]-shift;}double g0=0,g1=0;if(y<128){double l=e_lse(z,0,128);for(int k=0;k<128;k++){double p=exp((double)z[k]-l);g0+=p*center[k];g1+=p*other[k];}g0=center[y]-g0;g1=other[y]-g1;if(pass)g1=fmin(4.,fmax(-4.,g1));}a[0]=eclip(.995f*a[0]+.02f*(float)g0,-1.5f,1.5f);a[1]=eclip(.995f*a[1]+(pass?.005f:.02f)*(float)g1,pass?-.25f:-1.5f,pass?.25f:1.5f);}
 if(x>=128){/* N-B temperature and mass, FP32 coefficients. */float tau=1.f+nm[0],m=nm[1],scaled[256];memcpy(scaled,z,1024);double old=e_lse(z,128,256);for(int k=128;k<256;k++)scaled[k]=tau*z[k];double l=e_lse(scaled,128,256),shift=l-old,gt=0;if(y>=128){for(int k=128;k<256;k++)gt+=exp((double)scaled[k]-l)*z[k];gt-=z[y];}for(int k=128;k<256;k++){float a=tau==1.f?z[k]:(float)((double)scaled[k]-shift);z[k]=m==0.f?a:a+m;}double gm=exp(e_lse(z,128,256)-e_lse(z,0,256))-(y>=128?1.:0.),norm=sqrt(gt*gt+gm*gm),clip=norm>1.?1./norm:1.;nm[0]=eclip(.995f*nm[0]-.05f*(float)(gt*clip),-.5f,1.f);nm[1]=eclip(.995f*nm[1]-.10f*(float)(gm*clip),-127.f/32,127.f/32);
 /* Raw ungated transition emission and update. */
 double ll;unsigned row=(x-128)>>4;int8_t*t=tr+row*8;for(int k=128;k<256;k++)z[k]+=(t[(k-128)>>4]/128.f);ll=e_lse(z,0,256);float g[8]={0},avg=0;int q[8],sum=0;for(int k=128;k<256;k++)g[(k-128)>>4]-=(float)exp((double)z[k]-ll);if(y>=128)g[(y-128)>>4]+=1;for(int j=0;j<8;j++)avg+=g[j];avg/=8;for(int j=0;j<8;j++){q[j]=qdelta(t[j],.990f,.10f*(g[j]-avg),128.f,127);sum+=q[j];}while(sum){for(int j=0;j<8&&sum;j++){int d=sum>0?-1:1;if(q[j]+d>=-127&&q[j]+d<=127){q[j]+=d;sum+=d;}}}for(int j=0;j<8;j++)t[j]=(int8_t)q[j];}
 memcpy(tail,c,16);memcpy(tail+16,r,8);memcpy(gap,ac,8);memcpy(gap+8,at,8);memcpy(gap+16,nm,8);
 if(variant==1){float delta[256];for(int k=0;k<256;k++)delta[k]=z[k]-base[k];for(int k=0;k<256;k++)z[k]=base[k]+delta[k^85];}
}
static double n_lse(const float*z,int lo,int hi){double mx=z[lo],sum=0;for(int i=lo+1;i<hi;i++)if(z[i]>mx)mx=z[i];for(int i=lo;i<hi;i++)sum+=exp((double)z[i]-mx);return mx+log(sum);}
static int8_t n_q(float value,float scale,int lo,int hi){int q=(int)roundf(value*scale);return (int8_t)(q<lo?lo:q>hi?hi:q);}
static void extra_ascii_o(uint8_t*state,unsigned x,unsigned y,float*z,int variant){
 int8_t q[2]; memcpy(q,state,2);
#if G_ARM == 1
 float c=q[0]/64.f,t=q[1]/64.f;
#else
 float v[2];memcpy(v,state,8);float c=v[0],t=v[1];
#endif
 float real[128],center[128],out[128],d[128];double sum=0;for(int i=0;i<128;i++)sum+=z[i];float mu=(float)(sum/128.);
 for(int i=0;i<128;i++){center[i]=z[i]-mu;real[i]=z[i]+(c*casej(i)+t*center[i]);d[i]=real[i]-z[i];}
 double l0=n_lse(z,0,128);if(c!=0||t!=0){float shift=(float)(n_lse(real,0,128)-l0);for(int i=0;i<128;i++)real[i]-=shift;if(variant==1){for(int i=0;i<128;i++)out[i]=z[i]+d[i^85];float sc=(float)(n_lse(out,0,128)-l0);for(int i=0;i<128;i++)out[i]-=sc;}else memcpy(out,real,sizeof out);memcpy(z,out,sizeof out);}else memcpy(real,z,sizeof real);
 double gc=0,gt=0;if(y<128){double l=n_lse(real,0,128);for(int i=0;i<128;i++){double p=exp((double)real[i]-l);gc+=p*casej(i);gt+=p*center[i];}gc=casej(y)-gc;gt=fmin(4.,fmax(-4.,center[y]-gt));}
 #if G_ARM == 1
 q[0]=n_q(.995f*c+.02f*(float)gc,64.f,-96,96);q[1]=n_q(.995f*t+.005f*(float)gt,64.f,-16,16);memcpy(state,q,2);
#else
 v[0]=eclip(.995f*c+.02f*(float)gc,-1.5f,1.5f);v[1]=eclip(.995f*t+.005f*(float)gt,-.25f,.25f);memcpy(state,v,8);
#endif
}

/* 2x8 residual rows: previous byte continuation/lead, 8 pending-lead temperature classes. */
static int leadclass_r1(const uint8_t*h){
 int n=h[4];for(int back=0;back<n&&back<4;back++){
  unsigned b=h[3-back];if(b>=0x80&&b<=0xbf)continue;
  int need=b>=0xc2&&b<=0xdf?1:b>=0xe0&&b<=0xef?2:b>=0xf0&&b<=0xf4?3:0;
  if(back>=need)return -1;
  return b<0xc8?0:b<0xd0?1:b<0xd8?2:b<0xe0?3:b<0xe8?4:b<0xf0?5:b<0xf2?6:7;
 }return -1;
}
static void extra_h(Back924*s,unsigned target,float*z,int sham,int commit){
 const uint8_t*h=s->cache+TABLE;unsigned x=h[3];if(x<128)return;
 int8_t *q=(int8_t*)(s->cache+1964+90+8*(x>=192));int8_t *sc=(int8_t*)(s->cache+1964+106);int row=leadclass_r1(h);
 float real[256],feature[128];memcpy(real,z,1024);double mu=0;for(int k=128;k<256;k++)mu+=z[k];mu/=128.;float t=row>=0?sc[row]/512.f:0.f;
 for(int k=128;k<256;k++){feature[k-128]=z[k]-(float)mu;real[k]+=q[(k-128)>>4]/128.f+t*feature[k-128];}
 double l=e_lse(real,0,256),gt=0.;float g[8]={0},avg=0;int v[8],sum=0;
 for(int k=128;k<256;k++){double p=exp((double)real[k]-l);g[(k-128)>>4]-=(float)p;gt-=p*feature[k-128];}
 if(target>=128){g[(target-128)>>4]+=1.f;gt+=feature[target-128];}
 for(int j=0;j<8;j++)avg+=g[j];avg/=8.f;
 for(int j=0;j<8;j++){v[j]=qdelta(q[j],.990f,.10f*(g[j]-avg),128.f,127);sum+=v[j];}
 while(sum){for(int j=0;j<8&&sum;j++){int d=sum>0?-1:1;if(v[j]+d>=-127&&v[j]+d<=127){v[j]+=d;sum+=d;}}}
 if(commit){for(int j=0;j<8;j++)q[j]=(int8_t)v[j];if(row>=0)sc[row]=qdelta(sc[row],.990f,.005f*(float)fmax(-4.,fmin(4.,gt)),512.f,127);}
 if(!sham)memcpy(z+128,real+128,128*sizeof(float));
}

static inline void step924(const PackedWeights*w,Back924*s,int mode,const float*Q,uint8_t input,uint8_t target,float*y,int32_t*shadow,stats*m,int tail,Scratch*ws,int variant){base924(w,s,Q,input,y,shadow,m,target,tail,ws,0);uint8_t staged[90],coarse[24];uint8_t*gap=s->cache+1964;uint8_t*ct=(uint8_t*)s+sizeof(Back924);memcpy(staged,gap,90);memcpy(coarse,ct,24);e_extra_staged(coarse,staged,input,target,y,0);extra_ascii_o(staged+88,input,target,y,0);ec_n++;int commit=(ec_lse(y)-(double)y[target])/log(2.)>.25;if(!commit){ec_skip++;}else{memcpy(gap,staged,90);memcpy(ct,coarse,24);}extra_h(s,target,y,variant!=0,commit);}
static int run_k(const PackedWeights*w,void*state,int mode,const float*Q,const uint8_t*input,const uint8_t*target,float*out,int n,int32_t*shadow,stats*m,int batch_rows,int row_index,int variant){
 if(batch_rows<1||row_index<0||row_index>=batch_rows||(mode!=0)||w->format!=PTQ_ARM||n<0)return -1;
 int tail=(batch_rows&1)&&row_index==batch_rows-1;Scratch local;Scratch*ws=bound_scratch?bound_scratch:&local;begin();
 if(n==1)step924(w,state,mode,Q,*input,*target,out,shadow,m,tail,ws,variant);
 else for(int t=0;t<n;t++)step924(w,state,mode,Q,input[t],target[t],out+256*t,shadow,m,tail,ws,variant);
 end();return 0;
}
#define KABI const PackedWeights*w,void*state,int mode,const float*Q,const uint8_t*input,const uint8_t*target,float*out,int n,int32_t*shadow,stats*m,int batch_rows,int row_index
#define KARGS w,state,mode,Q,input,target,out,n,shadow,m,batch_rows,row_index
int full_run_layout(KABI){return run_k(KARGS,0);}
int sham_k(KABI){return run_k(KARGS,1);}
int zero_k(KABI){return run_k(KARGS,3);}
int compact_ref(KABI){return run_k(KARGS,2);}
void full_run(const PackedWeights*w,void*state,int mode,const float*Q,const uint8_t*input,const uint8_t*target,float*out,int n,int32_t*shadow,stats*m){(void)full_run_layout(w,state,mode,Q,input,target,out,n,shadow,m,1,0);}
