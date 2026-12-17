#define DYNAMIC 1
#define K 32
#define CK 2
#define TRIPLE 1
#define NULL_K 16
#define full_run_layout parent_run_layout
#define full_run parent_run
#include "../q/R1_B.c"
#undef full_run_layout
#undef full_run
/* K independent FP32 dot reductions, identical order; one decoded row per matrix. */
static void mv4(const PackedWeights*w,int mat,const void*x,int xs,void*y,int ys,int out,int in,const float*b,int k,uint64_t*dense){
 if(dense)++*dense;
 const uint8_t*p=(const uint8_t*)w+w->offsets[mat];_Alignas(64) float decoded[192];
 for(int i=0;i<out;i++){float scale;memcpy(&scale,p,4);p+=4;__m512 sc=_mm512_set1_ps(scale);
 for(int j=0;j<in;j+=16){__m128i q=_mm_loadu_si128((const __m128i*)(p+j));_mm512_store_ps(decoded+j,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),sc));}p+=in;
 for(int t=0;t<k;t++)((float*)((char*)y+t*ys))[i]=dot924(decoded,(const float*)((const char*)x+t*xs),in)+(b?b[i]:0.f);}
}
static void stem4(const PackedWeights*w,const uint8_t*h,int id,int stem_scalar_tail,float*x){int nprev=h[4]<3?h[4]:3;
 _Alignas(64) float em[4][48];for(int j=0;j<3;j++)embedding924(w,h[j+1],em[j]);embedding924(w,(uint8_t)id,em[3]);float conv[48];for(int d=0;d<48;d++){float u[4];for(int j=0;j<3;j++)u[j]=(j<3-nprev?0.f:em[j][d])*w->stem[d][j];u[3]=em[3][d]*w->stem[d][3];float c=(((u[0]+u[1])+u[2])+u[3])+w->sb[d];conv[d]=c;}for(int d=0;d<32;d+=16)_mm512_storeu_ps(x+d,_mm512_add_ps(_mm512_loadu_ps(em[3]+d),silu_vec(_mm512_loadu_ps(conv+d))));if(stem_scalar_tail){for(int d=32;d<48;d++)x[d]=em[3][d]+silu924(conv[d]);}else _mm512_storeu_ps(x+32,_mm512_add_ps(_mm512_loadu_ps(em[3]+32),silu_vec(_mm512_loadu_ps(conv+32))));
}

typedef struct {float k[48],v[48],a[6],beta[6];} RecInput;
typedef struct {Back924 back; uint8_t bias[24];} State400;
_Static_assert(sizeof(State400)==6720,"state");
typedef struct {float lower[2][384];uint16_t upper[2][384];} MidRec;
_Static_assert(sizeof(MidRec)==4608 && offsetof(Back924,cache)==4608 && sizeof(State400)-sizeof(MidRec)==2112,"actual typed layout");
_Static_assert(sizeof(RecInput)==432,"record");
static void rec_core(Back924*s,int l,const RecInput*r,const float*query,float*read){
  /* Same half conversion and reduce8 arithmetic as frozen pk_scan. */
  for(int hi=0;hi<6;hi++){__m256 st[8];int half=l>=2;float *fp=half?NULL:s->lower[l];uint16_t*hp=half?s->upper[l-2]:NULL;const float*q=query?query+hi*8:NULL,*k=r->k+hi*8,*v=r->v+hi*8;
   for(int j=0;j<8;j++){int p=hi*64+j*8;st[j]=half?_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(hp+p))):_mm256_loadu_ps(fp+p);}
   __m256 er=_mm256_mul_ps(_mm256_set1_ps(r->beta[hi]),_mm256_sub_ps(_mm256_loadu_ps(v),reduce8(st,k))),aa=_mm256_set1_ps(r->a[hi]);
   for(int j=0;j<8;j++){st[j]=_mm256_add_ps(_mm256_mul_ps(aa,st[j]),_mm256_mul_ps(_mm256_set1_ps(k[j]),er));int p=hi*64+j*8;if(half){__m128i hh=_mm256_cvtps_ph(st[j],_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);_mm_storeu_si128((__m128i*)(hp+p),hh);st[j]=_mm256_cvtph_ps(hh);}else _mm256_storeu_ps(fp+p,st[j]);}
   if(read)_mm256_storeu_ps(read+8*hi,reduce8(st,q));}

}

static void project_rec(Back924*s,int l,float*pr,RecInput*r,float*read){
 for(int j=0;j<6;j++){norm8_924(pr+8*j);norm8_924(pr+48+8*j);r->a[j]=sig924(pr[144+j]);r->beta[j]=sig924(pr[150+j]);}
 memcpy(r->k,pr+48,48*sizeof(float));memcpy(r->v,pr+96,48*sizeof(float));rec_core(s,l,r,pr,read);
}

/* Reuse the already-required caller logits destination, first for temporary
 * projections/gated FFN, then for raw and finalized head logits. No additional
 * caller allocation. Headless inference has a bounded private 16-position arena.
 * The recurrent repair runs after verification returns, so its scratch and the
 * checkpoint/verification frames are never simultaneously live. */
typedef struct {float (*n)[48];float (*x)[48];float *work;} Batch;
#define LOCAL_BATCH(L) _Alignas(64) float ns[L][48],xs[L][48];Batch ws={ns,xs,NULL}
#define PR(ws) ((float (*)[156])((ws)->work))
#define FF(ws) ((float (*)[176])((ws)->work))
#define HEAD(ws) ((float (*)[256])((ws)->work))
static void decode48(const uint8_t*p,float*d){float scale;memcpy(&scale,p,4);__m512 sc=_mm512_set1_ps(scale);for(int j=0;j<48;j+=16){__m128i q=_mm_loadu_si128((const __m128i*)(p+4+j));_mm512_storeu_ps(d+j,_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)),sc));}}
/* Pair the two FFN halves in 16-row tiles, keeping only the gated 176-wide
 * activations. Each physical row decoded exactly once; preserve vector/scalar
 * silu choice and dot reduction. */
static __attribute__((noinline)) void up_gate(const PackedWeights*w,int mat,Batch*ws,int k,uint64_t*dense){
 if(dense)++*dense;const uint8_t*p=(const uint8_t*)w+w->offsets[mat];
 for(int i=0;i<176;i+=16){float row[48];
  for(int j=0;j<16;j++){decode48(p+52*(i+j),row);for(int t=0;t<k;t++)FF(ws)[t][i+j]=dot924(row,ws->n[t],48)+0.f;}
  for(int t=0;t<k;t++)if(i<160)_mm512_storeu_ps(FF(ws)[t]+i,silu_vec(_mm512_loadu_ps(FF(ws)[t]+i)));else for(int j=0;j<16;j++)FF(ws)[t][i+j]=silu924(FF(ws)[t][i+j]);
  for(int j=0;j<16;j++){decode48(p+52*(176+i+j),row);for(int t=0;t<k;t++)FF(ws)[t][i+j]*=dot924(row,ws->n[t],48)+0.f;}
 }
}
static int top(const float*z){int p=0;for(int i=1;i<256;i++)if(z[i]>z[p])p=i;return p;}
static __attribute__((noinline)) void adaptive400n(State400*s,unsigned input,unsigned target,float*y,int commit_enabled){
 uint8_t staged[90],coarse[24];uint8_t*gap=s->back.cache+1964;uint8_t*ct=s->bias;
 memcpy(staged,gap,90);memcpy(coarse,ct,24);
 e_extra_staged(coarse,staged,input,target,y,0);extra_ascii_o(staged+88,input,target,y,0);
 int commit=0;if(commit_enabled){ec_n++;commit=(ec_lse(y)-(double)y[target])/log(2.)>.25;if(!commit)ec_skip++;else{memcpy(gap,staged,90);memcpy(ct,coarse,24);}}
 extra_h(&s->back,target,y,0,commit);
}

static __attribute__((noinline)) void e_extra_emit_only(const uint8_t*tail,const uint8_t*gap,unsigned x,float*z){
 float c[4],r[2],ac[2],at[2],nm[2],real[256];
 const int8_t*tr=(const int8_t*)(gap+24);
 memcpy(c,tail,16);memcpy(r,tail+16,8);memcpy(ac,gap,8);memcpy(at,gap+8,8);memcpy(nm,gap+16,8);
 if(x>=128){
  float sign=x>=192?1.f:-1.f;
  for(int k=128;k<256;k++){unsigned j=cb4((unsigned)k);z[k]=z[k]+(c[j]+(j<2?sign*r[j]:0.f));}
 }
 if(ac[0]!=0.f||ac[1]!=0.f){
  memcpy(real,z,512);
  for(int k=0;k<128;k++)real[k]=z[k]+(ac[0]*synj((unsigned)k)+ac[1]*wsj((unsigned)k));
  float shift=(float)(e_lse(real,0,128)-e_lse(z,0,128));
  for(int k=0;k<128;k++)z[k]=real[k]-shift;
 }
 if(at[0]!=0.f||at[1]!=0.f){
  double sum=0;for(int k=0;k<128;k++)sum+=z[k];
  float mu=(float)(sum/128.);
  memcpy(real,z,512);
  for(int k=0;k<128;k++)real[k]=z[k]+(at[0]*casej((unsigned)k)+at[1]*(z[k]-mu));
  float shift=(float)(e_lse(real,0,128)-e_lse(z,0,128));
  for(int k=0;k<128;k++)z[k]=real[k]-shift;
 }
 if(x>=128){
  float tau=1.f+nm[0],m=nm[1];
  if(tau!=1.f){
   float scaled[256];
   double old=e_lse(z,128,256);
   for(int k=128;k<256;k++)scaled[k]=tau*z[k];
   double l=e_lse(scaled,128,256),shift=l-old;
   for(int k=128;k<256;k++){float a=(float)((double)scaled[k]-shift);z[k]=m==0.f?a:a+m;}
  }else if(m!=0.f){
   for(int k=128;k<256;k++)z[k]=z[k]+m;
  }
  unsigned row=(x-128u)>>4;const int8_t*t=tr+row*8;
  uint64_t tmask;memcpy(&tmask,t,8);
  if(tmask!=0ULL){
   for(int k=128;k<256;k++)z[k]+=(t[(k-128)>>4]/128.f);
  }
 }
}
static __attribute__((noinline)) void extra_ascii_o_emit_only(const uint8_t*state,float*z){
 int8_t q[2];memcpy(q,state,2);
 if(q[0]==0&&q[1]==0)return;
 float c=q[0]/64.f,t=q[1]/64.f;
 float real[128];
 double sum=0;for(int i=0;i<128;i++)sum+=z[i];
 float mu=(float)(sum/128.);
 for(int i=0;i<128;i++)real[i]=z[i]+(c*casej((unsigned)i)+t*(z[i]-mu));
 double l0=n_lse(z,0,128);
 float shift=(float)(n_lse(real,0,128)-l0);
 for(int i=0;i<128;i++)z[i]=real[i]-shift;
}
static __attribute__((noinline)) void extra_h_emit_only(const Back924*s,float*z){
 const uint8_t*h=s->cache+TABLE;unsigned x=h[3];if(x<128)return;
 const int8_t*q=(const int8_t*)(s->cache+1964+90+8*(x>=192));
 const int8_t*sc=(const int8_t*)(s->cache+1964+106);
 int row=leadclass_r1(h);
 float t=row>=0?sc[row]/512.f:0.f;
 uint64_t qmask;memcpy(&qmask,q,8);
 if(qmask==0ULL&&t==0.f)return;
 double mu=0;
 if(t!=0.f){for(int k=128;k<256;k++)mu+=z[k];mu/=128.;}
 for(int k=128;k<256;k++){
  float feat=t!=0.f?(z[k]-(float)mu):0.f;
  z[k]+=q[(k-128)>>4]/128.f+t*feat;
 }
}
static double ec_lse_split(const float*lo,const float*hi){
 double m=lo[0],sum=0.;
 for(int k=1;k<128;k++)if(lo[k]>m)m=lo[k];
 for(int k=0;k<128;k++)if(hi[k]>m)m=hi[k];
 for(int k=0;k<128;k++)sum+=exp((double)lo[k]-m);
 for(int k=0;k<128;k++)sum+=exp((double)hi[k]-m);
 return m+log(sum);
}
static __attribute__((noinline)) void adaptive400n_commit_rare(State400*s,unsigned input,int pred,float*y0){
 uint8_t staged[90],coarse[24];
 uint8_t*gap=s->back.cache+1964;uint8_t*ct=s->bias;
 memcpy(staged,gap,90);memcpy(coarse,ct,24);
 e_extra_staged(coarse,staged,input,(unsigned)pred,y0,0);
 extra_ascii_o(staged+88,input,(unsigned)pred,y0,0);
 memcpy(gap,staged,90);memcpy(ct,coarse,24);
 extra_h(&s->back,(unsigned)pred,y0,0,1);
}

static inline int fast_surprise_gate(const float*lo,const float*hi,int pred){
 double m=(double)(pred<128?lo[pred]:hi[pred-128]);
 float sec=-1e38f;
 for(int k=0;k<128;k++){if(k!=pred&&lo[k]>sec)sec=lo[k];}
 for(int k=0;k<128;k++){if((k+128)!=pred&&hi[k]>sec)sec=hi[k];}
 double delta=m-(double)sec;
 /* 2^0.25 - 1 = 0.18920711500272106 */
 if(delta>=7.2063)return 0; /* strictly p(pred) > 2^-0.25 -> s_t <= 0.25 guaranteed */
 if(delta<=1.6648)return 1; /* single competitor proves s_t > 0.25 guaranteed */
 /* Exact active-set partial sum for logits within 14.0 of m */
 double partial=0.0;int n_far=0;
 for(int k=0;k<128;k++){
  if(k==pred)continue;
  double d=m-(double)lo[k];
  if(d<=14.0){partial+=exp(-d);if(partial>0.1895)return 1;}
  else n_far++;
 }
 for(int k=0;k<128;k++){
  int idx=k+128;if(idx==pred)continue;
  double d=m-(double)hi[k];
  if(d<=14.0){partial+=exp(-d);if(partial>0.1895)return 1;}
  else n_far++;
 }
 const double thresh=0.18920711500272106;
 const double far_ub=(double)n_far*8.315287191035679e-7;
 if(partial+far_ub<thresh-1e-9)return 0;
 if(partial>thresh+1e-9)return 1;
 return (ec_lse_split(lo,hi)-m)/log(2.)>.25;
}
static __attribute__((noinline)) int greedy_cache_n(State400*s,uint8_t input,const uint16_t*sig,float*y,float gc,float gs){
 step_cache(s->back.cache,input,sig,y,gc,gs,NULL,NULL,-1,s->bias,0);
 float y0[256];memcpy(y0,y,1024);
 const uint8_t*gap=s->back.cache+1964;const uint8_t*ct=s->bias;
 e_extra_emit_only(ct,gap,input,y);
 extra_ascii_o_emit_only(gap+88,y);
 float mid_hi[128];const float*hi=y+128;
 if(input>=128){memcpy(mid_hi,y+128,512);hi=mid_hi;extra_h_emit_only(&s->back,y);}
 int pred=top(y);
 ec_n++;
 int commit=fast_surprise_gate(y,hi,pred);
 if(!commit){ec_skip++;}
 else{adaptive400n_commit_rare(s,input,pred,y0);}
 return pred;
}

static __attribute__((noinline)) void backbone(const PackedWeights*w,State400*s,const uint8_t*in,int k,int tail,Batch*ws,uint64_t*dense,MidRec*mid,int jm,MidRec*first,MidRec*third,int jt){
 uint8_t h[9];memcpy(h,s->back.cache+TABLE,9);
 for(int t=0;t<k;t++){stem4(w,h,in[t],tail,ws->x[t]);h[0]=h[1];h[1]=h[2];h[2]=h[3];h[3]=in[t];if(h[4]<4)h[4]++;}
 for(int l=0;l<4;l++){const PackedBlock*b=&w->block[l];for(int t=0;t<k;t++)norm924(ws->x[t],b->norm1,ws->n[t]);
  mv4(w,l*4,ws->n,192,PR(ws),624,156,48,b->pb,k,dense);
  for(int t=0;t<k;t++){RecInput r;float read[48];project_rec(&s->back,l,PR(ws)[t],&r,read);memcpy(PR(ws)[t],read,192);if(mid && t+1==jm){if(l<2)memcpy(mid->lower[l],s->back.lower[l],sizeof(mid->lower[l]));else memcpy(mid->upper[l-2],s->back.upper[l-2],sizeof(mid->upper[l-2]));}if(first && t==0){if(l<2)memcpy(first->lower[l],s->back.lower[l],sizeof(first->lower[l]));else memcpy(first->upper[l-2],s->back.upper[l-2],sizeof(first->upper[l-2]));}if(third && t+1==jt){if(l<2)memcpy(third->lower[l],s->back.lower[l],sizeof(third->lower[l]));else memcpy(third->upper[l-2],s->back.upper[l-2],sizeof(third->upper[l-2]));}}
  mv4(w,l*4+1,PR(ws),624,ws->n,192,48,48,NULL,k,dense);
  for(int t=0;t<k;t++){for(int i=0;i<48;i++)ws->x[t][i]+=ws->n[t][i];norm924(ws->x[t],b->norm2,ws->n[t]);}
  up_gate(w,l*4+2,ws,k,dense);mv4(w,l*4+3,FF(ws),704,ws->n,192,48,176,NULL,k,dense);
  for(int t=0;t<k;t++)for(int i=0;i<48;i++)ws->x[t][i]+=ws->n[t][i];}
 for(int t=0;t<k;t++)norm924(ws->x[t],w->norm,ws->n[t]);
}
static __attribute__((noinline)) void head_tiles(const PackedWeights*w,Batch*ws,int k,uint64_t*dense){
 if(dense)++*dense;const uint8_t*p=(const uint8_t*)w+w->offsets[16];float row[48];
 for(int tile=0;tile<256;tile+=16)for(int i=tile;i<tile+16;i++){decode48(p+52*i,row);for(int t=0;t<k;t++)HEAD(ws)[t][i]=dot924(row,ws->n[t],48)+0.f;}
}
static __attribute__((noinline)) void batch4(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,const uint8_t*targets,float*z,int k,int tail,int32_t*shadow,stats*m,Batch*ws,uint64_t*dense){
 backbone(w,s,in,k,tail,ws,dense,NULL,0,NULL,NULL,0);head_tiles(w,ws,k,dense);
 for(int t=0;t<k;t++){float *y=HEAD(ws)[t];uint16_t sig[2]={band(ws->n[t],Q),band(ws->n[t],Q+768)};step_cache(s->back.cache,in[t],sig,y,w->gc,w->gs,shadow,m,targets[t],s->bias,0);adaptive400n(s,in[t],targets[t],y,1);if(z && z+256*t!=y)memcpy(z+256*t,y,1024);}
}
static __attribute__((noinline)) int teacher_emit(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,const uint8_t*targets,float*z,int n,int32_t*shadow,stats*m,int br,int ri){LOCAL_BATCH(K);for(int t=0;t<n;t+=K){int k=n-t<K?n-t:K;ws.work=z+256*t;batch4(w,s,Q,in+t,targets+t,z+256*t,k,(br&1)&&ri==br-1,shadow,m,&ws,NULL);}return 0;}
static __attribute__((noinline)) int teacher_noemit(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,const uint8_t*targets,int n,int32_t*shadow,stats*m,int br,int ri){LOCAL_BATCH(NULL_K);float buf[NULL_K*256];ws.work=buf;for(int t=0;t<n;t+=NULL_K){int k=n-t<NULL_K?n-t:NULL_K;batch4(w,s,Q,in+t,targets+t,NULL,k,(br&1)&&ri==br-1,shadow,m,&ws,NULL);}return 0;}
int full_run_layout(const PackedWeights*w,void*s,int mode,const float*Q,const uint8_t*in,const uint8_t*targets,float*z,int n,int32_t*shadow,stats*m,int br,int ri){if(mode||w->format!=8||n<0||!targets||br<1||ri<0||ri>=br)return -1;begin();int ret=z?teacher_emit(w,s,Q,in,targets,z,n,shadow,m,br,ri):teacher_noemit(w,s,Q,in,targets,n,shadow,m,br,ri);end();return ret;}
static int draft(uint8_t*b,uint8_t byte){uint8_t*h=b+TABLE;uint16_t a[4];int ac=ck(h,a);int miss=!lookup(b,a,ac,0,NULL,NULL,NULL);admit(b,a,ac,0,byte,miss,NULL);h[0]=h[1];h[1]=h[2];h[2]=h[3];h[3]=byte;if(h[4]<4)h[4]++;ac=ck(h,a);sparse sp={0};lookup(b,a,ac,0,&sp,NULL,NULL);if(!sp.n)return -1;int ix=0;for(int i=1;i<sp.n;i++)if(sp.raw[i]>sp.raw[ix]||(sp.raw[i]==sp.raw[ix]&&sp.id[i]<sp.id[ix]))ix=i;
#if DYNAMIC
 /* Frozen rule: a unique winner and total contiguous-cache evidence at least log(8), the maximum single-slot confidence. */
 if(sp.raw[ix]<conf[1][7])return -2;for(int i=0;i<sp.n;i++)if(i!=ix&&sp.raw[i]==sp.raw[ix])return -2;
#endif
 return sp.id[ix];}



/* Split verifier and repair lifetimes. Only exact post-input recurrence is
 * retained. The live cache and adaptive tail remain committed. */
typedef struct {int rejected,base;uint8_t live_header[9];} Recovery;
static __attribute__((noinline)) int verify400f(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,int k,uint8_t*out,uint64_t*tele,Batch*ws,int force_j,Recovery*repair,uint64_t*detail){
 MidRec anchor,mid;
#if TRIPLE
 MidRec third;
#endif
 MidRec *chosen=&anchor;uint8_t anchor_header[9];int jm=k>=3?2:0,jt=TRIPLE&&k>=4?3:0,base=0;uint64_t dense=0;/* No tail journal: only verified positions commit. */
 backbone(w,s,in,k,1,ws,&dense,jm?&mid:NULL,jm,&anchor,
#if TRIPLE
 jt?&third:NULL,jt
#else
 NULL,0
#endif
 );head_tiles(w,ws,k,&dense);
 int used=0,rejected=0;
 for(int j=0;j<k;j++){
  float*y=HEAD(ws)[j];uint16_t sig[2]={band(ws->n[j],Q),band(ws->n[j],Q+768)};
  int pred=greedy_cache_n(s,in[j],sig,y,w->gc,w->gs);out[j]=(uint8_t)pred;used++;
  if(j==0){memcpy(anchor_header,s->back.cache+TABLE,9);base=1;chosen=&anchor;}
  if(jm && j+1==jm){memcpy(anchor_header,s->back.cache+TABLE,9);base=jm;chosen=&mid;}
#if TRIPLE
  if(jt && j+1==jt){memcpy(anchor_header,s->back.cache+TABLE,9);base=jt;chosen=&third;}
#endif
  if((j+1<k&&pred!=in[j+1])||j==force_j){rejected=1;break;}
  if(j+1<k)tele[1]++;
 }
 repair->rejected=rejected;repair->base=base;
 if(rejected){int r=used-base;memcpy(repair->live_header,s->back.cache+TABLE,9);memcpy(&s->back,chosen,sizeof(*chosen));memcpy(s->back.cache+TABLE,anchor_header,9);tele[5]+=r;tele[6]+=4*r;tele[9]++;for(int t=base;t<used;t++)tele[12]+=(in[t]>=128);tele[13]+=base>1;tele[14]+=base;tele[15]+=base==1;tele[16]+=r==0&&base==1;tele[17]+=r==0&&base>1;if(detail){detail[0]+=r==0&&base==2;detail[1]+=r==0&&base==3;detail[2]+=base==2;detail[3]+=base==3;}}
 tele[8]+=dense;tele[0]++;tele[2]+=k;tele[3]+=used;tele[4]+=k-1;return used;
}
static __attribute__((noinline)) void repair_core(const PackedWeights*w,State400*s,const uint8_t*in,int used,Batch*ws,Recovery*rp,uint64_t*tele){if(!rp->rejected)return;int r=used-rp->base;uint64_t dense=0;if(r>0)backbone(w,s,in+rp->base,r,1,ws,&dense,NULL,0,NULL,NULL,0);memcpy(s->back.cache+TABLE,rp->live_header,9);tele[7]+=dense;}
static __attribute__((noinline)) void repair_emit(const PackedWeights*w,State400*s,const uint8_t*in,int used,Batch*ws,Recovery*rp,uint64_t*tele){float tmp[K*176];ws->work=tmp;repair_core(w,s,in,used,ws,rp,tele);}
static __attribute__((always_inline)) inline int greedy_loop(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,float*logits,int n,uint64_t*tele,int limit,float*scratch,int emit,uint64_t*detail,Batch ws){
 int done=0;uint8_t cur=first;
 while(done<n){uint8_t in[K]={cur};int k=1;uint8_t*cache=(uint8_t*)ws.x;memcpy(cache,s->back.cache,CACHE);
  while(k<limit&&k<n-done){int d=draft(cache,in[k-1]);if(d<0){tele[d==-2?10:11]++;break;}in[k++]=(uint8_t)d;}
  ws.work=emit?logits+256*done:scratch;Recovery rp;int used=verify400f(w,s,Q,in,k,out+done,tele,&ws,-1,&rp,detail);
  if(rp.rejected){if(used==rp.base)memcpy(s->back.cache+TABLE,rp.live_header,9);else if(emit)repair_emit(w,s,in,used,&ws,&rp,tele);else repair_core(w,s,in,used,&ws,&rp,tele);}
  done+=used;cur=out[done-1];}
 return 0;
}
static __attribute__((noinline)) int greedy_emit(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,float*logits,int n,uint64_t*tele,int limit,uint64_t*detail){LOCAL_BATCH(K);return greedy_loop(w,s,Q,first,out,logits,n,tele,limit,NULL,1,detail,ws);}
static __attribute__((noinline)) int greedy_noemit(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,int n,uint64_t*tele,int limit,uint64_t*detail){LOCAL_BATCH(NULL_K);float scratch[NULL_K*256];return greedy_loop(w,s,Q,first,out,NULL,n,tele,limit<NULL_K?limit:NULL_K,scratch,0,detail,ws);}
static __attribute__((noinline)) int greedy_dispatch(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,float*logits,int n,uint64_t*tele,int limit,uint64_t*detail){if(limit<1||limit>K||n<0||w->format!=8)return -1;begin();int ret=logits?greedy_emit(w,s,Q,first,out,logits,n,tele,limit,detail):greedy_noemit(w,s,Q,first,out,n,tele,limit,detail);end();return ret;}
int greedy400(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,float*logits,int n,uint64_t*tele,int limit){return greedy_dispatch(w,s,Q,first,out,logits,n,tele,limit,NULL);}
int greedy_shd(const PackedWeights*w,State400*s,const float*Q,uint8_t first,uint8_t*out,float*logits,int n,uint64_t*tele,int limit){return greedy_dispatch(w,s,Q,first,out,logits,n,tele,limit,tele+18);}
static __attribute__((noinline)) int force_core(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,uint8_t*out,float*z,int j,uint64_t*tele,uint64_t*detail){if(j<0||j>=K||!z)return -1;LOCAL_BATCH(K);ws.work=z;begin();Recovery rp;int used=verify400f(w,s,Q,in,K,out,tele,&ws,j,&rp,detail);if(rp.rejected){if(used==rp.base)memcpy(s->back.cache+TABLE,rp.live_header,9);else repair_emit(w,s,in,used,&ws,&rp,tele);}end();return used;}
int force400f(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,uint8_t*out,float*z,int j,uint64_t*tele){return force_core(w,s,Q,in,out,z,j,tele,NULL);}
int force_shd(const PackedWeights*w,State400*s,const float*Q,const uint8_t*in,uint8_t*out,float*z,int j,uint64_t*tele){return force_core(w,s,Q,in,out,z,j,tele,tele+18);}
size_t audit400d(int i){switch(i){case 0:return sizeof(State400);case 1:return sizeof(Batch);case 2:return K*48*sizeof(float);case 3:return K*48*sizeof(float);case 4:return K*176*4;case 5:return K*256*4;case 6:return NULL_K*256*4;case 7:return sizeof(Recovery);default:return 0;}}
size_t audit400f(int i){return i==0?sizeof(MidRec):i==1?sizeof(State400)-sizeof(MidRec):i==2?sizeof(State400):0;}
size_t journal400i(void){return 0;}
