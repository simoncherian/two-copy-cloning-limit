// Fast parts of the solver: canonical moments, gather/scatter between moments and symmetry blocks.
// Compile (add -DLONGWORDS -o core_long.so for words of 9 or 10 letters): clang++ -O3 -march=native -ffast-math -fhonor-nans -std=c++17 -shared -fPIC core.cpp -o core.so -lpthread
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <unordered_map>
#include <functional>
using K=uint64_t; typedef int32_t I;
static const int PA[4]={15,12,3,0},PB[4]={0,3,12,15},SX[4]={0,2,1,3};
static inline bool an(int i,int j){return i&&j&&i!=j;}
static int8_t EP[16][16]; static struct Init{Init(){for(int u=0;u<16;u++)for(int v=0;v<16;v++)EP[u][v]=(an(u>>2,v>>2)^an(u&3,v&3))?-1:1;}} init_;
struct W{int x,y,na,nb;uint8_t a[12],b[12];};
static inline int chg(const uint8_t*w,int n){int c=0;for(int i=0;i<n;i++)c^=w[i];return c&15;}
static void par(int64_t n,int nt,const std::function<void(int64_t,int)>&f,int64_t chunk=1){std::atomic<int64_t>next{0};std::vector<std::thread>t;for(int k=0;k<nt;k++)t.emplace_back([&,k]{for(;;){int64_t i=next.fetch_add(chunk);if(i>=n)return;for(int64_t j=i;j<std::min(n,i+chunk);j++)f(j,k);}});for(auto&z:t)z.join();}
// key: x,y (4 bits) na (4) nb (4) then up to 8 letters of 6 bits, left aligned
static inline K pack(int x,int y,int na,int nb){return (K)x<<62|(K)y<<60|(K)na<<56|(K)nb<<52;}
#ifdef LONGWORDS
// words of up to 10 letters: 5 bits per letter (each player has 21 letters). Keys differ from the short layout, so saved moment lists cannot be mixed.
static int8_t LC[2][64]; static struct Init2{Init2(){for(int p=0;p<2;p++){int n=0;for(int l=0;l<64;l++){int u=l&15,m=p?PB[l>>4]:PA[l>>4];LC[p][l]=(u&&(u&m)==u)?n++:-1;}}}} init2_;
#endif
static void canon(const W&w,K&key,int&sgn){
    int ca=chg(w.a,w.na),cb=chg(w.b,w.nb);
    if(w.x==w.y&&((!w.na&&(cb&PA[w.x]))||(!w.nb&&(ca&PB[w.x])))){key=0;sgn=0;return;}
    int fl=EP[ca][cb]; K best=~(K)0; int bs=0; bool clash=false;
    for(int z=0;z<8;z++){
        bool pl=z&1,sl=z&2,rv=z&4; const uint8_t*A=pl?w.b:w.a,*B=pl?w.a:w.b; int na=pl?w.nb:w.na,nb=pl?w.na:w.nb;
        auto q=[&](int x){if(pl)x=3-x;return sl?SX[x]:x;}; int x=q(w.x),y=q(w.y); if(rv)std::swap(x,y);
        K k=pack(x,y,na,nb); int n1[4]={0,0,0,0},n2[4]={0,0,0,0},c1=0,c2=0,sh=46;
#ifdef LONGWORDS
        sh=47;
#endif
        auto put=[&](int l,int side){int u=(l>>2)&3,v=l&3;if(sl)std::swap(u,v);if(u){if(!n1[u])n1[u]=++c1;u=n1[u];}if(v){if(!n2[v])n2[v]=++c2;v=n2[v];}
#ifdef LONGWORDS
            k|=(K)LC[side][16*q(l>>4)+4*u+v]<<sh;sh-=5;};
#else
            k|=(K)(16*q(l>>4)+4*u+v)<<sh;sh-=6;};
#endif

        for(int i=0;i<na;i++)put(A[rv?na-1-i:i],0); for(int i=0;i<nb;i++)put(B[rv?nb-1-i:i],1);
        int s=(pl!=rv)?fl:1; if(k<best){best=k;bs=s;clash=false;}else if(k==best&&s!=bs)clash=true;
    }
    key=best;sgn=clash?0:bs;
}
static inline int join(uint8_t*o,const uint8_t*a,int na,const uint8_t*c,int nc){int n=0;for(int i=na-1;i>=0;i--)o[n++]=a[i];int j=0;while(j<nc&&n&&(o[n-1]>>4)==(c[j]>>4)){int p=(o[n-1]^c[j])&15;n--;if(p){o[n]=(c[j]&48)|p;n++;j++;break;}j++;}for(;j<nc;j++)o[n++]=c[j];return n;}
static int edge(W&w){ // boundary rules ; returns the sign
    int s=1; if(w.na&&(w.a[0]>>4)==w.x){memmove(w.a,w.a+1,--w.na);} if(w.nb&&(w.b[w.nb-1]>>4)==w.y)w.nb--;
    if(w.na&&(w.a[w.na-1]>>4)==w.y){s*=EP[w.a[w.na-1]&15][chg(w.b,w.nb)];w.na--;} if(w.nb&&(w.b[0]>>4)==w.x){s*=EP[chg(w.a,w.na)][w.b[0]&15];memmove(w.b,w.b+1,--w.nb);} return s;}
struct Row{int x,na,nb;uint8_t a[8],b[8];};
static void entry(const Row&u,const Row&v,K&k,int&s){W w;w.x=u.x;w.y=v.x;w.na=join(w.a,u.a,u.na,v.a,v.na);w.nb=join(w.b,u.b,u.nb,v.b,v.nb);int e=EP[chg(u.b,u.nb)][chg(w.a,w.na)];e*=edge(w);canon(w,k,s);s*=e;}
static Row rd(const uint8_t*p){Row r;r.x=p[0];r.na=p[1];r.nb=p[2];memcpy(r.a,p+3,r.na);memcpy(r.b,p+3+r.na,r.nb);return r;}
extern "C" {
// rows: 12 bytes each (x,na,nb,letters). R representatives and their 144 images with signs ; keys and signs for pairs r<=s
void entries(const uint8_t*rep,const uint8_t*img,const int8_t*isg,int64_t np,const I*pr,const I*ps,K*key,int8_t*sg,int nt){
    par(np,nt,[&](int64_t i,int){Row u=rd(rep+12*pr[i]);for(int g=0;g<144;g++){int64_t j=(int64_t)ps[i]*144+g;Row v=rd(img+12*j);int s;entry(u,v,key[i*144+g],s);sg[i*144+g]=s*isg[j];}},64);}
// canonical form of arbitrary words: 16 bytes (x,y,na,nb,letters)
void canons(const uint8_t*w,int64_t n,K*key,int8_t*sg,int nt){par(n,nt,[&](int64_t i,int){const uint8_t*p=w+16*i;W z;z.x=p[0];z.y=p[1];z.na=p[2];z.nb=p[3];memcpy(z.a,p+4,z.na);memcpy(z.b,p+4+z.na,z.nb);int e=edge(z),s;canon(z,key[i],s);sg[i]=s*e;},1024);}
// index of each key in the sorted list u ; -1 when missing
void lookup(const K*key,int64_t n,const K*u,int64_t m,I*id,int nt){par((n+4095)/4096,nt,[&](int64_t c,int){for(int64_t i=c*4096;i<std::min(n,(c+1)*4096);i++){auto p=std::lower_bound(u,u+m,key[i]);id[i]=(p<u+m&&*p==key[i])?(I)(p-u):-1;}},4);}
// dense table of moments <u,v> for two lists of rows (12 bytes each), values read from y ; words that are not in the list give nan, and their number is returned
int64_t gram(const uint8_t*A,int64_t na,const uint8_t*B,int64_t nb,const K*u,int64_t m,const double*y,double*out,int nt){std::atomic<int64_t>miss{0};
    par(na,nt,[&](int64_t i,int){Row r=rd(A+12*i);int64_t bad=0;for(int64_t j=0;j<nb;j++){Row v=rd(B+12*j);K k;int s;entry(r,v,k,s);double t=0;if(s){auto p=std::lower_bound(u,u+m,k);if(p<u+m&&*p==k)t=s*y[p-u];else{bad++;t=__builtin_nan("");}}out[i*nb+j]=t;}miss+=bad;},8);return miss;}
// blocks -> layout: for irrep k of dimension d[k], rows of orbit r occupy off[k][r]..off[k][r+1] ; A[k][r] is d x mult (column major by mult), already scaled
// idx: moment index for T_{rs}[g] (pairs r<=s), signed as +-(id+1), 0 for zero. rho: 144 x 144, columns run over irreps, then d*d entries (row major)
struct Plan{int R,nk;const I*pr,*ps;int64_t np;const I*idx;const double*rho;const I*d,*n;const I*off;const double*A;const int64_t*aoff;const int64_t*boff;};
void apply(const Plan*P,const double*y,double*B,int nt){ // B: all blocks, column major n x n, full symmetric
    par(P->np,nt,[&](int64_t i,int){double T[144],H[144];const I*id=P->idx+144*i;for(int g=0;g<144;g++)T[g]=id[g]>0?y[id[g]-1]:id[g]<0?-y[-id[g]-1]:0.;
        for(int c=0;c<144;c++)H[c]=0;for(int g=0;g<144;g++){double t=T[g];if(t==0)continue;const double*r=P->rho+144*g;for(int c=0;c<144;c++)H[c]+=t*r[c];}
        int r=P->pr[i],s=P->ps[i];const double*h=H;for(int k=0;k<P->nk;k++){int d=P->d[k];const I*o=P->off+(int64_t)k*(P->R+1);int mr=o[r+1]-o[r],ms=o[s+1]-o[s];const double*Ar=P->A+P->aoff[(int64_t)k*P->R+r],*As=P->A+P->aoff[(int64_t)k*P->R+s];int n=P->n[k];double*X=B+P->boff[k];
            for(int b=0;b<ms;b++){double v[8];for(int e=0;e<d;e++){double t=0;for(int f=0;f<d;f++)t+=h[e*d+f]*As[b*d+f];v[e]=t;}for(int a=0;a<mr;a++){double t=0;for(int e=0;e<d;e++)t+=Ar[a*d+e]*v[e];X[(int64_t)(o[s]+b)*n+o[r]+a]=t;X[(int64_t)(o[r]+a)*n+o[s]+b]=t;}}
            h+=d*d;}},16);}
void adjoint(const Plan*P,const double*B,double*y,int64_t ny,int nt){ // y = sum over the full matrix space, blocks weighted by their dimension
    std::vector<std::vector<double>>loc(nt);for(auto&l:loc)l.assign(ny,0.);
    par(P->np,nt,[&](int64_t i,int w){double H[144];int r=P->pr[i],s=P->ps[i];double*h=H;for(int k=0;k<P->nk;k++){int d=P->d[k];const I*o=P->off+(int64_t)k*(P->R+1);int mr=o[r+1]-o[r],ms=o[s+1]-o[s];const double*Ar=P->A+P->aoff[(int64_t)k*P->R+r],*As=P->A+P->aoff[(int64_t)k*P->R+s];int n=P->n[k];const double*X=B+P->boff[k];double f=(r==s?1.:2.)*d;
            for(int e=0;e<d*d;e++)h[e]=0;for(int b=0;b<ms;b++){double v[8]={0};for(int a=0;a<mr;a++){double t=X[(int64_t)(o[s]+b)*n+o[r]+a]*f;for(int e=0;e<d;e++)v[e]+=t*Ar[a*d+e];}for(int e=0;e<d;e++)for(int q=0;q<d;q++)h[e*d+q]+=v[e]*As[b*d+q];}
            h+=d*d;}
        const I*id=P->idx+144*i;double*Y=loc[w].data();for(int g=0;g<144;g++){if(!id[g])continue;const double*q=P->rho+144*g;double t=0;for(int c=0;c<144;c++)t+=q[c]*H[c];if(id[g]>0)Y[id[g]-1]+=t;else Y[-id[g]-1]-=t;}},16);
    par((ny+8191)/8192,nt,[&](int64_t c,int){for(int64_t j=c*8192;j<std::min(ny,(c+1)*8192);j++){double t=0;for(auto&l:loc)t+=l[j];y[j]=t;}},4);}
// ---- vector work of the accelerator, in chunks that fit the cache
static const int64_t CH=8192;
#define CHUNKS(n) par(((n)+CH-1)/CH,nt,[&](int64_t c_,int w_){int64_t lo=c_*CH,hi=std::min((int64_t)(n),lo+CH);
#define END },8);
void lin(int64_t n,int k,const double*co,const double*const*in,double*out,int nt){CHUNKS(n) double b[CH];for(int64_t j=0;j<hi-lo;j++)b[j]=0;for(int a=0;a<k;a++){const double*v=in[a]+lo;double t=co[a];for(int64_t j=0;j<hi-lo;j++)b[j]+=t*v[j];}memcpy(out+lo,b,(hi-lo)*8);END}
double wdot(int64_t n,const double*w,const double*a,const double*b,int nt){std::vector<double>s(8*nt,0.);CHUNKS(n) double t=0;for(int64_t j=lo;j<hi;j++)t+=w[j]*a[j]*b[j];s[8*w_]+=t;END double r=0;for(int i=0;i<nt;i++)r+=s[8*i];return r;}
void push(int64_t n,const double*W,const double*W0,const double*g,const double*g0,float*Z,float*G,int nt){CHUNKS(n) for(int64_t j=lo;j<hi;j++){double d=g[j]-g0[j];G[j]=(float)d;Z[j]=(float)(d+W[j]-W0[j]);}END}
void dots(int64_t n,int k,const float*const*G,const double*w,const double*g,const float*gf,double*out,int nt){std::vector<double>s((size_t)(k+8)*nt,0.);CHUNKS(n) double b[CH];if(g)for(int64_t j=lo;j<hi;j++)b[j-lo]=w[j]*g[j];else for(int64_t j=lo;j<hi;j++)b[j-lo]=w[j]*gf[j];for(int a=0;a<k;a++){const float*v=G[a]+lo;double t=0;for(int64_t j=0;j<hi-lo;j++)t+=b[j]*v[j];s[(size_t)w_*(k+8)+a]+=t;}END for(int a=0;a<k;a++){out[a]=0;for(int i=0;i<nt;i++)out[a]+=s[(size_t)i*(k+8)+a];}}
void mix(int64_t n,int k,const double*x,const float*const*Z,double*N,int nt){CHUNKS(n) for(int a=0;a<k;a++){const float*v=Z[a]+lo;double t=x[a];double*o=N+lo;for(int64_t j=0;j<hi-lo;j++)o[j]-=t*v[j];}END}
}
