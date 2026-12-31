"""Splitting method for the reduced problem. Every printed 'limit' is an upper bound rebuilt from the current dual (floating point, but it does not assume convergence)."""
from setup import *
from concurrent.futures import ThreadPoolExecutor
P_w=lambda s: s.P.w
lib.wdot.restype=C.c_double
arr=lambda v: (C.c_void_p*len(v))(*[a.ctypes.data for a in v])

def lin(*t):
    """sum of coefficient times vector, threaded"""
    o=np.empty(len(t[0][1]))
    lib.lin(C.c_int64(len(o)),len(t),ptr(np.array([float(c) for c,_ in t])),arr([v for _,v in t]),ptr(o),NT)
    return o

def wdot(w,a,b):
    return float(lib.wdot(C.c_int64(len(a)),ptr(w),ptr(a),ptr(b),NT))

class Solver:
    def __init__(s,P,rot,log=print):
        s.P=P
        s.rot=rot
        s.Wx=None
        s.free=[]
        s.res=0.
        s.al_=1.
        s.log=log
        s.ex=ThreadPoolExecutor(NT)
        s.order=np.argsort(-P.n)
        x=np.array([r[0] in (1,2) for r,_ in P.O])
        s.mixed=[np.repeat(x,np.diff(P.off[k])) for k in range(len(P.names))]
        s.t2=[np.repeat(P.t**2,np.diff(P.off[k])) for k in range(len(P.names))]
        s.y=np.zeros(P.m)
        s.X=np.zeros(P.nB)
        s.S=np.zeros(P.nB)
        s.sig=1.
        s.it=0
        s.best=9.
        s.W=None
        s.hist=[]
        s.old=None
        s.last=None
        s.mem=0

    def proj(s,v):
        return s.rot(v) if s.rot else v

    def split(s,W):
        """positive part of W, blockwise"""
        out=np.empty_like(W)
        P=s.P
        def f(k):
            n=P.n[k]
            if n==0:
                return
            e,V=np.linalg.eigh(P.blk(W,k))
            q=e>0
            r=int(q.sum())
            A=P.blk(out,k)
            if r<=n-r:
                Z=V[:,q]*np.sqrt(e[q])
                A[...]=Z@Z.T
            else:
                Z=V[:,~q]*np.sqrt(-e[~q])
                A[...]=P.blk(W,k)+Z@Z.T
        list(s.ex.map(f,s.order))
        return out

    def F(s,W,al):
        """one pass of the splitting map: returns its step g. W = X - S/sigma holds both the moment side (positive part X) and the dual side"""
        P=s.P
        s.X=X=s.split(W)
        u=s.proj((P.c/s.sig+P.Lt(lin((2.,X),(-1.,W))))/P.D)
        i,j=P.e00,P.e01
        l=(2*u[i]+2*u[j]-1)/(4/P.D[i]+4/P.D[j])
        u[i]-=2*l/P.D[i]
        u[j]-=2*l/P.D[j]
        s.y=u
        s.Wx=W
        return lin((al,P.L(u)),(-al,X))

    @property
    # dual side of the last pass
    def S(s):
        return s._S if s.Wx is None else lin((s.sig,s.X),(-s.sig,s.Wx))

    @S.setter
    def S(s,v):
        s._S=v
        s.Wx=None

    def nw(s,v):
        return wdot(P_w(s),v,v)**.5

    def step(s,al=1.6):
        """splitting pass with Anderson acceleration over the last s.mem passes, dropped whenever the residual grows"""
        if s.W is None:
            s.W=s.X-s.S/s.sig
            s.hist=[]
        W=s.W
        g=s.F(W,al)
        r=s.nw(g)
        s.al_=al
        s.res=r
        s.it+=1
        N=lin((1.,W),(1.,g))
        if s.mem and s.last and r>2*s.last:
            s.hist=[]
            s.W=N
            s.last=r
            s.old=(W,g)
            return
        if s.mem:
            if s.old is not None:
                Z,G=s.free.pop() if s.free else (np.empty(len(W),np.float32),np.empty(len(W),np.float32))
                lib.push(C.c_int64(len(W)),*map(ptr,(W,s.old[0],g,s.old[1],Z,G)),NT)
                s.hist.append((Z,G,s.it))
                while len(s.hist)>s.mem:
                    h=s.hist.pop(0)
                    s.free.append(h[:2])
                n=len(s.hist)
                A=arr([h[1] for h in s.hist])
                q=np.empty(n)
                lib.dots(C.c_int64(len(W)),n,A,ptr(P_w(s)),None,ptr(G),ptr(q),NT)
                s.gram=getattr(s,'gram',{})
                for h,v in zip(s.hist,q):
                    s.gram[h[2],s.it]=s.gram[s.it,h[2]]=float(v)
            s.old=(W,g)
            s.last=r
            if len(s.hist)>=2:
                n=len(s.hist)
                ids=[h[2] for h in s.hist]
                b=np.empty(n)
                lib.dots(C.c_int64(len(W)),n,arr([h[1] for h in s.hist]),ptr(P_w(s)),ptr(g),None,ptr(b),NT)
                M=np.array([[s.gram[i,j] for j in ids] for i in ids])
                s.gram={k:v for k,v in s.gram.items() if k[0] in ids and k[1] in ids}
                M+=s.reg*np.trace(M)*np.eye(n)
                x=np.linalg.solve(M,b)
                lib.mix(C.c_int64(len(W)),n,ptr(x),arr([h[0] for h in s.hist]),ptr(N),NT)
        s.W=N

    @property
    def rp(s):
        return s.res/s.al_/max(1e-12,s.nw(s.X))

    @property
    def rd(s):
        return s.res*s.sig/max(1e-12,s.nw(s.S))

    def retune(s,f):
        s.W=s.X-s.S/(s.sig*f)
        s.sig*=f
        s.hist=[]
        s.old=None
        s.last=None
        s.gram={}

    def limit(s,S=None):
        """valid upper limits on the score from any positive S, with no outside input: price the leftover terms at 1/2, or absorb them and shift the blocks"""
        P=s.P
        own=S is None and s.Wx is not None
        S=s.S if S is None else S
        f=P.D*s.proj((P.c+P.Lt(S))/P.D)
        i,j=P.e00,P.e01
        r=f.copy()
        r[[i,j]]=0
        A=1/2
        lin=lambda fa,fb: max(fa,fb)/2
        one=lin(f[i],f[j])+A*abs(r).sum()
        t=(f[i]+f[j])/2
        r[i]=f[i]-t
        r[j]=f[j]-t
        Q=S-P.L(r/P.D)
        # one shift for all blocks: only the total over the blocks is fixed by the row lengths, so separate shifts per block would need larger caps
        e=max(0.,-min(s.ex.map(lambda k: np.linalg.eigvalsh(P.blk(Q,k))[0] if P.n[k] else 0.,range(len(P.names)))))
        N=e*P.size*P.t**2
        m=np.array([o[0] in (1,2) for o,_ in P.O])
        a,b=N[~m].sum(),N[m].sum()
        # the first price needs positive blocks, which only the dual side of a pass is sure to have
        two=lin(t+a,t+b)
        s.parts=(one/4,two/4,t/8)
        return (min(one,two) if own else two)/4

    def diag(s,B):
        """mean diagonal entry per orbit, in unscaled units"""
        P=s.P
        o=np.zeros(P.R)
        for k in range(len(P.names)):
            c=np.concatenate([[0],np.cumsum(np.diag(P.blk(B,k)))])
            o+=P.d[k]*(c[P.off[k,1:]]-c[P.off[k,:-1]])
        return o/P.size

    def rescale(s,power=.25,lo=1e-4):
        """balance the two sides: t_r^4 = (dual diagonal)/(moment diagonal) of each orbit, then restart with penalty 1"""
        P=s.P
        S=s.diag(s.S)*P.t**2
        X=s.diag(s.X)/P.t**2
        t=(np.maximum(S,lo*S.max())/np.maximum(X,1e-3))**power
        f=P.rescale(t)
        for k in range(len(P.names)):
            if P.n[k]:
                g=np.outer(f[k],f[k])
                P.blk(s.X,k)[...]*=g
                P.blk(s.S,k)[...]/=g
        s.t2=[np.repeat(P.t**2,np.diff(P.off[k])) for k in range(len(P.names))]
        s.sig=1.
        s.W=s.X-s.S
        s.hist=[]
        s.old=None
        s.last=None
        s.gram={}
        return t

    def dres(s):
        P=s.P
        f=P.D*s.proj((P.c+P.Lt(s.S))/P.D)
        i,j=P.e00,P.e01
        t=(f[i]+f[j])/2
        f[i]-=t
        f[j]-=t
        return float(np.sqrt((f*f/P.D).sum()))/max(1e-12,s.nw(s.S))
    warm=300
    am=0
    reg=1e-10
    al=1.6

    def run(s,sec,every=50,tune=True,upto=10**9):
        t0=time.monotonic()
        P=s.P
        while time.monotonic()-t0<sec and s.it<upto:
            s.step(s.al)
            if tune and s.it%20==0 and s.it<=s.warm:
                q=s.nw(P.L(s.y)-s.X)/max(1e-12,s.nw(s.X))/max(1e-300,s.dres())
                if q>2:
                    s.retune(1.5)
                elif q<1/2:
                    s.retune(1/1.5)
            if s.it==s.warm:
                s.mem=s.am
                s.hist=[]
                s.old=None
                s.last=None
            if s.it%every==0:
                v=s.limit()
                s.best=min(s.best,v)
                s.log('it %d %.0fs value %.9f limit %.9f best %.9f (dual %.9f) rp %.1e rd %.1e sig %.2e'%(s.it,time.monotonic()-t0,P.c@s.y/4,v,s.best,s.parts[2],s.rp,s.rd,s.sig))
        return s.best

if __name__=='__main__':
    import sys
    q=dict(v.split('=') for v in sys.argv[1:])
    lev=int(q.get('lev',2))
    log=lambda *a:print(*a,flush=True)
    O=[o for n in range(lev+1) for o in orbits(n)]
    P=Problem(O,log,float(q.get('th',.3)))
    s=Solver(P,None,log)
    s.warm=int(q.get('warm',300))
    s.run(float(q.get('first',12)),100)
    for _ in range(int(q.get('re',1))):
        t=s.rescale(float(q.get('pow',.25)),float(q.get('lo',1e-4)))
        n=np.array([len(r[1])+len(r[2]) for r,_ in O])
        log('scales',[np.round(np.sort(t[n==i])[[0,(n==i).sum()//2,-1]],4).tolist() for i in range(lev+1)])
        s.warm=s.it+int(q.get('warm2',100))
        s.mem=0
        s.am=int(q.get('mem',0))
        s.reg=float(q.get('reg',1e-10))
        s.al=float(q.get('al',1.6))
        s.sig*=float(q.get('sf',1))
        s.W=s.X-s.S/s.sig
        s.run(float(q.get('sec',12)),100)
