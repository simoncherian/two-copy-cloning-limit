"""Build the symmetry-reduced problem for a chosen list of row orbits."""
import numpy as np, ctypes as C, time, os
from words import *
lib=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),os.environ.get('CORE','core.so')))
LONG='long' in os.environ.get('CORE','')
NT=int(os.environ.get('NT','14'))
ptr=lambda a: a.ctypes.data_as(C.c_void_p)
_e=np.array([[1,-1,0],[1,1,-2]],float)
_e/=np.linalg.norm(_e,axis=1)[:,None]

def s3(kind,p):
    M=np.zeros((3,3))
    for i in (1,2,3):
        M[p[i]-1,i-1]=1
    return np.eye(1) if kind=='t' else np.array([[np.linalg.det(M)]]) if kind=='s' else _e@M@_e.T

def irreps():
    """real orthogonal irreps of the group of order 144, as arrays (144,d,d), for h = player^t slot^s relabel(p,q)"""
    out={}
    for a,b in (('t','t'),('s','s'),('e','e'),('t','s'),('t','e'),('s','e')):
        for sl in ((1,-1) if a==b else (0,)):
            for pl in (1,-1):
                Rs=[]
                for i,j,s,t in GRP:
                    A=np.kron(s3(a,S3[i]),s3(b,S3[j]))
                    da,db=len(s3(a,S3[0])),len(s3(b,S3[0]))
                    if a==b:
                        F=np.zeros((da*db,da*db))
                        for u in range(da):
                            for v in range(db):
                                F[v*da+u,u*db+v]=1
                        X=(sl*F if s else np.eye(da*db))@A
                    else:
                        # second copy sees the swapped pair
                        n=da*db
                        B=np.kron(s3(a,S3[j]),s3(b,S3[i]))
                        X=np.zeros((2*n,2*n))
                        X[:n,:n]=A
                        X[n:,n:]=B
                        if s:
                            X=np.roll(np.eye(2*n),n,0)@X
                    Rs.append(X*(pl if t else 1))
                out[a+b+('+' if sl==1 else '-' if sl==-1 else '')+('P' if pl==1 else 'M')]=np.array(Rs)
    return out

class Plan(C.Structure):
    _fields_=[('R',C.c_int),('nk',C.c_int),('pr',C.c_void_p),('ps',C.c_void_p),('np',C.c_int64),('idx',C.c_void_p),('rho',C.c_void_p),('d',C.c_void_p),('n',C.c_void_p),('off',C.c_void_p),('A',C.c_void_p),('aoff',C.c_void_p),('boff',C.c_void_p)]

def enc(r):
    return bytes([r[0],len(r[1]),len(r[2]),*r[1],*r[2]]).ljust(12,b'\0')

class Problem:
    def __init__(s,O,log=lambda *a:None,th=1.):
        # row scaling: one factor per letter
        t=time.time()
        s.O=O
        s.t=np.array([th**(len(r[1])+len(r[2])) for r,_ in O])
        R=s.R=len(O)
        irr=irreps()
        s.names=list(irr)
        s.d=np.array([irr[k].shape[1] for k in s.names],np.int32)
        rep=np.frombuffer(b''.join(enc(r) for r,_ in O),np.uint8).copy()
        img=np.frombuffer(b''.join(enc(v) for _,im in O for v,_ in im),np.uint8).copy()
        isg=np.array([g for _,im in O for _,g in im],np.int8)
        s.pr,s.ps=[v.astype(np.int32) for v in np.triu_indices(R)]
        n=len(s.pr)
        key=np.empty(n*144,np.uint64)
        sg=np.empty(n*144,np.int8)
        lib.entries(ptr(rep),ptr(img),ptr(isg),C.c_int64(n),ptr(s.pr),ptr(s.ps),ptr(key),ptr(sg),NT)
        s.mask(sg)
        log('entries',len(key),'%.1fs'%(time.time()-t))
        s.key=np.unique(np.concatenate([np.unique(c[g!=0]) for c,g in zip(np.array_split(key,16),np.array_split(sg,16))]))
        s.m=len(s.key)
        id=np.empty(n*144,np.int32)
        lib.lookup(ptr(key),C.c_int64(len(key)),ptr(s.key),C.c_int64(s.m),ptr(id),NT)
        id+=1
        id*=sg
        s.idx=id
        del key,sg
        log('moments',s.m,'%.1fs'%(time.time()-t))
        s.size=np.array([len({v for v,_ in im}) for _,im in O])
        s.setD()
        s.rho=np.concatenate([irr[k].reshape(144,-1) for k in s.names],1).copy()
        A=[]
        ao=[]
        off=[]
        pos=0
        for k in s.names:
            o=[0]
            for tr,(r,im) in zip(s.t,O):
                st=[(g,sg) for g,(v,sg) in enumerate(im) if v==r]
                Q=sum(sg*irr[k][g] for g,sg in st)/len(st)
                u,z,_=np.linalg.svd(Q)
                m=int(round(z.sum()))
                a=u[:,:m]
                a=(Q@a)/len(st)**.5*tr
                ao.append(pos)
                A.append(a.T.ravel())
                pos+=a.size
                o.append(o[-1]+m)
            off.append(o)
        s.off=np.array(off,np.int32)
        s.n=s.off[:,-1].copy()
        s.A=np.concatenate(A+[np.zeros(1)])
        s.aoff=np.array(ao,np.int64)
        s.boff=np.concatenate([[0],np.cumsum(s.n.astype(np.int64)**2)]).astype(np.int64)
        s.nB=int(s.boff[-1])
        s.plan=Plan(R,len(s.names),*(C.cast(ptr(v),C.c_void_p) for v in (s.pr,s.ps)),n,*(C.cast(ptr(v),C.c_void_p) for v in (s.idx,s.rho,s.d,s.n,s.off,s.A,s.aoff,s.boff)))
        log('blocks',dict(zip(s.names,s.n.tolist())),'%.1fs'%(time.time()-t))
        s.e00,s.e01=[int(np.searchsorted(s.key,np.uint64(k))) for k in s.keys([(0,0,(),()),(1,1,(),())])[0]]
        c=np.zeros(s.m)
        for x in range(4):
            for y in range(4):
                k,g=s.keys([(x,y,(),())])
                c[np.searchsorted(s.key,k[0])]+=g[0]
        s.c=c
        # weight of the block inner product
        s.w=np.repeat(s.d.astype(float),s.n.astype(np.int64)**2)
    # a variant of the problem can remove entries here
    def mask(s,sg):
        pass

    def setD(s):
        w=np.where(s.pr==s.ps,1.,2.)*s.size[s.pr]*s.size[s.ps]/144*(s.t[s.pr]*s.t[s.ps])**2
        s.D=np.zeros(s.m+1)
        n=len(s.pr)
        for c in range(0,n,20000):
            s.D+=np.bincount(np.abs(s.idx[c*144:(c+20000)*144]),np.repeat(w[c:c+20000],144),minlength=s.m+1)
        s.D=s.D[1:]

    def rescale(s,t):
        """change the row scaling to t (one number per orbit) ; returns the factor for each block row"""
        q=t/s.t
        f=[np.repeat(q,np.diff(s.off[k])) for k in range(len(s.names))]
        for k in range(len(s.names)):
            for r in range(s.R):
                i=s.aoff[k*s.R+r]
                s.A[i:i+s.d[k]*(s.off[k,r+1]-s.off[k,r])]*=q[r]
        s.t=t.copy()
        s.setD()
        return f

    def keys(s,ws):
        b=np.frombuffer(b''.join(bytes([x,y,len(a),len(c),*a,*c]).ljust(16,b'\0') for x,y,a,c in ws),np.uint8).copy()
        return canons(b.reshape(-1,16))

    def L(s,y):
        B=np.empty(s.nB)
        y=np.ascontiguousarray(y)
        lib.apply(C.byref(s.plan),ptr(y),ptr(B),NT)
        return B

    def Lt(s,B):
        y=np.empty(s.m)
        lib.adjoint(C.byref(s.plan),ptr(B),ptr(y),C.c_int64(s.m),NT)
        return y

    def blk(s,B,k):
        return B[s.boff[k]:s.boff[k+1]].reshape(s.n[k],s.n[k])

def canons(b):
    b=np.ascontiguousarray(b)
    k=np.empty(len(b),np.uint64)
    g=np.empty(len(b),np.int8)
    lib.canons(ptr(b),C.c_int64(len(b)),ptr(k),ptr(g),NT)
    return k,g
LTAB=[[l for l in range(64) if l&15 and (l&15)&int(P_[l>>4])==l&15] for P_ in (PA,PB)]

def unpack(k):
    na,nb=(k>>56)&15,(k>>52)&15
    l=[LTAB[i>=na][(k>>(47-5*i))&31] for i in range(na+nb)] if LONG else [(k>>(46-6*i))&63 for i in range(na+nb)]
    return k>>62,(k>>60)&3,tuple(l[:na]),tuple(l[na:])
