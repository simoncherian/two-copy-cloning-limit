"""Moments of explicit strategies, averaged over all 144 symmetries, for tests: real moments must give positive blocks, never beat a limit, and show whether the feasible set has an interior."""
from setup import *
PAU=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]

def moments(P,UA,UB,g):
    """UA,UB: forward unitaries per question (4,4d,4d); g: accepted vectors (4, 4, 4dA, 4dB) = referee, Alice, Bob, already pulled back."""
    dA,dB=UA.shape[1]//4,UB.shape[1]//4
    op=lambda U,u,d: U.conj().T@np.kron(np.kron(PAU[u>>2],PAU[u&3]),np.eye(d))@U
    LA={16*x+u:op(UA[x],u,dA) for x in range(4) for u in range(1,16) if (u&PA[x])==u}
    LB={16*x+u:op(UB[x],u,dB) for x in range(4) for u in range(1,16) if (u&PB[x])==u}
    RR=[np.kron(PAU[u>>2],PAU[u&3]).conj() for u in range(16)]
    memo={}

    def vec(r):
        if r in memo:
            return memo[r]
        x,a,b=r
        if a:
            v=vec((x,a[1:],b))
            l=a[0]
            w=np.einsum('ij,qjb->qib',LA[l],v)
            o=np.einsum('pq,qib->pib',RR[l&15],w)
        elif b:
            v=vec((x,a,b[1:]))
            l=b[0]
            w=np.einsum('ij,qaj->qai',LB[l],v)
            o=np.einsum('pq,qab->pab',RR[l&15],w)
        else:
            o=g[x]
        memo[r]=o
        return o
    # V[r,g] = image of representative r under g
    V=np.array([[vec(v).ravel()*sg for v,sg in im] for _,im in P.O])
    V=np.concatenate([V.real,V.imag],2)
    look={tuple(LM[g]):g for g in range(144)}
    mul=np.array([[look[tuple(LM[g][LM[h]])] for h in range(144)] for g in range(144)])
    from concurrent.futures import ThreadPoolExecutor
    R=P.R
    F=V.reshape(R*144,-1).T.copy()

    def part(gs):
        t=np.zeros((R,R,144))
        for g in gs:
            t+=(V[:,g]@F).reshape(R,R,144)[:,:,mul[g]]
        return t
    with ThreadPoolExecutor(6) as ex:
        T=sum(ex.map(part,np.array_split(np.arange(144),6)))/144
    T=T[P.pr,P.ps]
    w=np.where(P.pr==P.ps,1.,2.)*P.size[P.pr]*P.size[P.ps]/144*(P.t[P.pr]*P.t[P.ps])**2
    y=np.bincount(np.abs(P.idx),np.sign(P.idx)*(T*w[:,None]).ravel(),minlength=P.m+1)[1:]/P.D
    return y

def stored(folder):
    z=np.load(os.path.join(folder,'best_strategy.npz'))
    I=np.eye(8)
    UA=np.array([I,z['A01'],z['A10'],I])
    UB=np.array([I,z['B01'],z['B10'],I])
    g,v=accepted(UA,UB,best=True)
    return UA,UB,g,v

def accepted(UA,UB,rng=None,best=False):
    """random (or best) accepted vectors for given moves, total squared norm one"""
    n=UA.shape[1]*UB.shape[1]*4
    dA,dB=UA.shape[1]//4,UB.shape[1]//4
    I=np.eye(4)
    J=[]
    for x in range(4):
        x1,x2=x>>1,x&1
        B=np.zeros((4,4*dA,4*dB,4*dA*dB),complex)
        c=0
        # referee bits, then the untested qubits and private spaces
        for i in range(4):
            r1,r2=i>>1,i&1
            for k in range(4*dA*dB):
                k1,k2,ea,eb=k>>1&1 if False else (k//(2*dA*dB)),(k//(dA*dB))%2,(k//dB)%dA,k%dB
                a1,b1=(r1,k1) if x1==0 else (k1,r1)
                a2,b2=(r2,k2) if x2==0 else (k2,r2)
                B[i,(2*a1+a2)*dA+ea,(2*b1+b2)*dB+eb,k]=.5
        J.append(np.einsum('ij,kl,qjlc->qikc',UA[x].conj().T,UB[x].conj().T,B,optimize=True))
    if best:
        N=np.concatenate([j.reshape(n,-1) for j in J],1)
        w,q=np.linalg.eigh(N.conj().T@N)
        c=q[:,-1].reshape(4,-1)
        val=w[-1]/4
    else:
        c=rng.normal(size=(4,4*dA*dB))+1j*rng.normal(size=(4,4*dA*dB))
        c/=np.linalg.norm(c)
        val=None
    return np.array([j@v for j,v in zip(J,c)]),val

def randU(rng,d):
    return np.array([np.linalg.qr(rng.normal(size=(4*d,4*d))+1j*rng.normal(size=(4*d,4*d)))[0] for _ in range(4)])

if __name__=='__main__':
    import sys
    from admm import Solver
    lev=int(sys.argv[1])
    O=[o for n in range(lev+1) for o in orbits(n)]
    P=Problem(O,print)
    rng=np.random.default_rng(0)
    ys=[]
    for n in range(int(sys.argv[2])):
        UA,UB=randU(rng,2),randU(rng,2)
        g,_=accepted(UA,UB,rng)
        y=moments(P,UA,UB,g)
        L=P.L(y)
        ys.append(y)
        if n<3:
            print('norm',2*y[P.e00]+2*y[P.e01],'score %.6f'%(P.c@y/4),'smallest block eigenvalue %.1e'%min(np.linalg.eigvalsh(P.blk(L,k))[0] for k in range(18) if P.n[k]))
    L=P.L(np.mean(ys,0))
    E=[np.linalg.eigvalsh(P.blk(L,k)) for k in range(18)]
    print('worst value of any single moment against its cap %.1e'%max(abs(v).max()-max(v[P.e00],v[P.e01]) for v in ys))
    print('average of',len(ys),'strategies: smallest eigenvalues per block',{n:'%.1e'%e[0] for n,e in zip(P.names,E) if len(e)},'zero ones',sum(int((e<1e-9).sum()) for e in E))
    f=os.path.join(sys.argv[3],'best_strategy.npz')
    z=np.load(f)
    I=np.eye(8)
    UA=np.array([I,z['A01'],z['A10'],I]).transpose(0,1,2)
    UB=np.array([I,z['B01'],z['B10'],I])
    for nm,tr in (('as stored',0),('transposed',1)):
        a,b=(UA.transpose(0,2,1),UB.transpose(0,2,1)) if tr else (UA,UB)
        g,v=accepted(a,b,best=True)
        y=moments(P,a,b,g)
        L=P.L(y)
        print('best strategy',nm,'score %.10f'%v,'from moments %.10f'%(P.c@y/4),'smallest eigenvalue %.1e'%min(np.linalg.eigvalsh(P.blk(L,k))[0] for k in range(18) if P.n[k]))
