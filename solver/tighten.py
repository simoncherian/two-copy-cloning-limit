"""Fix the target number and look for positive blocks that meet every equation (Douglas-Rachford between the two sets), starting from a solver checkpoint.
tighten.py ck=file target=0.574853 out=name sec=1200 [from=earlier-output] [add=ranking.json:50:1] (with add, ck may be a smaller solution: it is padded with zeros)     The printed limit needs no outside input: caps 1/2, one shift for all blocks."""
from admm import *
import sys
q=dict(v.split('=',1) for v in sys.argv[1:])
log=lambda *a:print(*a,flush=True)
O=[o for n in range(4) for o in orbits(n)]+(plus(q['add']) if 'add' in q else [])
P=Problem(O,log,.35)
s=Solver(P,None,log)
z=np.load(q['ck'])
i,j=P.e00,P.e01
T=8*float(q['target'])
n0=len(z['t'])

def pad(v):
    "blocks of a smaller problem (the first n0 groups) placed in this one, zero elsewhere"
    X=np.zeros(P.nB)
    p=0
    for k in range(18):
        b=int(P.off[k,n0])
        P.blk(X,k)[:b,:b]=v[p:p+b*b].reshape(b,b)
        p+=b*b
    assert p==len(v)
    return X
if n0<len(O):
    L3=np.array([len(r[1])+len(r[2])==3 for r,_ in O[:n0]])
    P.rescale(np.concatenate([z['t'],np.full(len(O)-n0,np.median(z['t'][L3])*float(q.get('ts','.7')))]))
else:
    P.rescale(z['t'])
mix=np.array([r[0] in (1,2) for r,_ in O])
N=P.size*P.t**2
Na,Nb=N[~mix].sum(),N[mix].sum()
one=np.zeros(P.m)
one[[i,j]]=T

def affine(S):
    return S-P.L((P.c+P.Lt(S)-one)/P.D)

def limit(Y):
    e=min(s.ex.map(lambda k: np.linalg.eigvalsh(P.blk(Y,k))[0] if P.n[k] else 0.,range(18)))
    return (T+max(0,-e)*max(Na,Nb))/8,e
W=np.load(q['from'])['W'] if 'from' in q else pad(z['W'] if 'W' in z else z['S']) if n0<len(O) else affine(z['S'])
lam=float(q.get('lam',1.5))
t0=time.monotonic()
it=0
best=9.
ev=int(q.get('every',50))
while time.monotonic()-t0<float(q.get('sec',1200)):
    X=s.split(W)
    Y=affine(lin((2.,X),(-1.,W)))
    g=lin((1.,Y),(-1.,X))
    W=lin((1.,W),(lam,g))
    it+=1
    if it%ev==0:
        A=affine(X)
        v,e=limit(A)
        log('it %d %.0fs target %.9f limit %.12f smallest eigenvalue %.2e distance %.3e'%(it,time.monotonic()-t0,T/8,v,e,s.nw(g)))
        if v<best:
            best=v
            np.savez(q['out']+'.part.npz',S=A,t=P.t,W=W,e=e,T=T)
            os.replace(q['out']+'.part.npz',q['out']+'.npz')
        if e>1e-11:
            log('all equations met with positive blocks')
            break
