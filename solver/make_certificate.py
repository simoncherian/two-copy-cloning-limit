"""Turn a floating solution (output of tighten.py) into whole numbers for ../check.py. Nothing here needs to be trusted.   make_certificate.py in.npz out.npz [bits] [margin] [file:top:column of extra groups]"""
import sys
from setup import *
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import check
f,out,bits=sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 50
z=np.load(f)
O=[o for n in range(4) for o in orbits(n)]+(plus(sys.argv[5]) if len(sys.argv)>5 else [])
wd=max(max(len(r[1]),len(r[2])) for r,_ in O)
P=Problem(O,lambda *a:None,.35)
P.rescale(z['t'])
irr=irreps()
typ=check.symmetry_types()
assert [t[0] for t in typ]==P.names
e2=_e=np.array([[1,-1,0],[1,1,-2]],float)
e2/=np.linalg.norm(e2,axis=1)[:,None]
Xe=e2@np.array([[1,0],[-1,1],[0,-1]],float)
X1={'t':np.eye(1),'s':np.eye(1),'e':Xe}
h=max(0.,-float(z['e']))*1.0001+float(sys.argv[4] if len(sys.argv)>4 else 2e-12)
# integer matrices of all 144 elements in the order of GRP, from the generators
G3={}
for g,p in enumerate(S3):
    M=np.zeros((3,3),int)
    for i in (1,2,3):
        M[p[i]-1,i-1]=1
    G3[g]=M
save=dict(bits=bits,reps=np.array([[x,len(a),len(b),*a,*[0]*(wd-len(a)),*b,*[0]*(wd-len(b))] for (x,a,b),_ in O],np.int16))
for k,(nm,gen,C) in enumerate(typ):
    d=len(C)
    n=int(P.n[k])
    X=np.kron(X1[nm[0]],X1[nm[1]])
    X=X if nm[0]==nm[1] else np.kron(np.eye(2),X)
    Xi=np.linalg.inv(X)
    R=np.einsum('ij,gjk,kl->gil',Xi,irr[nm],X)
    Ri=np.rint(R).astype(int)
    assert abs(R-Ri).max()<1e-9
    own=[]
    US=[]
    GI=np.zeros((n,n))
    for r,(rep,im) in enumerate(O):
        a,b=P.off[k,r],P.off[k,r+1]
        if a==b:
            continue
        Q=sum(s*Ri[g] for g,(v,s) in enumerate(im) if v==rep)
        cols=[]
        # integer basis of the vectors kept by the stabiliser
        for j in range(d):
            if np.linalg.matrix_rank(np.array(cols+[Q[:,j]]))==len(cols)+1:
                cols.append(Q[:,j]//np.gcd.reduce(Q[:,j]))
            if len(cols)==b-a:
                break
        U=np.array(cols).T
        assert U.shape==(d,b-a)
        A=P.A[P.aoff[k*P.R+r]:][:d*(b-a)].reshape(b-a,d).T
        g=np.linalg.lstsq(A,X@U,rcond=None)[0]
        assert abs(A@g-X@U).max()<1e-9*abs(X@U).max()
        GI[a:b,a:b]=np.linalg.inv(g)
        own+=[r]*(b-a)
        US.append(U)
    S=P.blk(z['S'],k).copy()
    S[np.arange(n),np.arange(n)]+=h
    T=GI@S@GI.T
    L=np.linalg.cholesky((T+T.T)/2)
    Z=np.rint(L*2.**bits)
    print(nm,n,'largest |Z| %.2f'%abs(L).max())
    save['Z%d'%k]=Z[np.tril_indices(n)].astype(np.int64)
    save['U%d'%k]=np.concatenate(US,1).astype(np.int8)
    save['O%d'%k]=np.array(own,np.int16)
np.savez_compressed(out,**save)
print('written',out,os.path.getsize(out)//10**6,'MB, shift %.2e'%h)
