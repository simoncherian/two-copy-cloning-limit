"""Rows (products of moves on an accepted vector), their symmetry group of order 144, and canonical moments. Vectorised.
The conventions are those of ../rules.py: a letter is 16*question + 4*(Pauli on copy 1) + (Pauli on copy 2) ; Alice may use masks inside 15,12,3,0 at 00,01,10,11."""
import numpy as np, itertools
# NL: longest word per moment
PA=np.array([15,12,3,0])
PB=np.array([0,3,12,15])
SX=np.array([0,2,1,3])
NL=6
S3=[(0,)+p for p in itertools.permutations((1,2,3))]
LET=[[16*x+u for x in range(4) for u in range(1,16) if (u&P[x])==u] for P in (PA,PB)]
_u=np.arange(16)
_an=lambda i,j:(i!=0)&(j!=0)&(i!=j)
# exchange sign of two masks
EPS=np.where(_an(_u[:,None]>>2,_u[None]>>2)^_an(_u[:,None]&3,_u[None]&3),-1,1).astype(np.int8)
# group element h=(p,q,s,t): relabel the axes of slot 1 by p and slot 2 by q, then swap slots if s, then swap players if t
GRP=[(i,j,s,t) for t in (0,1) for s in (0,1) for i in range(6) for j in range(6)]

def letter_map(h):
    i,j,s,t=h
    m=np.zeros(64,int)
    for l in range(64):
        x,a,b=l>>4,(l>>2)&3,l&3
        a,b=S3[i][a],S3[j][b]
        if s:
            x,a,b=SX[x],b,a
        if t:
            x=3-x
        m[l]=16*x+4*a+b
    m[[0,16,32,48]]=[16*((3-SX[x] if s else 3-x) if t else (SX[x] if s else x)) for x in range(4)]
    return m
LM=np.array([letter_map(h) for h in GRP])
XM=LM[:,[0,16,32,48]]>>4

def words(P,n):
    L=LET[P]
    out=[[()]]
    for _ in range(n):
        out.append([w+(l,) for w in out[-1] for l in L if not w or w[-1]>>4!=l>>4])
    return out

def ch(w):
    c=0
    for l in w:
        c^=l&15
    return c

def act(k,r):
    """group element number k on a row (x,a,b): new row and sign"""
    x,a,b=r
    m=LM[k]
    a2=tuple(int(m[l]) for l in a)
    b2=tuple(int(m[l]) for l in b)
    return ((int(XM[k][x]),b2,a2),int(EPS[ch(a),ch(b)])) if GRP[k][3] else ((int(XM[k][x]),a2,b2),1)

def orbits(n,keep=None):
    """all row orbits with exactly n letters: list of (representative, images under the 144 elements, signs)"""
    W=[words(0,n),words(1,n)]
    seen=set()
    out=[]
    for i in range(n+1):
        for a in W[0][i]:
            for b in W[1][n-i]:
                for x in range(4):
                    if (a and a[-1]>>4==x) or (b and b[-1]>>4==x):
                        continue
                    r=(x,a,b)
                    if r in seen or (keep and not keep(r)):
                        continue
                    im=[act(k,r) for k in range(144)]
                    seen.update(v for v,_ in im)
                    out.append((r,im))
    return out
# number of qubits a move touches
wt=lambda l: ((l>>2&3)>0)+((l&3)>0)

def member(r,f):
    '''families of rows. all | wK: the moves touch K qubits in total | one: every move touches one qubit, always the same one | both: both players move ; a&b: in a and in b'''
    L=r[1]+r[2]
    if f=='one':
        return all(wt(l)==1 for l in L) and len({(l>>2&3)>0 for l in L})==1
    if '&' in f:
        return all(member(r,g) for g in f.split('&'))
    if f=='both':
        return bool(r[1]) and bool(r[2])
    return f=='all' or (f[0]=='w' and sum(map(wt,L))==int(f[1:]))

def plus(spec):
    """extra groups from a ranking file: 'file:top:column' takes the best 'top' groups by that tolerance column ; or 'fam:4:one+w4', all groups with 4 letters in these families"""
    # union of several choices, each group once
    if ';' in spec:
        out=[]
        seen=set()
        for v in spec.split(';'):
            new=[o for o in plus(v) if o[0] not in seen]
            out+=new
            seen.update(v for _,im in new for v,_ in im)
        return out
    if spec[:4]=='fam:':
        _,n,f=spec.split(':')
        return orbits(int(n),lambda r: any(member(r,g) for g in f.split('+')))
    import json
    f,top,col=spec.rsplit(':',2)
    G=json.load(open(f))['groups']
    G=sorted(G,key=lambda g:-g['score'][int(col)])[:int(top)]
    L=[(g['rep'][0],tuple(g['rep'][1]),tuple(g['rep'][2])) for g in G]
    return [(r,[act(k,r) for k in range(144)]) for r in L]
