"""Long run with checkpoints. big.py name=out lev=3 sec=600 [from=ckpt] [strategy=folder] [mem=20] [warm=100] [flat=5e-7 win=1500]"""
from admm import *
import real, sys
q=dict(v.split('=',1) for v in sys.argv[1:])
nm=q['name']
log=lambda *a:print(*a,flush=True)
lev=int(q.get('lev',3))
O=[o for n in range(lev+1) for o in orbits(n)]
P=Problem(O,log,float(q.get('th',.35)))
s=Solver(P,None,log)
if 'from' in q:
    z=np.load(q['from']+'.npz')
    P.rescale(z['t'])
    s.S=z['S']
    s.X=z['X']
    s.sig=float(z['sig'])
    s.y=z['y']
    s.it=int(z['it'])
    s.best=float(z['best'])
    s.t2=[np.repeat(P.t**2,np.diff(P.off[k])) for k in range(len(P.names))]
elif 'strategy' in q:
    t=time.monotonic()
    y=real.moments(P,*real.stored(q['strategy'])[:3])
    s.X=P.L(y)
    s.y=y
    log('strategy score from its moments %.10f, smallest block eigenvalue %.1e, %.0fs'%(P.c@y/4,min(np.linalg.eigvalsh(P.blk(s.X,k))[0] for k in range(18) if P.n[k]),time.monotonic()-t))
# never leaves a half-written file
def save(n=nm):
    np.savez(n+'.part.npz',t=P.t,S=s.S,X=s.X,y=s.y,sig=s.sig,it=s.it,best=s.best)
    os.replace(n+'.part.npz',n+'.npz')
if int(q.get('re',0)):
    s.rescale()
    log('rescaled')
s.warm=s.it+int(q.get('warm',100))
s.am=int(q.get('mem',20))
s.sig*=float(q.get('sf',1))
t0=time.monotonic()
sec=float(q.get('sec',600))
ev=int(q.get('every',25))
# stop early once win passes improve the limit by less than flat (flat=0: never)
flat=float(q.get('flat',5e-7))
win=int(q.get('win',1500))
chunk=float(q.get('chunk',300))
H=[(s.it,s.limit())]
while time.monotonic()-t0<sec:
    s.run(min(chunk,sec-(time.monotonic()-t0)),ev,True)
    s.best=min(s.best,s.limit())
    save()
    H.append((s.it,s.best))
    old=[b for i,b in H if i<=s.it-win]
    if old and old[-1]-s.best<flat:
        log('stopped early at pass %d: the last %d passes or more improved the limit by only %.1e (limit %.9f)'%(s.it,win,old[-1]-s.best,s.best))
        break
