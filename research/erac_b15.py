import numpy as np,itertools as it,json
from scipy.optimize import linprog
from pathlib import Path
rng=np.random.default_rng(1515)
# finite random lattice geometries, paired sites separated .384-.993 nm
L=np.array([(i*.384,j*.768+k*.225) for i in range(-5,6) for j in range(-3,4) for k in (0,1)])
D=np.linalg.norm(L[:,None]-L[None,:],axis=2); pairs=np.argwhere((D>=.383999)&(D<=.993001))
def setup(m):
 x=np.array(list(it.product([0,1],repeat=m))); w=np.array([1]*(m-2)+[-1,-2]); c=x@w==0
 q=np.stack([x-1,-x],axis=2).reshape(-1,2*m); return x,q,c
out={}
for m,N in [(4,2500),(5,2500)]:
 x,q,c=setup(m); best=None; success=0; tested=0
 # logical LP: free linear coefficients, equal valid energies, maximise gap
 A=np.c_[x[c][0]-x[~c],np.ones((~c).sum())]; eq=np.c_[x[c]-x[c][0],np.zeros(c.sum())]
 for _ in range(N):
  idx=pairs[rng.integers(len(pairs),size=m)].ravel()
  if len(set(idx))!=2*m:continue
  p=L[idx]; r=D[np.ix_(idx,idx)].copy();np.fill_diagonal(r,np.inf); J=1.43996454784255/5.6*np.exp(-r/5)/r
  E=np.einsum('bi,ij,bj->b',q,J,q)/2; tested+=1
  lp=linprog([0]*m+[-1],A_ub=A,b_ub=E[~c]-E[c][0],A_eq=eq,b_eq=E[c][0]-E[c],bounds=[(None,None)]*(m+1),method='highs')
  if not lp.success:continue
  g=lp.x[-1];success+=int(g>1e-9)
  if best is None or g>best[0]:best=(g,p,J,lp.x[:-1])
 if best is None:
  out[str(m)]=dict(attempts=N,tested=tested,positive_logical=success,degeneracy_feasible=0);continue
 g,p,J,h=best
 Q=np.array(list(it.product([-1,0,1],repeat=2*m)),dtype=np.int8); enc=((Q.reshape(-1,m,2)<=0).all((1,2)))&((Q.reshape(-1,m,2).sum(2)==-1).all(1)); valid=enc&((-Q[:,1::2])@np.array([1]*(m-2)+[-1,-2])==0)
 E=np.einsum('bi,ij,bj->b',Q,J,Q)/2+.32*Q.sum(1)+.59*(Q==1).sum(1)
 # independent rail biases; impose exact valid degeneracy and 1 meV gap, minimize max bias
 v=Q[valid]; ref=v[0]; er=E[valid][0]; W=Q[~valid]; ew=E[~valid]; n=2*m
 A=np.vstack([np.c_[ref-W,np.zeros(len(W))],np.c_[np.eye(n),-np.ones(n)],np.c_[-np.eye(n),-np.ones(n)]])
 lp=linprog([0]*n+[1],A_ub=A,b_ub=np.r_[ew-er-.001,np.zeros(2*n)],A_eq=np.c_[v-ref,np.zeros(len(v))],b_eq=er-E[valid],bounds=[(None,None)]*n+[(0,None)],method='highs')
 F=E+Q@np.ravel(np.column_stack([h/2,-h/2])); row=dict(attempts=N,tested=tested,positive_logical=success,best_logical_gap=g,coords=p.tolist(),logical_bias=h.tolist(),states=len(Q),unrestricted_gap=float(F[~valid].min()-F[valid].max()),malformed_ground=bool((~enc & (F<=F.min()+1e-10)).any()),full_lp_status=lp.message)
 if lp.success:
  F=E+Q@lp.x[:-1];row.update(max_bias=lp.x[-1],bias=lp.x[:-1].tolist(),full_gap=float(F[~valid].min()-F[valid].max()),splitting=float(np.ptp(F[valid])))
  sound=exact=total=0
  for cl in it.product([None,0,1],repeat=m):
   mask=np.ones(len(Q),bool)
   for i,b in enumerate(cl):
    if b is not None:mask&=(Q[:,2*i]==b-1)&(Q[:,2*i+1]==-b)
   want=mask&valid
   if not want.any():continue
   total+=1; got=mask&(F<=F[mask].min()+1e-10);sound+=int(not (got&~want).any());exact+=int(np.array_equal(got,want))
  row.update(modes=total,sound=sound,exact=exact)
 out[str(m)]=row
 print(json.dumps(row),flush=True)
Path(__file__).with_name('erac_b15_results.json').write_text(json.dumps(out,indent=2))
