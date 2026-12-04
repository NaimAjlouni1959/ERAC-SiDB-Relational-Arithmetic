# Bounded two-site search; logical upper bound followed by full ternary LP.
from pathlib import Path
import numpy as np,itertools as it,json
from scipy.optimize import linprog
P=Path(__file__).parent
exec((P/'erac_b18.py').read_text().split('out=[]')[0])
L=np.array([(i*.384,j*.768+k*.225) for i in range(-5,6) for j in range(-3,4) for k in (0,1)])
R=np.linalg.norm(L[:,None]-L[None,:],axis=2); J=1.43996454784255/5.6*np.exp(-R/5)/np.where(R==0,np.inf,R)
x=np.array(list(it.product([0,1],repeat=4))); v=x@np.array([1,1,-1,-2])==0;q=np.stack([x-1,-x],axis=2).reshape(-1,8)
A=np.c_[x[v][0]-x[~v],np.ones(12)]; eqL=np.c_[x[v]-x[v][0],np.zeros(4)]
def score(idx):
 E=np.einsum('bi,ij,bj->b',q,J[np.ix_(idx,idx)],q)/2
 lp=linprog([0]*4+[-1],A_ub=A,b_ub=E[~v]-E[v][0],A_eq=eqL,b_eq=E[v][0]-E[v],bounds=[(None,None)]*5,method='highs');return float(lp.x[-1]) if lp.success else -1e6
seen={}; counts=[]
for k in [1,2,5]:
 p=np.array(old['rows'][k]['coords']); s=tuple(np.argmin(np.linalg.norm(L[None]-p[:,None],axis=2),axis=1)); local={s}
 opts=[np.where((R[i]>0)&(R[i]<=.8))[0] for i in s]
 for a,b in it.combinations(range(8),2):
  for i,j in it.product(opts[a],opts[b]):
   t=list(s);t[a]=int(i);t[b]=int(j);t=tuple(t)
   if len(set(t))==8 and all(.383999<=R[t[z],t[z+1]]<=.993001 for z in range(0,8,2)):local.add(t)
 for t in sorted(local):
  if t not in seen:seen[t]=score(t)
 counts.append(len(local));print('seed',k+1,len(local),len(seen),max(seen.values()),flush=True)
rows=[]
for t in sorted(seen,key=seen.get,reverse=True)[:20]:
 p=L[list(t)];E=energy(p,nom);a=solve(E);r=solve(E,True);rows.append(dict(coords=p.tolist(),logical=seen[t],margin=a,robust=r))
 print('shortlist',len(rows),a.get('gap'),r.get('radius'),flush=True)
for row in sorted(rows,key=lambda r:r['margin'].get('gap',-1),reverse=True)[:2]:
 p=np.array(row['coords']);E=energy(p,nom);Fs=[energy(p,t) for t in corners];row['adaptive']=[solve(f) for f in Fs];row['fixed']=solve(E,scenarios=Fs)
(P/'erac_b19_results.json').write_text(json.dumps(dict(counts=counts,unique=len(seen),max_logical=max(seen.values()),rows=rows),indent=2))
