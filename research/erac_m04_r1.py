import numpy as np,json,itertools as it
from pathlib import Path
P=Path(__file__).parent
Q=np.array(list(it.product([-1,0,1],repeat=8))); X=np.array(list(it.product([0,1],repeat=4))); C=np.stack([X-1,-X],axis=2).reshape(-1,8)[X@np.array([1,1,-1,-2])==0]; V=np.array([tuple(q) in set(map(tuple,C)) for q in Q]); out=[]
for rec in json.loads((P/'erac_m04_results.json').read_text()):
 p=np.array(rec['coords']);h=np.array(rec['h']);r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf);J=1.43996454784255/5.6*np.exp(-r/5)/r;v=-Q@J-h;E=np.einsum('bi,ij,bj->b',Q,J,Q)/2+Q@h
 lo=np.max(np.where(Q>=0,-v+ .59*(Q==1),-np.inf),axis=1);hi=np.min(np.where(Q<=0,-v+.59*(Q==0),np.inf),axis=1)
 L=lo[V].max();U=hi[V].min();D=-v[:,:,None]+v[:,None,:]-J;elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]);stable=~(elig&(D< -1e-10)).any((1,2));bad=stable&~V&(E<=E[V].max()+1e-10)&(lo<=hi)&(hi>=L)&(lo<=U)
 intervals=sorted([(max(L,lo[i]),min(U,hi[i]),Q[i].tolist()) for i in np.where(bad)[0]]); cuts=sorted(set([L,U]+[z for a,b,_ in intervals for z in (a,b)]));good=[]
 for a,b in zip(cuts,cuts[1:]):
  m=(a+b)/2
  if not any(l<=m<=u for l,u,_ in intervals):good.append([a,b])
 endpoints=[x for x in cuts if not any(l<=x<=u for l,u,_ in intervals)]
 out.append(dict(geometry=rec['geometry'],control=rec['control'],valid_mu=[L,U],valid_hop=bool(stable[V].all()),blocking=intervals,successful_open_intervals=good,successful_endpoints=endpoints))
(P/'erac_m04_r1_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
