import numpy as np,itertools as it,json
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
P=Path(__file__).parent
J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
out=json.loads((P/'erac_b12_results.json').read_text())
for name,b in json.loads((P/'erac_b08_results.json').read_text()).items():
 p=np.array(b['coords']);n=len(p);sites=np.array([(i*.384,j*.768+d) for i in range(-8,9) for j in range(-4,5) for d in [0,.225]])
 sites=sites[(cdist(p,sites).min(0)>=.384-1e-9)&(np.linalg.norm(sites,axis=1)<=3)];A=J(cdist(p,sites));m=len(sites)
 r=cdist(p,p);np.fill_diagonal(r,np.inf);M=J(r);Q=np.array(list(it.product([-1,0,1],repeat=n)));valid=(Q<=0).all(1)&(-Q@np.array([1]*(n-1)+[2])==3)
 base=np.einsum('bi,ij,bj->b',Q,M,Q)/2+.59*(Q==1).sum(1)+.32*Q.sum(1)
 # use two envelope variables L (max valid), H (min invalid), maximize H-L
 F=Q@A; rows=[];ub=[]
 for i in range(len(Q)):
  s=1 if valid[i] else -1
  rows.append(np.r_[s*F[i],-s*F[i],-1 if s==1 else 0,1 if s==-1 else 0]);ub.append(-s*base[i])
 for i in range(m):
  a=np.zeros(2*m+2);a[i]=a[i+m]=1;rows.append(a);ub.append(1)
 for i,j in zip(*np.where(np.triu(cdist(sites,sites)<.384-1e-9,1))):
  a=np.zeros(2*m+2);a[[i,j,i+m,j+m]]=1;rows.append(a);ub.append(1)
 rows.append(np.r_[np.ones(2*m),0,0]);ub.append(0);mat=csr_matrix(rows);ub=np.array(ub,float)
 results=[]
 for k in ([4] if name=='FA' else []):
  ub[-1]=k
  res=milp(np.r_[np.zeros(2*m),1,-1],integrality=np.r_[np.ones(2*m),0,0],bounds=Bounds(np.r_[np.zeros(2*m),-np.inf,-np.inf],np.r_[np.ones(2*m),np.inf,np.inf]),constraints=LinearConstraint(mat,-np.inf,ub),options={'time_limit':12,'mip_rel_gap':1e-8})
  d=dict(k=k,status=int(res.status),message=res.message,upper_margin=-float(res.mip_dual_bound) if getattr(res,'mip_dual_bound',None) is not None else None)
  if res.x is not None:
   z=np.rint(res.x[:m]-res.x[m:2*m]).astype(int);E=base+F@z;d.update(gap=float(E[~valid].min()-E[valid].max()),split=float(np.ptp(E[valid])),sites=sites[z!=0].tolist(),charges=z[z!=0].tolist())
  results.append(d);print(name,d,flush=True)
 if results: out[name]=results
 (P/'erac_b12_results.json').write_text(json.dumps(out,indent=2))
