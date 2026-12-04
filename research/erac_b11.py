import numpy as np,itertools as it,json
from pathlib import Path
from scipy.spatial.distance import cdist
P=Path(__file__).parent
J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
out={}
for name,b in json.loads((P/'erac_b08_results.json').read_text()).items():
 p=np.array(b['coords']);n=len(p);sites=np.array([(i*.384,j*.768+d) for i in range(-8,9) for j in range(-4,5) for d in [0,.225]])
 sites=sites[(cdist(p,sites).min(0)>=.384-1e-9)&(np.linalg.norm(sites,axis=1)<=3)];A=J(cdist(p,sites));m=len(sites)
 r=cdist(p,p);np.fill_diagonal(r,np.inf);M=J(r);Q=np.array(list(it.product([-1,0,1],repeat=n)));valid=(Q<=0).all(1)&(-Q@np.array([1]*(n-1)+[2])==3)
 base=np.einsum('bi,ij,bj->b',Q,M,Q)/2+.59*(Q==1).sum(1)+.32*Q.sum(1)
 results=[]
 for k in range(3):
  best=None;count=positive=exact=0
  for chunk in iter(lambda: list(it.islice(gen,2048)),[]) if False else []:pass
  gen=((inds,s) for inds in it.combinations(range(m),k) if all(np.linalg.norm(sites[i]-sites[j])>=.384-1e-9 for i,j in it.combinations(inds,2)) for s in it.product([-1,1],repeat=k))
  while True:
   chunk=list(it.islice(gen,2048))
   if not chunk:break
   U=np.array([A[:,list(i)]@np.array(s) if k else np.zeros(n) for i,s in chunk]);E=U@Q.T+base;V=E[:,valid];W=E[:,~valid];gap=W.min(1)-V.max(1);split=np.ptp(V,axis=1);count+=len(chunk);positive+=int((gap>1e-10).sum());exact+=int(((gap>1e-10)&(split<1e-10)).sum());idx=int(np.argmax(gap));
   if best is None or gap[idx]>best['gap']:best=dict(gap=float(gap[idx]),split=float(split[idx]),sites=sites[list(chunk[idx][0])].tolist(),charges=list(chunk[idx][1]),u=U[idx].tolist())
  results.append(dict(k=k,count=count,positive=positive,exact=exact,best=best))
 out[name]=results
(P/'erac_b11_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
