import numpy as np,itertools as it,json
from pathlib import Path
from scipy.spatial.distance import cdist
P=Path(__file__).parent
J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
out={}
for name,b in json.loads((P/'erac_b08_results.json').read_text()).items():
 p=np.array(b['coords']);n=len(p);u=np.array(b['fits'][str(n)]['u']);target=u-.32
 sites=np.array([(i*.384,j*.768+d) for i in range(-8,9) for j in range(-4,5) for d in [0,.225]])
 dist=cdist(p,sites);sites=sites[(dist.min(0)>=.384-1e-9)&(np.linalg.norm(sites,axis=1)<=3)];A=J(cdist(p,sites));m=len(sites)
 # Exhaustive zero, one, two distinct fixed unit charges; minimise infinity norm.
 best=(float(abs(target).max()),[],[]);counts=[1,0,0]; per=[best[0]]
 for k in [1,2]:
  bk=(float('inf'),[],[])
  for inds in it.combinations(range(m),k):
   for signs in it.product([-1,1],repeat=k):
    counts[k]+=1;e=float(abs(A[:,inds]@signs-target).max())
    if e<bk[0]:bk=(e,list(inds),list(signs))
  per.append(bk[0]);
  if bk[0]<best[0]:best=bk
 r=cdist(p,p);np.fill_diagonal(r,np.inf);M=J(r);Q=np.array(list(it.product([-1,0,1],repeat=n)));w=np.array([1]*(n-1)+[2]);valid=(Q<=0).all(1)&(-Q@w==3)
 base=np.einsum('bi,ij,bj->b',Q,M,Q)/2+.59*(Q==1).sum(1)
 fit=A[:,best[1]]@best[2] if best[1] else np.zeros(n);G=base+Q@(fit+.32);G0=base+Q@u
 def modes(E):
  c=s=co=0;gaps=[]
  for z in it.product([-1,0,2],repeat=n):
   z=np.array(z);f=z!=2;match=(Q[:,f]==z[f]).all(1);want=match&valid
   if not want.any():continue
   c+=1;ground=match&(E<=E[match].min()+1e-10);s+=int(not (ground&~want).any());co+=int(np.array_equal(ground,want))
   if (match&~valid).any():gaps.append(float(E[match&~valid].min()-E[want].max()))
  return dict(compatible=c,sound=s,complete=co,worst_all_valid_separation=min(gaps),valid_splitting=float(np.ptp(E[valid])))
 # check every directed one-unit charge-conserving transfer including 0,0 -> +1,-1
 lookup={tuple(q):i for i,q in enumerate(Q)};err=0;count=0
 for i,q in enumerate(Q):
  v=-M@q-u
  for a in range(n):
   for b2 in range(n):
    if a==b2 or q[a]==1 or q[b2]==-1:continue
    t=q.copy();t[a]+=1;t[b2]-=1;d=-v[a]+v[b2]-M[a,b2]+.59*(int(t[a]==1)+int(t[b2]==1)-int(q[a]==1)-int(q[b2]==1));err=max(err,abs(d-(G0[lookup[tuple(t)]]-G0[i])));count+=1
 out[name]=dict(candidate_sites=m,counts=counts,best_errors_by_count_eV=per,best_sites=sites[best[1]].tolist(),charges=best[2],target=target.tolist(),fit=fit.tolist(),baseline=modes(G0),discrete=modes(G),transfer_count=count,max_transfer_error_eV=err)
(P/'erac_b10_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
