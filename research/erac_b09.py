import numpy as np,itertools as it,json
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import nnls
P=Path(__file__).parent
J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
out={}
for name,b in json.loads((P/'erac_b08_results.json').read_text()).items():
 p=np.array(b['coords']);n=len(p);w=np.array([1]*(n-1)+[2]);u=np.array(b['fits'][str(n)]['u']);r=cdist(p,p);np.fill_diagonal(r,np.inf);M=J(r);Q=np.array(list(it.product([-1,0,1],repeat=n)));valid=(Q<=0).all(1)&(-Q@w==3);N=Q.sum(1);E=np.einsum('bi,ij,bj->b',Q,M,Q)/2+Q@u;G=E+.59*(Q==1).sum(1);delta=-.32;Gp=E+delta*N-delta*N+.59*(Q==1).sum(1)
 modes=[];thresholds=[];gaps=[]
 for z in it.product([-1,0,2],repeat=n):
  z=np.array(z);f=z==2;match=(Q[:,~f]==z[~f]).all(1);want=match&valid
  if not want.any():continue
  g=match&(Gp<=Gp[match].min()+1e-10);wrong=match&~valid
  if wrong.any():gaps.append(float(Gp[wrong].min()-Gp[want].min()))
  # finite clamp penalty per mismatch, including positive states
  k=(Q[:,~f]!=z[~f]).sum(1);bad=k>0
  t=max(0,float(np.max((Gp[want].min()-Gp[bad])/k[bad]))) if bad.any() else 0
  thresholds.append(t);modes.append(bool(np.array_equal(g,want)))
 # relaxed fixed-charge fitting, candidate sites within 3 nm of origin, both signs via NNLS separately
 sites=np.array([(i*.384,j*.768+d) for i in range(-8,9) for j in range(-4,5) for d in [0,.225]]);dist=cdist(p,sites);keep=(dist.min(0)>=.384-1e-9)&(np.linalg.norm(sites,axis=1)<=3);A=J(dist[:,keep]);target=u+delta
 fits={}
 for label,B in [('negative',-A),('positive',A),('mixed',np.c_[A,-A])]:
  x,res=nnls(B,target,maxiter=10000);fits[label]={'residual_l2_eV':res,'max_error_eV':float(abs(B@x-target).max()),'nonzero':int((x>1e-9).sum())}
 out[name]={'compatible':len(modes),'complete':sum(modes),'gauge_error_eV':float(abs(G-Gp).max()),'unrestricted_grand_gap_eV':float(G[~valid].min()-G[valid].min()),'min_clamped_gap_eV':min(gaps),'finite_penalty_threshold_eV':max(thresholds),'candidate_perturbers':int(keep.sum()),'target_shifted_eV':target.tolist(),'relaxed_fits':fits}
(P/'erac_b09_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
