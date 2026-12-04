import itertools as it,json,numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
from pathlib import Path
P=Path(__file__).parent
J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
def run(p,w):
 n=len(w);r=cdist(p,p);np.fill_diagonal(r,np.inf);M=J(r); X=np.array(list(it.product([0,1],repeat=n)));ok=X@w==3;pair=np.einsum('bi,ij,bj->b',X,M,X)/2
 def fit(shared):
  A=np.ones((n,1)) if shared==1 else np.array([[1,0] if i<n-1 else [0,1] for i in range(n)]) if shared==2 else np.eye(n); Z=X@A;k=A.shape[1]
  f=linprog([0]*(k+1)+[-1],A_eq=np.c_[Z[ok],-np.ones(ok.sum()),np.zeros(ok.sum())],b_eq=-pair[ok],A_ub=np.c_[-Z[~ok],np.ones((~ok).sum()),np.ones((~ok).sum())],b_ub=pair[~ok],bounds=[(None,None)]*(k+2),method='highs');return dict(success=bool(f.success),gap=float(f.x[-1]) if f.success else None,u=(-A@f.x[:k]).tolist() if f.success else None)
 fits={str(k):fit(k) for k in [1,2,n]};u=np.array(fits[str(n)]['u']);Q=np.array(list(it.product([-1,0,1],repeat=n)));valid=(Q<=0).all(1)&(-Q@w==3); E=np.einsum('bi,ij,bj->b',Q,M,Q)/2+Q@u;v=-Q@M-u;D=-v[:,:,None]+v[:,None,:]-M;elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]);lo=float(np.max(-v[valid][Q[valid]==0]));hi=float(min(np.min(-v[valid][Q[valid]==-1]),np.min(.59-v[valid][Q[valid]==0])))
 def modes(mu,shift):
  vv=v-shift;ee=E+shift*Q.sum(1);pop=np.where(Q==-1,vv+mu<=1e-10,np.where(Q==1,vv+mu-.59>=-1e-10,(vv+mu>=-1e-10)&(vv+mu-.59<=1e-10)));counts=dict(compatible=0,sound=0,complete=0,empty=0,incompatible=0);base=None
  for b in it.product([-1,0,2],repeat=n):
   free=np.array(b)==2;match=(Q[:,~free]==np.array(b)[~free]).all(1);want=match&valid;adm=match&pop[:,free].all(1)&~(elig[:,free][:,:,free]&(D[:,free][:,:,free]<-1e-10)).any((1,2));g=adm&(ee<=min(ee[adm],default=np.inf)+1e-10)
   if free.all():base=dict(admissible=int(adm.sum()),valid_admissible=int((adm&valid).sum()),ground=int(g.sum()),valid_ground=int((g&valid).sum()))
   if not want.any():counts['incompatible']+=1;continue
   counts['compatible']+=1;counts['empty']+=int(not g.any());counts['sound']+=int(g.any() and not (g&~want).any());counts['complete']+=int(np.array_equal(g,want))
  return dict(mu=mu,shift=shift,base=base,**counts)
 return dict(coords=p.tolist(),fits=fits,ternary_min=float(E.min()),ternary_ground=Q[E<=E.min()+1e-10].tolist(),valid_energy_range=[float(E[valid].min()),float(E[valid].max())],interval=[lo,hi],modes=[modes(mu,shift) for mu,shift in [(-.32,0),(0,0),((lo+hi)/2,0),(-.32,-.32)]])
b=json.loads((P/'erac_b07_results.json').read_text());out={'HA':run(np.array(b['coords']),np.array([1,1,1,2])),'FA':run(np.array([[-.768,-.768],[-.768,.768],[.768,-.768],[.768,.768],[0,0]]),np.array([1,1,1,1,2]))};(P/'erac_b08_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
