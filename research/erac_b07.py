import numpy as np,itertools,json
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
P=Path(__file__).parent
b=json.loads((P/'erac_b06_geometry_results.json').read_text())['best_gap']; p=np.array(b['coords']); u=-np.array(b['onsite']); J=lambda r:1.43996454784255/5.6*np.exp(-r/5)/r
r=cdist(p,p); np.fill_diagonal(r,np.inf); M=J(r); Q=np.array(list(itertools.product([-1,0,1],repeat=4))); E=np.einsum('bi,ij,bj->b',Q,M,Q)/2+Q@u; v=-Q@M-u
valid=(Q<=0).all(1)&((-Q)@np.array([1,1,1,2])==3)
# Diagnostic archived PHYSICAL population/hop convention, not a validated physical engine.
lo=np.max(-v[valid][Q[valid]==0]); hi=np.min(-v[valid][Q[valid]==-1]); hi=min(hi,np.min(.59-v[valid][Q[valid]==0]))
D=-v[:,:,None]+v[:,None,:]-M; elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]); hop=~(elig&(D< -1e-10)).any((1,2))
rows=[]
for mu in [-.4,-.32,-.25,-.1,0.,float((lo+hi)/2)]:
 pop=np.where(Q==-1,v+mu<=1e-10,np.where(Q==1,v+mu-.59>=-1e-10,(v+mu>=-1e-10)&(v+mu-.59<=1e-10))).all(1); adm=pop&hop; g=adm&(E<=min(E[adm],default=np.inf)+1e-10); rows.append(dict(mu=mu,pop=int(pop.sum()),admissible=int(adm.sum()),valid_admissible=int((adm&valid).sum()),ground=int(g.sum()),valid_ground=int((g&valid).sum())))
# Exact common-energy binary LP for FA square+centre and HA: no coefficient matching requirement.
def lp(p,w,target):
 r=cdist(p,p);np.fill_diagonal(r,np.inf);m=J(r);x=np.array(list(itertools.product([0,1],repeat=len(w))));ok=x@w==target; e=np.einsum('bi,ij,bj->b',x,m,x)/2; n=len(w); f=linprog([0]*(n+1)+[-1],A_eq=np.c_[x[ok],-np.ones(ok.sum()),np.zeros(ok.sum())],b_eq=-e[ok],A_ub=np.c_[-x[~ok],np.ones((~ok).sum()),np.ones((~ok).sum())],b_ub=e[~ok],bounds=[(None,None)]*(n+2),method='highs');return dict(success=bool(f.success),gap=float(f.x[-1]) if f.success else None,message=f.message)
out=dict(coords=p.tolist(),u=u.tolist(),valid_states=Q[valid].tolist(),valid_energies=E[valid].tolist(),all_ternary_min=float(E.min()),all_ternary_ground=Q[E<=E.min()+1e-10].tolist(),population_mu_lower=float(lo),population_mu_upper=float(hi),valid_hop=int((valid&hop).sum()),diagnostics=rows,fa_square_lp=lp(np.array([[-.768,-.768],[-.768,.768],[.768,-.768],[.768,.768],[0,0]]),[1,1,1,1,2],3))
# FA oriented residual target 3 (s complement + carry complement)
(P/'erac_b07_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
