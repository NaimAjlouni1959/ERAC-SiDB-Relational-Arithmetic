from pathlib import Path
import numpy as np,itertools as it,json
from scipy.optimize import linprog
P=Path(__file__).resolve().parent; R=json.loads((P/'erac_m04_results.json').read_text()); Q=np.array(list(it.product([-1,0,1],repeat=8))); X=np.array([x for x in it.product([0,1],repeat=4) if np.dot(x,[1,1,-1,-2])==0]); C=np.stack([X-1,-X],axis=2).reshape(-1,8); V=np.isin(np.arange(len(Q)),[np.where((Q==c).all(1))[0][0] for c in C]); D=C[1:]-C[0]; B=np.column_stack([np.ones(8),np.kron(np.eye(4),np.array([[1],[-1]]))]); W=Q[~V]; dist=np.abs(W[:,None,:]-C).sum(2); out=[]
for rec in R:
 p=np.array(rec['coords']); h=np.array(rec['h']); r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf)
 def base(e,l,mu,eta):
  J=1.43996454784255/e*np.exp(-r/l)/r; E=np.einsum('bi,ij,bj->b',Q,J,Q)/2; return J,E,E-mu*Q.sum(1)+eta*(Q==1).sum(1)
 def evaluate(J,E,G,h,mu,eta):
  E=E+Q@h;G=G+Q@h;v=-Q@J-h;a=v+mu;pop=np.where(Q==-1,a<=1e-10,np.where(Q==1,a>=eta-1e-10,(a>=-1e-10)&(a<=eta+1e-10))).all(1); de=-v[:,:,None]+v[:,None,:]-J; dg=de+eta*((Q[:,:,None]==0).astype(int)-(Q[:,None,:]==1).astype(int)); elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]); all_e=(Q[:,:,None]!=1)&(Q[:,None,:]!=-1)&~np.eye(8,dtype=bool); res=[]
  for energy,delta,el in [(E,de,elig),(G,dg,all_e)]:
   adm=pop&~(el&(delta< -1e-10)).any((1,2)); gs=adm&(energy<=min(energy[adm],default=np.inf)+1e-10);res.append(bool(np.array_equal(gs,V)))
  return res
 radii=[]; nominal=[]
 for mu in [-.32,-.36]:
  J,E,G=base(5.6,5,mu,.59);g=G+Q@h; radii.append(float(((g[~V,None]-g[V][None,:])/dist).min()*1000));nominal.append(evaluate(J,E,G,h,mu,.59))
 corners=[]
 for e,l,mu,eta in it.product([5.32,5.88],[4.75,5.25],[-.37,-.35],[.56,.62]):
  J,E,G=base(e,l,mu,eta); f=linprog([0]*5+[-1],A_ub=np.vstack([np.c_[-(W-C[0])@B,np.ones(len(W))],np.c_[B,np.zeros(8)],np.c_[-B,np.zeros(8)]]),b_ub=np.r_[G[~V]-G[V][0],np.full(16,.3)],A_eq=np.c_[D@B,np.zeros(3)],b_eq=-(G[V][1:]-G[V][0]),bounds=[(None,None)]*6,method='highs');corners.append(dict(theta=[e,l,mu,eta],feasible=bool(f.success),gap=float(f.x[-1]) if f.success else None,exact=evaluate(J,E,G,B@f.x[:5],mu,eta) if f.success else None))
 out.append(dict(name=str(rec['geometry'])+'_'+rec['control'],radii=radii,nominal=nominal,corners=corners))
(P/'erac_m09_partial_results.json').write_text(json.dumps(out,indent=2));print(out[0]['radii'],D,D@B);print([(a['name'],a['nominal'],sum(c['gap']>1e-10 for c in a['corners'] if c['feasible']),np.sum([c['exact'] for c in a['corners'] if c['feasible']],axis=0).tolist()) for a in out])
