import numpy as np,itertools as it,json
from scipy.optimize import linprog
from pathlib import Path
P=Path(__file__).parent
old=json.loads((P/'erac_b17_results.json').read_text()); Q=np.array(list(it.product([-1,0,1],repeat=8))); x=np.array(list(it.product([0,1],repeat=4))); c=x[x@np.array([1,1,-1,-2])==0]; C=np.stack([c-1,-c],axis=2).reshape(-1,8); V=np.isin(np.arange(len(Q)),[np.where((Q==z).all(1))[0][0] for z in C]); C=Q[V];W=Q[~V];D=W-C[0]; N=np.max([abs(W-z).sum(1) for z in C],axis=0); B=np.c_[np.ones(8),np.repeat(np.eye(4),2,axis=0)*np.tile([1,-1],4)[:,None]]; eq=(C-C[0])@B
corners=list(it.product([5.32,5.88],[4.75,5.25],[-.33,-.31],[.56,.62]));nom=(5.6,5,-.32,.59)
def energy(p,t):
 e,l,m,a=t;r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf);j=1.43996454784255/e*np.exp(-r/l)/r;return np.einsum('bi,ij,bj->b',Q,j,Q)/2-m*Q.sum(1)+a*(Q==1).sum(1)
def solve(E,rob=False,scenarios=None):
 A=[np.c_[-D@B,N if rob else np.ones(len(W))]]; rhs=[E[~V]-E[V][0]]
 if scenarios is not None:
  for F in scenarios:
   for k,z in enumerate(C):A.append(np.c_[-(W-z)@B,np.ones(len(W))]);rhs.append(F[~V]-F[V][k])
 lp=linprog([0]*5+[-1],A_ub=np.vstack(A+[np.c_[B,np.zeros(8)],np.c_[-B,np.zeros(8)]]),b_ub=np.concatenate(rhs+[np.full(16,.3)]),A_eq=np.c_[eq,np.zeros(4)],b_eq=E[V][0]-E[V],bounds=[(None,None)]*6,method='highs');
 if not lp.success:return {'status':lp.message}
 h=B@lp.x[:-1];F=E+Q@h;return dict(objective=lp.x[-1],gap=F[~V].min()-F[V].max(),radius=np.min((F[~V]-F[V].max())/N),split=np.ptp(F[V]),h=h.tolist())
out=[]
for i,row in enumerate(old['rows']):
 p=np.array(row['coords']);E=energy(p,nom);Fs=[energy(p,t) for t in corners];h=np.array(row['h']);F=E+Q@h;rec=dict(i=i+1,replay_gap=float(F[~V].min()-F[V].max()),replay_radius=float(np.min((F[~V]-F[V].max())/N)),robust=solve(E,True));
 if i in [1,5]:
  rec['fixed_scenario']=solve(E,scenarios=Fs);rec['adaptive']=[solve(f) for f in Fs];rec['degeneracy_drift']=float(max(np.ptp(f[V]-E[V]) for f in Fs))
 out.append(rec);print(i+1,rec['replay_gap'],rec['robust'].get('radius'),flush=True)
(P/'erac_b18_results.json').write_text(json.dumps(out,indent=2))
