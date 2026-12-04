import numpy as np,itertools as it,json
from scipy.optimize import linprog
from pathlib import Path
P=Path(__file__).parent
L=np.array([(i*.384,j*.768+k*.225) for i in range(-5,6) for j in range(-3,4) for k in (0,1)])
R=np.linalg.norm(L[:,None]-L[None,:],axis=2); pairs=np.argwhere((R>=.383999)&(R<=.993001)); J=1.43996454784255/5.6*np.exp(-R/5)/np.where(R==0,np.inf,R)
x=np.array(list(it.product([0,1],repeat=4))); v=x@np.array([1,1,-1,-2])==0;q=np.stack([x-1,-x],axis=2).reshape(-1,8); A=np.c_[x[v][0]-x[~v],np.ones(12)]; eq=np.c_[x[v]-x[v][0],np.zeros(4)]
def score(idx):
 E=np.einsum('bi,ij,bj->b',q,J[np.ix_(idx,idx)],q)/2
 lp=linprog([0]*4+[-1],A_ub=A,b_ub=E[~v]-E[v][0],A_eq=eq,b_eq=E[v][0]-E[v],bounds=[(None,None)]*5,method='highs');return lp.x[-1] if lp.success else -np.inf
p=np.array(json.loads((P/'erac_b15_results.json').read_text())['4']['coords']); start=tuple(np.argmin(np.linalg.norm(L[None]-p[:,None],axis=2),axis=1));seen={start:score(start)};cur=start; rounds=[]
for step in range(5):
 candidates=[]
 for i in range(8):
  for j in np.where((R[cur[i]]>0)&(R[cur[i]]<=.8))[0]:
   if j in cur or not .383999<=R[j,cur[i^1]]<=.993001:continue
   t=list(cur);t[i]=int(j);t=tuple(t)
   if t not in seen:seen[t]=score(t)
   candidates.append(t)
 best=max([cur]+candidates,key=seen.get);rounds.append(dict(tested=len(candidates),gap=seen[best]));
 if best==cur:break
 cur=best
Q=np.array(list(it.product([-1,0,1],repeat=8))); V=np.array([tuple(z) in set(map(tuple,q[v])) for z in Q]); C=Q[V]; W=Q[~V];D=W-C[0];B=np.c_[np.ones(8),np.repeat(np.eye(4),2,axis=0)*np.tile([1,-1],4)[:,None]]
def energy(idx,eps=5.6,lam=5,mu=-.32,eta=.59):
 r=R[np.ix_(idx,idx)].copy();np.fill_diagonal(r,np.inf);j=1.43996454784255/eps*np.exp(-r/lam)/r;return np.einsum('bi,ij,bj->b',Q,j,Q)/2-mu*Q.sum(1)+eta*(Q==1).sum(1)
def solve(idx,H=.3,robust=False):
 E=energy(idx); norm=np.abs(D).sum(1) if robust else np.ones(len(W));lp=linprog([0]*5+[-1],A_ub=np.vstack([np.c_[-D@B,norm],np.c_[B,np.zeros(8)],np.c_[-B,np.zeros(8)]]),b_ub=np.r_[E[~V]-E[V][0],np.full(16,H)],A_eq=np.c_[(C-C[0])@B,np.zeros(4)],b_eq=E[V][0]-E[V],bounds=[(None,None)]*6,method='highs');
 if not lp.success:return {'status':lp.message}
 h=B@lp.x[:-1];F=E+Q@h;return dict(gap=float(F[~V].min()-F[V].max()),split=float(np.ptp(F[V])),radius=float(np.min((F[~V]-F[V][0])/np.abs(D).sum(1))),h=h.tolist(),coords=L[list(idx)].tolist(),max_bias=float(max(abs(h))))
rows=[]
for idx in dict.fromkeys([start]+sorted(seen,key=seen.get,reverse=True)[:12]):
 a=solve(idx);a['logical_gap']=seen[idx];rows.append(a)
best=max(rows,key=lambda a:a.get('gap',-np.inf));idx=tuple(np.argmin(np.linalg.norm(L[None]-np.array(best['coords'])[:,None],axis=2),axis=1));rob=solve(idx,robust=True)
for row in [best,rob]:
 h=np.array(row['h']);F=energy(idx)+Q@h; sound=exact=0
 for cl in it.product([None,0,1],repeat=4):
  mask=np.ones(len(Q),bool)
  for i,b in enumerate(cl):
   if b is not None:mask&=(Q[:,2*i]==b-1)&(Q[:,2*i+1]==-b)
  want=mask&V
  if not want.any():continue
  got=mask&(F<=F[mask].min()+1e-10);sound+=not (got&~want).any();exact+=np.array_equal(got,want)
 row.update(sound=int(sound),exact=int(exact));row['corners']=[dict(eps=e,lam=l,mu=m,eta=t,gap=float((f:=energy(idx,e,l,m,t)+Q@h)[~V].min()-f[V].max()),split=float(np.ptp(f[V]))) for e,l,m,t in it.product([5.32,5.88],[4.75,5.25],[-.33,-.31],[.56,.62])]
out=dict(unique=len(seen),rounds=rounds,rows=rows,best=best,robust=rob);(P/'erac_b17_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(unique=len(seen),rounds=rounds,baseline=rows[0],best={k:v for k,v in best.items() if k!='corners'},robust={k:v for k,v in rob.items() if k!='corners'},worst=[min(c['gap'] for c in r['corners']) for r in [best,rob]]),indent=2))
