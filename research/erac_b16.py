import numpy as np,json,itertools as it
from scipy.optimize import linprog
from pathlib import Path
P=Path(__file__).parent
r=json.loads((P/'erac_b15_results.json').read_text())['4']; p=np.array(r['coords']); Q=np.array(list(it.product([-1,0,1],repeat=8))); enc=((Q.reshape(-1,4,2)<=0).all((1,2)))&((Q.reshape(-1,4,2).sum(2)==-1).all(1)); v=enc&((-Q[:,1::2])@np.array([1,1,-1,-2])==0)
def energy(eps=5.6,lam=5,mu=-.32,eta=.59):
 d=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(d,np.inf);J=1.43996454784255/eps*np.exp(-d/lam)/d;return np.einsum('bi,ij,bj->b',Q,J,Q)/2-mu*Q.sum(1)+eta*(Q==1).sum(1)
E=energy(); C=Q[v]; W=Q[~v]; ref=C[0]; D=W-ref
def metrics(F):
 sound=exact=0
 for cl in it.product([None,0,1],repeat=4):
  mask=np.ones(len(Q),bool)
  for i,b in enumerate(cl):
   if b is not None:mask&=(Q[:,2*i]==b-1)&(Q[:,2*i+1]==-b)
  want=mask&v
  if not want.any():continue
  got=mask&(F<=F[mask].min()+1e-10);sound+=int(not (got&~want).any());exact+=int(np.array_equal(got,want))
 return dict(gap=float(F[~v].min()-F[v].max()),split=float(np.ptp(F[v])),sound=sound,exact=exact)
def solve(H,B):
 n=B.shape[1]; lp=linprog([0]*n+[-1],A_ub=np.c_[-D@B,np.ones(len(W))],b_ub=E[~v]-E[v][0],A_eq=np.c_[(C-ref)@B,np.zeros(len(C))],b_eq=E[v][0]-E[v],bounds=[(-H,H)]*n+[(None,None)],method='highs'); out=dict(H=H,status=lp.message)
 if lp.success:
  h=B@lp.x[:-1];out.update(metrics(E+Q@h),h=h.tolist(),max_bias=float(max(abs(h))))
 return out
out={'replay':metrics(E+Q@r['bias']),'frontier':[solve(H,np.eye(8)) for H in [.05,.1,.15,.18,.1915602,.2,.25,.3,.5,1]],'shared':{}}
# pair common, pair antisymmetric, global common plus pair differential (bound on parameters not site amplitudes)
B=np.repeat(np.eye(4),2,axis=0);out['shared']['pair_common']=solve(1,B); A=B*np.tile([1,-1],4)[:,None];out['shared']['antisymmetric']=solve(1,A);out['shared']['global_common_plus_differential']=solve(1,np.c_[np.ones(8),A]);best=max((x for x in out['frontier'] if 'gap'in x),key=lambda x:x['gap']);h=np.array(best['h']); F=E+Q@h
out['exact_linf_radius']=float(np.min((F[~v,None]-F[v][None,:])/np.abs(W[:,None,:]-C[None,:,:]).sum(2)))
out['sensitivity']={}
for name,vals in [('eps',[5.32,5.88]),('lam',[4.75,5.25]),('mu',[-.33,-.31]),('eta',[.56,.62])]:out['sensitivity'][name]=[dict(value=a,**metrics(energy(**{name:a})+Q@h)) for a in vals]
(P/'erac_b16_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# explicit cross-coupling model h=M u, row-normalised screened coupling surrogate
R=np.linalg.norm(p[:,None]-p[None,:],axis=2); T=np.exp(-R/.5);np.fill_diagonal(T,0);T/=T.sum(1)[:,None]
out['cross_coupling']=[dict(alpha=a,**solve(.2,np.eye(8)+a*T)) for a in [0,.1,.25,.5,1]]
# minimise shared control amplitude at maximum margin
A=np.repeat(np.eye(4),2,axis=0)*np.tile([1,-1],4)[:,None];B=np.c_[np.ones(8),A];n=5;g=best['gap']-1e-10
lp=linprog([0]*n+[1],A_ub=np.vstack([np.c_[-D@B,np.zeros(len(W))],np.c_[B,-np.ones(8)],np.c_[-B,-np.ones(8)]]),b_ub=np.r_[E[~v]-E[v][0]-g,np.zeros(16)],A_eq=np.c_[(C-ref)@B,np.zeros(len(C))],b_eq=E[v][0]-E[v],bounds=[(None,None)]*n+[(0,None)],method='highs');out['shared_min_amplitude']=dict(status=lp.message)
if lp.success:
 h2=B@lp.x[:-1];out['shared_min_amplitude'].update(max_bias=float(max(abs(h2))),parameters=lp.x[:-1].tolist(),h=h2.tolist(),**metrics(E+Q@h2))
(P/'erac_b16_results.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ['cross_coupling','shared_min_amplitude']},indent=2))
