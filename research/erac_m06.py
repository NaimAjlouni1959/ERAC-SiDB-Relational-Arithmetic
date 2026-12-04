import numpy as np, itertools as it,json
from pathlib import Path
P=Path(__file__).parent; tol=1e-10
R=json.loads((P/'erac_m04_results.json').read_text()); b=json.loads((P/'erac_b08_results.json').read_text())['HA']; out=[]
for rec in R+[dict(geometry='single',control='B08',coords=b['coords'],h=b['fits']['4']['u'])]:
 p=np.array(rec['coords']);h=np.array(rec['h']);n=len(h); Q=np.array(list(it.product([-1,0,1],repeat=n))); X=np.array(list(it.product([0,1],repeat=4))); X=X[X@np.array([1,1,-1,-2])==0]; C=np.stack([X-1,-X],axis=2).reshape(-1,8) if n==8 else -np.c_[X[:,:2],1-X[:,2:]]; V=np.array([tuple(q) in set(map(tuple,C)) for q in Q]);r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf)
 def evaluate(eps,lam,mu,eta):
  J=1.43996454784255/eps*np.exp(-r/lam)/r; E=np.einsum('bi,ij,bj->b',Q,J,Q)/2+Q@h;v=-Q@J-h;a=v+mu;pop=np.where(Q==-1,a<=tol,np.where(Q==1,a>=eta-tol,(a>=-tol)&(a<=eta+tol))).all(1);D=-v[:,:,None]+v[:,None,:]-J;elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]);adm=pop&~(elig&(D< -tol)).any((1,2));gs=adm&(E<=min(E[adm],default=np.inf)+tol);G=E-mu*Q.sum(1)+eta*(Q==1).sum(1);return dict(eps=eps,lam=lam,mu=mu,eta=eta,valid_adm=int((adm&V).sum()),admissible=int(adm.sum()),exact=bool(np.array_equal(gs,V)),sound=bool(gs.any() and not (gs&~V).any()),split=float(np.ptp(E[V])),G_gap=float(G[~V].min()-G[V].max()),E_gap=float(E[adm&~V].min()-E[V].max()) if (adm&~V).any() else None)
 nominal=evaluate(5.6,5,-.36,.59); corners=[evaluate(*s) for s in it.product([5.32,5.88],[4.75,5.25],[-.37,-.35],[.56,.62])];span=np.ptp(p,axis=0);out.append(dict(name=f'{rec["geometry"]}_{rec["control"]}',sites=n,span=span.tolist(),area=float(np.prod(span)),max_h=float(max(abs(h))),nominal=nominal,corners=corners,exact=sum(x['exact'] for x in corners),sound=sum(x['sound'] for x in corners),all_valid=sum(x['valid_adm']==4 for x in corners),max_split=max(x['split'] for x in corners)))
(P/'erac_m06_results.json').write_text(json.dumps(out,indent=2));
for x in out:print({k:v for k,v in x.items() if k!='corners'})
