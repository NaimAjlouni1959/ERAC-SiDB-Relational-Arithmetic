import numpy as np,itertools as it,json
from pathlib import Path
P=Path(__file__).parent
old=json.loads((P/'erac_b17_results.json').read_text())['rows']; rob=json.loads((P/'erac_b18_results.json').read_text()); Q=np.array(list(it.product([-1,0,1],repeat=8))); X=np.array(list(it.product([0,1],repeat=4))); C=np.stack([X-1,-X],axis=2).reshape(-1,8)[X@np.array([1,1,-1,-2])==0]; V=np.array([tuple(q) in set(map(tuple,C)) for q in Q]); tol=1e-10
out=[]
for i in [1,2,5]:
 for kind,h in [('margin',old[i]['h']),('robust',rob[i]['robust']['h'])]:
  p=np.array(old[i]['coords']);h=np.array(h);r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf);J=1.43996454784255/5.6*np.exp(-r/5)/r;E=np.einsum('bi,ij,bj->b',Q,J,Q)/2+Q@h;v=-Q@J-h;G=E+.32*Q.sum(1)+.59*(Q==1).sum(1);a=v-.36;pop=np.where(Q==-1,a<=tol,np.where(Q==1,a>=.59-tol,(a>=-tol)&(a<=.59+tol)));D=-v[:,:,None]+v[:,None,:]-J;elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]); bad=elig&(D< -tol);rec={'geometry':i+1,'control':kind,'coords':p.tolist(),'h':h.tolist(),'G_gap':float(G[~V].min()-G[V].max()),'E_gap_all':float(E[~V].min()-E[V].max()),'sector_gap':float(E[(Q.sum(1)==-4)&((Q==1).sum(1)==0)&~V].min()-E[V].max()),'valid_split':float(np.ptp(E[V])),'population':int(pop.all(1).sum()),'valid_population':int((pop.all(1)&V).sum()),'valid_hop':int((~bad.any((1,2))&V).sum())}
  for policy in ['free_only','all_sites']:
   modes=[]
   for cl in it.product([None,0,1],repeat=4):
    mask=np.ones(len(Q),bool);free=np.ones(8,bool)
    for k,b in enumerate(cl):
     if b is not None:mask&=(Q[:,2*k]==b-1)&(Q[:,2*k+1]==-b);free[2*k:2*k+2]=False
    want=mask&V
    if not want.any():continue
    f=free if policy=='free_only' else np.ones(8,bool);adm=mask&pop[:,f].all(1)&~(bad&f[None,:,None]&f[None,None,:]).any((1,2));got=adm&(E<=min(E[adm],default=np.inf)+tol);modes.append(dict(clamp=cl,admissible=int(adm.sum()),valid_admissible=int((adm&want).sum()),ground=int(got.sum()),invalid_ground=int((got&~want).sum()),sound=bool(got.any() and not (got&~want).any()),complete=bool(np.array_equal(got,want)),gap=float(E[adm&~want].min()-E[want].max()) if (adm&~want).any() else None))
   rec[policy]={'unclamped':modes[0],'sound':sum(m['sound'] for m in modes),'complete':sum(m['complete'] for m in modes),'empty':sum(m['ground']==0 for m in modes),'modes':modes}
  out.append(rec)
(P/'erac_m04_r1_replay.json').write_text(json.dumps(out,indent=2));print(json.dumps([{k:({a:b for a,b in v.items() if a!='modes'} if isinstance(v,dict) else v) for k,v in r.items() if k not in ['coords','h']} for r in out],indent=2))
