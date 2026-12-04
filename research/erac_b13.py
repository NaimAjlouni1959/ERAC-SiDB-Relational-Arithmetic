import numpy as np,itertools as it,json
from pathlib import Path
P=Path(__file__).parent
b=json.loads((P/'erac_b08_results.json').read_text())['HA']; results=[]
for d in json.loads((P/'erac_b12_results.json').read_text())['HA'][1:]:
 p=np.array(b['coords']+d['sites']); n=len(p); q=np.array(list(it.product([-1,0,1],repeat=n))); r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf); J=1.43996454784255/5.6*np.exp(-r/5)/r
 E=np.einsum('bi,ij,bj->b',q,J,q)/2+.59*(q==1).sum(1)+.32*q.sum(1)
 valid=(q[:,:4]<=0).all(1)&(-q[:,:4]@np.array([1,1,1,2])==3); fixed=(q[:,4:]==d['charges']).all(1)
 # local transition stability, exact direct energy differences via base-3 indices
 idx=np.arange(len(q)); stride=3**np.arange(n-1,-1,-1); pop=np.ones(len(q),bool); hop=pop.copy()
 for i in range(n):
  for s in [-1,1]:
   a=np.where(abs(q[:,i]+s)<=1)[0];pop[a]&=E[a+s*stride[i]]>=E[a]-1e-10
  for j in range(n):
   if i==j:continue
   a=np.where((q[:,i]<1)&(q[:,j]>-1))[0];hop[a]&=E[a+stride[i]-stride[j]]>=E[a]-1e-10
 out=dict(k=d['k'],states=len(q),fixed_gap=float(E[fixed&~valid].min()-E[fixed&valid].max()),released_gap=float(E[~valid].min()-max(min(E[(q[:,:4]==v).all(1)]) for v in np.unique(q[valid,:4],axis=0))),population_stable=int(pop.sum()),both_stable=int((pop&hop).sum()),fixed_valid_stable=int((fixed&valid&pop&hop).sum()),ground=q[E<=E.min()+1e-10].tolist(),ground_energy=float(E.min()))
 for label,domain in [('fixed',fixed),('released',np.ones(len(q),bool))]:
  sound=complete=0; modes=0; failures=[]
  for clamp in it.product([None,0,-1],repeat=4):
   mask=np.ones(len(q),bool)
   for i,x in enumerate(clamp):
    if x is not None:mask &= q[:,i]==x
   want=set(map(tuple,q[mask&valid,:4]));
   if not want:continue
   modes+=1; a=mask&domain; got=set(map(tuple,q[a&(E<=E[a].min()+1e-10),:4]));sound+=got<=want;complete+=got==want
   if got!=want:failures.append(dict(clamp=clamp,wanted=sorted(want),got=sorted(got)))
  out[label]=dict(modes=modes,sound=sound,exact=complete,failures=failures)
 results.append(out);print({k:v for k,v in out.items() if k not in ['fixed','released']},[(l,out[l]['sound'],out[l]['exact']) for l in ['fixed','released']])
(P/'erac_b13_results.json').write_text(json.dumps(results,indent=2,default=int))
