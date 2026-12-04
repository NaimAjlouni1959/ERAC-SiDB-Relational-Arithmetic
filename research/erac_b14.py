import numpy as np,itertools as it,json
from pathlib import Path
from scipy.optimize import linprog
P=Path(__file__).parent
b=json.loads((P/'erac_b08_results.json').read_text())['HA']; out=[]
for d in json.loads((P/'erac_b12_results.json').read_text())['HA'][1:]:
 p=np.array(b['coords']+d['sites']); n=len(p); q=np.array(list(it.product([-1,0,1],repeat=n))); r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf);J=1.43996454784255/5.6*np.exp(-r/5)/r
 E=np.einsum('bi,ij,bj->b',q,J,q)/2+.59*(q==1).sum(1)+.32*q.sum(1)
 valid=(q[:,:4]<=0).all(1)&(-q[:,:4]@np.array([1,1,1,2])==3); fixed=(q[:,4:]==d['charges']).all(1); mismatch=(q[:,4:]!=d['charges']).sum(1)
 # force prescribed auxiliary pattern to be unique conditional minimizer for every active state
 A=[]; B=[]; ratios=[]
 for i in np.flatnonzero(fixed):
  w=np.flatnonzero((q[:,:4]==q[i,:4]).all(1)&~fixed)
  A.extend(q[i,4:]-q[w,4:]); B.extend(E[w]-E[i]);ratios.extend((E[i]-E[w])/mismatch[w])
 A=np.array(A);B=np.array(B);k=n-4
 # minimize maximum absolute linear bias, with 1 meV strict conditional margin
 lp=linprog([0]*k+[1],A_ub=np.vstack([np.c_[A,np.zeros(len(A))],np.c_[np.eye(k),-np.ones(k)],np.c_[-np.eye(k),-np.ones(k)]]),b_ub=np.r_[B-.001,np.zeros(2*k)],bounds=[(None,None)]*k+[(0,None)],method='highs')
 eta=max(0,max(ratios)); row={'k':k,'states':len(q),'comparisons':len(B),'penalty_threshold_eV':eta,'linear_bias_eV':lp.x[:-1].tolist(),'max_bias_eV':lp.x[-1]}
 for label,F in [('penalty',E+(eta+.001)*mismatch),('linear',E+q[:,4:]@lp.x[:-1])]:
  eff=np.array([F[(q[:,:4]==v).all(1)].min() for v in q[fixed,:4]]); cv=valid[fixed];sound=exact=0
  for clamp in it.product([None,0,-1],repeat=4):
   mask=np.ones(len(eff),bool)
   for j,x in enumerate(clamp):
    if x is not None:mask &= q[fixed,j]==x
   want=mask&cv
   if not want.any():continue
   got=mask&(eff<=eff[mask].min()+1e-10);sound+=int(not (got&~want).any());exact+=int(np.array_equal(got,want))
  row[label]={'gap_eV':float(eff[~cv].min()-eff[cv].max()),'splitting_eV':float(np.ptp(eff[cv])),'sound':sound,'exact':exact}
 out.append(row)
print(json.dumps(out,indent=2));(P/'erac_b14_results.json').write_text(json.dumps(out,indent=2))
