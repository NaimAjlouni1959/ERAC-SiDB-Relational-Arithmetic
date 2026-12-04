import numpy as np,json,itertools
from scipy.optimize import brentq
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import linprog
from pathlib import Path
lam=5.; eps=5.6
J=lambda r:1.43996454784255/eps*np.exp(-r/lam)/r
d=brentq(lambda d:J(d/np.sqrt(3))/J(d)-2, .001,100)
# planar H-Si(100) lattice coordinate convention, nm; two dimer sites per cell
pts=np.array([(i*.384,j*.768+k*.225) for i in range(-5,6) for j in range(-3,4) for k in range(2)])
# carry anchored at origin, three unit sites; screen by coefficient mismatch
r=np.linalg.norm(pts,axis=1); ids=np.where((r>0)&(r<=2.5))[0]; candidates=[]
for ix in itertools.combinations(ids,3):
 p=pts[list(ix)]; a=J(pdist(p)); b=J(r[list(ix)]); v=np.r_[a,b/2]; scale=v.mean(); err=np.max(abs(v/scale-1)); candidates.append((err,ix,scale))
candidates.sort(); results=[]
# oriented bits y=(a,b,1-s,1-c), valid weighted sum 3
X=np.array(list(itertools.product([0,1],repeat=4))); valid=X@np.array([1,1,1,2])==3
# free independent onsite energies, exact degeneracy valid, maximise gap
for err,ix,scale in candidates[:100]:
 p=np.vstack([pts[list(ix)],[0,0]]); M=squareform(J(pdist(p))); pair=np.einsum('bi,ij,bj->b',X,M,X)/2
 A=np.c_[X[valid],-np.ones(valid.sum()),np.zeros(valid.sum())]; B=np.c_[-X[~valid],np.ones((~valid).sum()),np.ones((~valid).sum())]
 fit=linprog([0,0,0,0,0,-1],A_ub=B,b_ub=pair[~valid],A_eq=A,b_eq=-pair[valid],bounds=[(None,None)]*6,method='highs')
 if fit.success: results.append(dict(error=float(err),coords=p.tolist(),gap=float(fit.x[-1]),onsite=fit.x[:4].tolist(),valid_energy=float(fit.x[4])))
results.sort(key=lambda x:-x['gap']); out=dict(lambda_nm=lam,epsilon=eps,continuous_HA_unit_distance_nm=d,continuous_HA_carry_distance_nm=d/np.sqrt(3),lattice_candidates=len(candidates),best_coefficient_error=candidates[0][0],best_coefficient_coords=np.vstack([pts[list(candidates[0][1])],[0,0]]).tolist(),lp_success=len(results),best_gap=results[0] if results else None,results=results)
Path(__file__).with_name('erac_b06_geometry_results.json').write_text(json.dumps(out,indent=2)); print({k:v for k,v in out.items() if k!='results'})
