import itertools as it,json
from pathlib import Path
from collections import Counter
from scipy.optimize import linprog
import numpy as np
R={}
for name,w in [('equality',[1,-1]),('complement',[1,1]),('HA',[1,1,-1,-2]),('FA',[1,1,1,-1,-2])]:
 n=len(w); target=int(name=='complement'); X=list(it.product(range(2),repeat=n)); E={x:(sum(a*b for a,b in zip(w,x))-target)**2 for x in X}; modes=Counter(); gaps=[]
 for clamp in it.product([-1,0,1],repeat=n):
  A=[x for x in X if all(c==-1 or c==v for c,v in zip(clamp,x))]; V={x for x in A if E[x]==0}; G={x for x in A if E[x]==min(E[y] for y in A)}
  if V:
   assert V==G; modes['compatible']+=1; modes['unique' if len(V)==1 else 'multiple']+=1
   if len(A)>len(V):gaps.append(min(E[x] for x in A if x not in V))
  else:modes['incompatible']+=1
 # sign switching for the explicit penalty
 orientations=sum(all(s[i]*s[j]*w[i]*w[j]>0 for i,j in it.combinations(range(n),2)) for s in it.product([-1,1],repeat=n))
 R[name]={'states':len(X),'valid':sum(v==0 for v in E.values()),'modes':dict(modes),'min_gap':min(gaps),'sign_compatible_orientations':orientations}
# exact replay of existing EC07 penalty, all boundary conditions over six inputs and three output bits; auxiliary remains free
X=list(it.product(range(2),repeat=10)); E={}; valid=set()
for x in X:
 a,b,c,d,e,f,y0,y1,y2,z=x; Y=y0+2*y1+4*y2; T=c+d+2*(z+e+f); r=T-2*Y; P=a*b-2*a*z-2*b*z+3*z; E[x]=r*(r-1)//2+P
 if Y==a*b+c*d+e+f and z==a*b:valid.add(x)
assert {x for x in X if E[x]==0}==valid
# enumerate compatible clamps by expanding each state into all its partial assignments
mins={}; good=Counter(); ground=Counter()
for x,v in E.items():
 for mask in range(512):
  k=tuple(x[i] if mask>>i&1 else -1 for i in range(9))
  if k not in mins or v<mins[k]:mins[k]=v;ground[k]=1
  elif v==mins[k]:ground[k]+=1
  if x in valid:good[k]+=1
assert all(mins[k]==0 and ground[k]==v for k,v in good.items())
R['EC07']={'states':len(X),'valid':len(valid),'min_invalid_gap':min(v for x,v in E.items() if x not in valid),'clamps':len(mins),'compatible':len(good),'incompatible':len(mins)-len(good),'unique':sum(v==1 for v in good.values())}
Path(__file__).with_name('erac_level_b_initial_results.json').write_text(json.dumps(R,indent=2));print(json.dumps(R,indent=2))
