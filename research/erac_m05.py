import json,itertools as it,zipfile,xml.etree.ElementTree as ET,csv,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).parent; O=P/'ERAC_M05_fixtures';O.mkdir(exist_ok=True)
R=json.loads((P/'erac_m04_results.json').read_text()); I=json.loads((P/'erac_m04_r1_results.json').read_text()); Q=np.array(list(it.product([-1,0,1],repeat=8))); X=np.array(list(it.product([0,1],repeat=4))); C=np.stack([X-1,-X],axis=2).reshape(-1,8)[X@np.array([1,1,-1,-2])==0]; V=np.isin(np.arange(len(Q)),[np.where((Q==c).all(1))[0][0] for c in C]); tol=1e-10
with zipfile.ZipFile(P/'SiDB_N2_R1_Corrective_Research_Package.zip') as z: template=z.read(next(n for n in z.namelist() if n.endswith('/RNOT_1.sqd')))
with zipfile.ZipFile(P/'siqad_v0.3.3_win64.zip') as z: (O/'exhaustive_gs.physeng').write_bytes(z.read('plugins/exhaustive_gs/exhaustive_gs.physeng'))
rows=[]; manifest=[]
for rec,interval in zip(R,I):
 name=f'G{rec["geometry"]:02}_{rec["control"]}'; p=np.array(rec['coords']); h=np.array(rec['h']); root=ET.fromstring(template); layer=root.find('./design/layer[@type="DB"]'); layer.clear();layer.set('type','DB'); sites=[]
 for k,(x,y) in enumerate(p):
  n=round(x/.384); m,l=min(it.product(range(-10,11),range(2)),key=lambda a:abs(y-.768*a[0]-.225*a[1])); err=max(abs(x-.384*n),abs(y-.768*m-.225*l)); assert err<1e-9
  d=ET.SubElement(layer,'dbdot');ET.SubElement(d,'layer_id').text='2';ET.SubElement(d,'latcoord',n=str(n),m=str(m),l=str(l));ET.SubElement(d,'physloc',x=f'{10*x:.6f}',y=f'{10*y:.6f}');ET.SubElement(d,'color').text='#ffc8c8c8';sites.append(dict(rail=['A0','A1','B0','B1','S0','S1','C0','C1'][k],n=n,m=m,l=l,x_nm=float(x),y_nm=float(y),h_eV=float(h[k])))
 ET.ElementTree(root).write(O/(name+'.sqd'),encoding='utf-8',xml_declaration=True)
 manifest.append(dict(name=name,sites=sites,valid=C.tolist(),external_potential_import='UNVERIFIED; h coefficients are not an engine-ready potential file'))
 r=np.linalg.norm(p[:,None]-p[None,:],axis=2);np.fill_diagonal(r,np.inf);J=1.43996454784255/5.6*np.exp(-r/5)/r
 L,U=interval['successful_open_intervals'][0]
 for control,hh in [('target',h),('zero',np.zeros(8))]:
  E=np.einsum('bi,ij,bj->b',Q,J,Q)/2+Q@hh;v=-Q@J-hh;D=-v[:,:,None]+v[:,None,:]-J; elig=(Q[:,:,None]!=1)&(Q[:,None,:]>Q[:,:,None]); stable=~(elig&(D< -tol)).any((1,2))
  for mu in ([-.32,-.36,L-.001,L+.001,U-.001,U+.001] if control=='target' else [-.32,-.36]):
   a=v+mu;pop=np.where(Q==-1,a<=tol,np.where(Q==1,a>=.59-tol,(a>=-tol)&(a<=.59+tol))).all(1);adm=pop&stable; gs=adm&(E<=min(E[adm],default=np.inf)+tol);rows.append(dict(candidate=name,control=control,mu_eV=mu,admissible=int(adm.sum()),valid_admissible=int((adm&V).sum()),ground=int(gs.sum()),invalid_ground=int((gs&~V).sum()),exact=bool(np.array_equal(gs,V)),ground_vectors=Q[gs].tolist()))
(O/'fixture_manifest.json').write_text(json.dumps(manifest,indent=2));(O/'python_reference.json').write_text(json.dumps(rows,indent=2));
with (O/'comparison_template.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['candidate','control','mu_eV','python_admissible','python_ground','python_exact','official_admissible','official_ground','official_exact','raw_result_filename']);w.writerows([[r['candidate'],r['control'],r['mu_eV'],r['admissible'],r['ground'],r['exact'],'','','',''] for r in rows])
(O/'README.txt').write_text('M05 verification preparation ONLY. SQD files are geometry-only drafts based on archived N2 XML; not tested in SiQAD. Open in SiQAD 0.3.3 and verify eight sites and coordinates. Use ExhaustiveGS 0.2.2, base=3, eps_r=5.6, debye=5 nm, scope=valid then ground. First run zero controls at both mu values. Target runs require verified --ext-pots-file schema, sign, units, coordinate ordering and mapping of muzm to Python mu; do not assume equivalence. Engine descriptor advertises import from PoisSolver but schema is not supplied here. Do not use QUBO mode. Export raw problem/result XML, engine version and logs. Compare charge vectors by coordinates, not engine order. Boundary tests use +/-1 meV from predicted endpoints; GUI may round muzm to two decimals, so verify actual serialized parameters or use direct engine invocation. Clamps are not implemented in these fixtures. No physical electrode realization is established. Python reference uses archived B07 predicates and tolerance 1e-10 eV.\n')
(O/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(O.iterdir()) if f.name!='SHA256SUMS.txt'))
with zipfile.ZipFile(P/'ERAC_M05_verification_fixtures.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in O.iterdir():z.write(f,f.name)
 z.write(__file__,Path(__file__).name)
print('cases',len(rows),'target exact',sum(r['exact'] for r in rows if r['control']=='target'),'zero exact',sum(r['exact'] for r in rows if r['control']=='zero'))
for r in rows:print(r['candidate'],r['control'],round(r['mu_eV'],6),r['admissible'],r['ground'],r['exact'])
