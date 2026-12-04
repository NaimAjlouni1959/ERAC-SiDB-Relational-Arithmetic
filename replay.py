from pathlib import Path
import json, shutil, subprocess, sys, math, os
p=Path(__file__).resolve().parent; out=p/'replay_output'; out.mkdir(exist_ok=True)
def compare(a,b,path=''):
    if isinstance(a,bool) or isinstance(b,bool): assert a==b,path
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)): assert math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-9),(path,a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a: compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)): compare(x,y,path+'/'+str(i))
    else: assert a==b,path
for name in ['erac_m04_results.json','erac_b08_results.json','erac_m06.py','erac_m09_partial.py']:
    shutil.copy2(p/'research'/name,out/name)
for stem in ['erac_m06','erac_m09_partial']:
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,str(out/(stem+'.py'))],check=True,env=env)
    name=stem+'_results.json'; compare(json.loads((out/name).read_text()),json.loads((p/'research'/name).read_text()))
    print(stem,'matches archived results')
