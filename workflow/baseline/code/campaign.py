from benchmark import *
from concurrent.futures import ProcessPoolExecutor,as_completed
def jobs():
    result=[]
    def add(c,s,m,nye,order,kind,variants=False):
        methods=['PINN','SF32','TE32','TA32','SF128','TE128','TA128']
        for method in methods:result.append(dict(case=c,seed=s,count=m,nye=nye,order=order,method=method,variant='full',kind=kind,coupling=1.))
        if variants:
            for v,k in [('sign_flip',-1.),('scale_half',.5),('scale_double',2.)]:result.append(dict(case=c,seed=s,count=m,nye=nye,order=order,method='PINN',variant=v,kind='kinematic',coupling=k))
    for c in CASES:
      for s in SEEDS:
        for m in COUNTS:
          for nye in [False,True]:add(c,s,m,nye,6,'main',m==10 and nye)
        for v in ['no_CRE','no_coupling','wide','sine']:result.append(dict(case=c,seed=s,count=10,nye=True,order=6,method='PINN',variant=v,kind='ablation',coupling=1.))
        for m in [10,45]:add(c,s,m,True,10,'order',m==10)
    for c in PROTOCOL['extra_sources']:
      for s in SEEDS:
        for m in [10,45]:add(c,s,m,True,6,'shift')
    return result
def work(group):
    for j in group:
        k=key(j)
        if (HERE/'fits'/(k+'.json')).exists():continue
        d=dataset(j['case'],j['seed']);method=j['method']
        r=neural(d,j['count'],j['nye'],j['seed'],order=j['order'],variant=j['variant'],coupling=j['coupling']) if method=='PINN' else linear(d,j['count'],j['nye'],method[:2],int(method[2:]),j['order'])
        row=save(HERE/'fits',k,r,d,j);print(k,round(row['seconds'],2),flush=True)
def main():
    js=jobs();(HERE/'fits').mkdir(exist_ok=True);(HERE/'audit/jobs.json').write_text(json.dumps(js,indent=2))
    groups=[[j for j in js if j['case']==c and j['seed']==s] for c in CASES+PROTOCOL['extra_sources'] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(work,g) for g in groups]
        for f in as_completed(futures):f.result()
    assert all((HERE/'fits'/(key(j)+'.json')).exists() for j in js)
    (HERE/'fits/COMPLETE.json').write_text(json.dumps(dict(status='complete',fits=len(js))))
if __name__=='__main__':main()
