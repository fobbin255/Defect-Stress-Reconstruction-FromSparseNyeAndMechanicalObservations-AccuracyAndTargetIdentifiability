"""Complete paired 24x24 source-metric control after the diagnostic audit."""
from benchmark import *
from concurrent.futures import ProcessPoolExecutor
def jobs():
    rr=[]
    for c in CASES:
      for seed in SEEDS:
       for m in [10,45]:
        for method in ['PINN','SF32','TE32','TA32','SF128','TE128','TA128']:
            rr.append(dict(case=c,seed=seed,count=m,nye=True,order=6,method=method,variant='quad24',kind='quadrature',coupling=1.,reg_q=24))
        if m==10:
          for variant,k in [('sign_flip',-1.),('scale_half',.5),('scale_double',2.)]:rr.append(dict(case=c,seed=seed,count=m,nye=True,order=6,method='PINN',variant='quad24_'+variant,kind='quadrature',coupling=k,reg_q=24))
    return rr
def work(group):
    for j in group:
        k=key(j);out=HERE/'quadrature_fits'
        if (out/(k+'.json')).exists():continue
        d=dataset(j['case'],j['seed']);method=j['method']
        r=neural(d,j['count'],True,j['seed'],variant=j['variant'],coupling=j['coupling'],reg_q=24) if method=='PINN' else linear(d,j['count'],True,method[:2],int(method[2:]),reg_q=24)
        save(out,k,r,d,j);print(k,round(r['seconds'],2),flush=True)
def main():
    js=jobs();(HERE/'audit/quadrature_jobs.json').write_text(json.dumps(js,indent=2));groups=[[j for j in js if j['case']==c and j['seed']==s] for c in CASES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(work,groups):pass
    (HERE/'quadrature_fits/COMPLETE.json').write_text(json.dumps(dict(status='complete',fits=len(js),neural=75,linear=180)))
if __name__=='__main__':main()
