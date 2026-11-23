"""Paired scalar acquisitions; every neural member and selection is retained."""
from benchmark import *
from concurrent.futures import ProcessPoolExecutor

def select_ensemble(stress,mechanics,initial,budget=5):
    t=(stress-stress.mean(0)).reshape(5,-1).T/2
    h=(mechanics-mechanics.mean(0)).T/2;cov=np.eye(5);chosen=list(map(int,initial))
    for _ in range(budget):
        cand=[i for i in range(45) if i not in chosen];v=h[cand]@cov
        score=np.sum((t@v.T)**2,axis=0)/(.01**2+np.sum(v*h[cand],axis=1))
        j=int(np.argmax(score));r=cand[j];cov-=np.outer(v[j],v[j])/(.01**2+v[j]@h[r]);chosen.append(r)
    return chosen

def select_linear(d,initial,dim,budget=5):
    b=build();g=linear_space(6,dim);ar=(d['sites'][:,None]*2+np.arange(2)).ravel()
    M=(b['M']@g['P'])/d['scales'][:,None];H=np.r_[g['A'][ar],M[initial]]
    cov=np.linalg.inv(np.eye(dim)+H.T@H/.01**2)
    S=g['S']*np.tile(np.sqrt([1,1,2]),len(b['ev']))[:,None];chosen=list(map(int,initial))
    for _ in range(budget):
        cand=[i for i in range(45) if i not in chosen];v=M[cand]@cov
        score=np.sum((S@v.T)**2,axis=0)/(.01**2+np.sum(v*M[cand],axis=1))
        j=int(np.argmax(score));r=cand[j];cov-=np.outer(v[j],v[j])/(.01**2+v[j]@M[r]);chosen.append(r)
    return chosen

def work(case,seed):
    out=HERE/'ensemble_fits';out.mkdir(exist_ok=True);b=build();d=dataset(case,seed);initial=d['order'][:10]
    def members(name,ids):
        rr=[]
        for k in range(5):
            key=f'{case}_{seed}_{name}_{k}';meta=dict(case=case,seed=seed,count=len(ids),nye=True,order=6,method='PINN',variant='full',kind='ensemble',design=name,member=k,init_seed=10000+seed*10+k,coupling=1.,ids=list(map(int,ids)))
            if (out/(key+'.json')).exists():
                a=np.load(out/(key+'.npz'));rr.append({x:a[x] for x in ['stress','p']});continue
            r=neural(d,len(ids),True,meta['init_seed'],ids=ids);save(out,key,r,d,meta);rr.append(r);print(key,round(r['seconds'],2),flush=True)
        return rr
    rr=members('initial',initial);stress=np.stack([r['stress']*np.sqrt([1,1,2]) for r in rr]);mech=np.stack([b['M']@r['p']/d['scales'] for r in rr])
    tic=time.perf_counter();en=select_ensemble(stress,mech,initial);te=time.perf_counter()-tic
    tic=time.perf_counter();l32=select_linear(d,initial,32);t32=time.perf_counter()-tic
    tic=time.perf_counter();l128=select_linear(d,initial,128);t128=time.perf_counter()-tic
    rng=np.random.default_rng(900000+seed);random=list(map(int,initial))+list(map(int,rng.choice([i for i in range(45) if i not in initial],5,replace=False)))
    designs={'ensemble':en,'linear32':l32,'linear128':l128,'random':random}
    (HERE/'designs'/f'{case}_{seed}.json').write_text(json.dumps(dict(case=case,seed=seed,initial=list(map(int,initial)),designs=designs,selection_seconds=dict(ensemble=te,linear32=t32,linear128=t128)),indent=2))
    for name,ids in designs.items():
        assert len(set(ids))==15 and ids[:10]==list(initial)
        members(name,ids)
        for dim in [32,128]:
          for prior in ['SF','TE','TA']:
            key=f'linear_{case}_{seed}_{name}_{prior}{dim}'
            if (out/(key+'.json')).exists():continue
            r=linear(d,15,True,prior,dim,ids=ids);save(out,key,r,d,dict(case=case,seed=seed,count=15,nye=True,order=6,method=f'{prior}{dim}',variant='full',kind='design_linear',design=name,coupling=1.,ids=ids))

def main():
    (HERE/'designs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(work,c,s) for c in ['localized','nonsmooth'] for s in SEEDS]
        for f in fs:f.result()
    (HERE/'designs/COMPLETE.json').write_text(json.dumps(dict(status='complete',outer_settings=10,members_per_group=5,neural_fits=250,linear_fits=240)))
if __name__=='__main__':main()
