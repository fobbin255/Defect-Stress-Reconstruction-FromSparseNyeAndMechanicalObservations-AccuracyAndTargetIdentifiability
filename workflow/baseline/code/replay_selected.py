"""Independent deterministic replay of a complete five-seed setting."""
from benchmark import *
from concurrent.futures import ProcessPoolExecutor
def work(seed):
    d=dataset('smooth',seed);rr=[]
    for method in ['PINN','SF32','SF128']:
        j=dict(case='smooth',seed=seed,count=10,nye=True,order=6,method=method,variant='full',kind='verification',coupling=1.)
        r=neural(d,10,True,seed) if method=='PINN' else linear(d,10,True,'SF',int(method[2:]))
        k=key(j);a=np.load(HERE/'fits'/(k+'.npz'));meta=json.loads((HERE/'fits'/(k+'.json')).read_text());difference=float(np.max(abs(r['stress']-a['stress'])))
        assert np.allclose(r['stress'],a['stress'],rtol=1e-10,atol=1e-12) and r['selected_lambda']==meta['selected_lambda']
        save(HERE/'validation/replay_selected',k,r,d,j);rr.append(dict(seed=seed,method=method,max_stress_difference=difference,selected_lambda=r['selected_lambda'],seconds=r['seconds']))
    return rr
def main():
    rr=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for a in pool.map(work,SEEDS):rr.extend(a)
    (HERE/'validation/independent_replay.json').write_text(json.dumps(dict(status='pass',rows=rr,max_difference=max(r['max_stress_difference'] for r in rr)),indent=2));print('Replay passed:',len(rr))
if __name__=='__main__':main()
