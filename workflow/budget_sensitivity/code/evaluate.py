"""Apply the unchanged baseline adaptive high-order response metric to saved fits."""
from training import *
from functools import lru_cache
import argparse

@lru_cache(maxsize=3)
def operator(order):
    with np.load(BASELINE_ROOT/'operator_cache'/f'{order}.npz') as a:return {k:a[k] for k in ['qp','M','Ms']}

@lru_cache(maxsize=20)
def truth(case,order):
    op=operator(order);p=b.fields(b.Truth(case),op['qp'],1).detach().numpy().ravel()
    return (op['M']@p).reshape(-1,3),(op['Ms']@p).reshape(-1,3)

def evaluate(out):
    if (out/'endpoint.json').exists():return
    start=time.perf_counter();r=json.loads((out/'fit.json').read_text())
    model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'))
    model.load_state_dict(torch.load(out/'model.pt',weights_only=True))
    prev=None;chain=[];d=b.dataset(r['case'],r['seed'])
    for order in CONFIG['response_orders']:
        op=operator(order);p=r['coupling']*b.fields(model,op['qp'],1).detach().numpy().ravel()
        pred=(op['M']@p).reshape(-1,3);ps=(op['Ms']@p).reshape(-1,3);ref,ref_m=truth(r['case'],order)
        err=b.metric(pred,ref,[1,1,2])
        change=None if prev is None else float(np.linalg.norm((prev-pred)*np.sqrt([1,1,2]))/np.linalg.norm(ref*np.sqrt([1,1,2])))
        np.savez_compressed(out/f'response_{order}.npz',stress=pred,truth=ref,mechanical_stress=ps,truth_mechanical_stress=ref_m)
        chain.append(dict(order=order,stress_error=err,response_change=change))
        if change is not None and change<CONFIG['response_threshold']:break
        prev=pred
    ids=np.array(d['order'][:r['count']],dtype=int);ids=ids[ids%5<3]
    fitted=ps[ids//5,ids%5]/d['scales'][ids];obs=d['ym'][ids]/d['scales'][ids]
    endpoint=dict(key=r['key'],budget=r['budget'],initialization_seed=r['initialization_seed'],stress_error=err,
        evaluation_order=order,response_change=change,response_converged=change<CONFIG['response_threshold'],
        high_order_stress_observation_rmse=float(np.sqrt(np.mean((fitted-obs)**2))) if len(ids) else None,
        response_seconds=time.perf_counter()-start,chain=chain,
        source_operator=f'baseline/operator_cache/{order}.npz',metric='baseline benchmark.metric; tensor weights (1,1,2); independently evaluated truth denominator')
    (out/'endpoint.json').write_text(json.dumps(endpoint,indent=2),encoding='utf8')

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
    while True:
        count=0
        for path in sorted((ROOT/'results').glob('B*/*/fit.json')):
            if not (path.parent/'endpoint.json').exists():evaluate(path.parent);count+=1
        print(json.dumps(dict(evaluated=count,total=sum(1 for _ in (ROOT/'results').glob('B*/*/endpoint.json')))),flush=True)
        if not a.watch:break
        time.sleep(45)

if __name__=='__main__':main()
