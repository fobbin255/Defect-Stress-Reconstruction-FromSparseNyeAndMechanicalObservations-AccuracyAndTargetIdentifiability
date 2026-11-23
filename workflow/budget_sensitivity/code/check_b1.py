"""Numerical per-field / per-array / per-parameter comparison to baseline."""
from training import *

def main():
    rows=[]
    old_endpoints={r['key']:r for r in json.loads((BASELINE_ROOT/'response/endpoints.json').read_text()) if r['folder']=='fits'}
    fields=['selected_lambda','scores','selection','train_count','validation_count','train_loss','failed','closure_calls','history','stress_error_train_operator','eta_error','poor_data_fit']
    for p in sorted((ROOT/'results/B1').glob('*/fit.json')):
        r=json.loads(p.read_text());k=r['key'];old=json.loads((BASELINE_ROOT/'fits'/f'{k}.json').read_text())
        checks={}
        for name in fields:
            if isinstance(old[name],(str,bool)):
                checks[name]=dict(exact=r[name]==old[name])
            else:
                x=np.array(r[name]);y=np.array(old[name]);checks[name]=dict(exact=bool(np.array_equal(x,y)),max_abs_difference=float(np.max(np.abs(x-y))) if x.size else 0.,allclose=bool(np.allclose(x,y,rtol=1e-10,atol=1e-12)))
        with np.load(p.parent/'prediction.npz') as x,np.load(BASELINE_ROOT/'fits'/f'{k}.npz') as y:
            for name in y.files:
                checks['array:'+name]=dict(exact=bool(np.array_equal(x[name],y[name])),max_abs_difference=float(np.max(np.abs(x[name]-y[name]))),allclose=bool(np.allclose(x[name],y[name],rtol=1e-10,atol=1e-12)))
        x=torch.load(p.parent/'model.pt',weights_only=True);y=torch.load(BASELINE_ROOT/'fits'/f'{k}.pt',weights_only=True)
        for name in y:
            checks['weight:'+name]=dict(exact=bool(torch.equal(x[name],y[name])),max_abs_difference=float((x[name]-y[name]).abs().max()),allclose=bool(torch.allclose(x[name],y[name],rtol=1e-10,atol=1e-12)))
        ep=p.parent/'endpoint.json'
        if ep.exists():
            now=json.loads(ep.read_text());old_ep=old_endpoints[k]
            for name in ['stress_error','evaluation_order','response_change','high_order_stress_observation_rmse']:
                checks['endpoint:'+name]=dict(exact=now[name]==old_ep[name],max_abs_difference=abs(now[name]-old_ep[name]),allclose=bool(np.isclose(now[name],old_ep[name],rtol=1e-10,atol=1e-12)))
            with np.load(p.parent/f"response_{now['evaluation_order']}.npz") as x,np.load(BASELINE_ROOT/'response'/str(old_ep['evaluation_order'])/(k+'.npz')) as y:
                for name in ['stress','truth']:
                    checks['response_array:'+name]=dict(exact=bool(np.array_equal(x[name],y[name])),max_abs_difference=float(np.max(np.abs(x[name]-y[name]))),allclose=bool(np.allclose(x[name],y[name],rtol=1e-10,atol=1e-12)))
        rows.append(dict(key=k,all_exact=all(v['exact'] for v in checks.values()),all_within_tolerance=all(v.get('allclose',v['exact']) for v in checks.values()),checks=checks))
    result=dict(n=len(rows),exact=sum(r['all_exact'] for r in rows),within_tolerance=sum(r['all_within_tolerance'] for r in rows),excluded=['wall-clock duration, which is not deterministic'],rows=rows)
    (ROOT/'audit/b1_reproduction.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    if not all(r['all_within_tolerance'] for r in rows):print('DIFFERENCES REQUIRE EXPLANATION')

if __name__=='__main__':main()
