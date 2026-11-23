"""Recompute extended candidate/refit losses and stopping evidence from artifacts."""
from training import *
from artifacts import primary_paths,effective_path,optimization_stable

def objective(model,r,lam,mask):
    d=b.dataset(r['case'],r['seed']);build=b.build(r['order']);active=r['nye'] and r['variant']!='no_coupling'
    ids,y,tr,selection=b.observation(d,r['count'],active);rp,w=b.quadrature(12)
    if r['order']==6:p,a=b.fields(model,build['sol'].qp)
    else:p=b.fields(model,build['sol'].qp,1);a=b.fields(model,rp)[1]
    reg=.5*(a.square().sum(1)*b.tensor(w)).sum();p=r['coupling']*p.ravel()
    alpha=b.fields(model,d['sp'])[1].ravel() if active else torch.empty(0)
    pred=torch.cat([alpha,b.tensor(build['M'][ids]/d['scales'][ids,None])@p]);target=b.tensor(y);m=torch.as_tensor(mask)
    data=(pred[m]-target[m]).square().mean();phys=(b.tensor(build['sol'].gap)@p).square().sum()/b.SCALES[0]**2 if r['variant']!='no_CRE' else p.sum()*0
    total=data+lam*reg+.01*phys
    grad=torch.autograd.grad(total,list(model.parameters()),allow_unused=True)
    gmax=max(float(g.abs().max()) for g in grad if g is not None)
    return dict(total=float(total.detach()),data=float(data.detach()),regularization_weighted=float((lam*reg).detach()),physics_weighted=float((.01*phys).detach()),grad_inf=gmax,validation_score=float((pred[~tr]-target[~tr]).square().mean().detach()) if selection=='spatial_holdout' else None)

def model_at(path,r):
    model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'));model.load_state_dict(torch.load(path,weights_only=True));return model

def trace_check(out,f):
    curve=(out/f['curve_file']).resolve();states_path=(out/f['iterations_file']).resolve()
    assert curve.is_relative_to(ROOT) and states_path.is_relative_to(ROOT)
    states=json.loads(states_path.read_text());accepted=[x['loss'] for x in states if x['event']=='accepted'];initial=[x['loss'] for x in states if x['event']=='initial']
    if initial:accepted=[initial[0]]+accepted
    tail=relative_tail(accepted);tail_equal=tail==f['lbfgs_tail']
    confirmation=f.get('independent_confirmation');confirmed=False
    if confirmation:
        epoch=confirmation['memory_epoch'];segment=[s for s in states if s.get('memory_epoch')==epoch]
        start=segment[0]['loss'];end=segment[-1]['loss'];delta=(end-start)/max(abs(start),1e-30)
        confirmed=(start==confirmation['start_objective'] and end==confirmation['end_objective'] and delta==confirmation['relative_change'] and sum(s['event']=='accepted' for s in segment)==confirmation['accepted_iterations'] and abs(delta)<=CONFIG['plateau_relative_threshold'] and confirmation['termination_reason'].startswith('tolerance_'))
    reason_agrees=f['termination_reason']==f['rounds'][-1]['reason']
    counters=[s['iteration'] for s in states];state_counter_preserved=all(a<=b for a,b in zip(counters,counters[1:]))
    historical_pass=f['termination_reason'].startswith('tolerance_') and tail['relative_change'] is not None and abs(tail['relative_change'])<=CONFIG['plateau_relative_threshold']
    return dict(passed=tail_equal and reason_agrees and state_counter_preserved and (historical_pass or confirmed),tail_recomputed=tail,historical_pass=historical_pass,confirmation_pass=confirmed,reason_agrees=reason_agrees,optimizer_iteration_counter_preserved=state_counter_preserved,curve=str(curve.relative_to(ROOT)))

def prefix_check(original,old_f,out,new_f):
    fields=['phase','step','total','data','source','physics','regularization_weighted','physics_weighted']
    def records(path):
        with path.open(encoding='utf8') as stream:
            for line in stream:
                r=json.loads(line)
                if r['phase'] in ['Adam','LBFGS']:yield tuple(r[k] for k in fields)
    previous=records(original/old_f['curve_file']);current=records(out/new_f['curve_file']);n=0;mismatch=None
    for n,row in enumerate(previous,1):
        actual=next(current,None)
        if row!=actual:mismatch=dict(record=n,expected=row,actual=actual);break
    return dict(passed=mismatch is None,original_records_compared=n,mismatch=mismatch,original_source=str((original/old_f['curve_file']).relative_to(ROOT)),current_source=str((out/new_f['curve_file']).relative_to(ROOT)),excluded='Wall-clock values only; all recorded loss terms, phase and step must match exactly.')

def main():
    records=[]
    for path in sorted((ROOT/'results/budget_continuation/B3').glob('*/fit.json')):
        r=json.loads(path.read_text());out=path.parent;origin=ROOT/r['original_source'].replace('\\','/');old=json.loads((origin/'fit.json').read_text());selection=json.loads((out/'candidate_selection.json').read_text());checks=[]
        for i,c in enumerate(selection['candidates']):
            f=r['optimization'][i];traced=trace_check(out,f)
            if c['reused']:
                checks.append(dict(role='candidate',lam=c['lam'],reused=True,score_equal=c['score']==old['scores'][i],trace=traced,passed=c['score']==old['scores'][i] and traced['passed']))
            else:
                model_base=ROOT/f['artifact_directory'] if f.get('precomputed_candidate') else out/f'candidate_{i:02d}'
                if f.get('precomputed_candidate'):assert model_base.resolve().is_relative_to(ROOT/'results/budget_candidate_cache/B3')
                computed=objective(model_at(model_base/'model.pt',r),r,c['lam'],f['mask'])
                loss_match=all(np.isclose(computed[k],f['final'][k],rtol=1e-10,atol=1e-13) for k in ['total','data','regularization_weighted','physics_weighted'])
                score_match=np.isclose(computed['validation_score'],c['score'],rtol=1e-10,atol=1e-13)
                prefix=prefix_check(origin,old['optimization'][i],out,f)
                checks.append(dict(role='candidate',lam=c['lam'],reused=False,computed=computed,score=c['score'],loss_match=bool(loss_match),score_match=bool(score_match),trace=traced,prefix=prefix,passed=bool(loss_match and score_match and traced['passed'] and prefix['passed'])))
        f=r['optimization'][-1];computed=objective(model_at(out/'model.pt',r),r,r['selected_lambda'],f['mask']);traced=trace_check(out,f)
        loss_match=all(np.isclose(computed[k],f['final'][k],rtol=1e-10,atol=1e-13) for k in ['total','data','regularization_weighted','physics_weighted']) and np.isclose(computed['data'],r['train_loss'],rtol=1e-10,atol=1e-13)
        prefix=prefix_check(origin,old['optimization'][-1],out,f) if r['selected_lambda']==old['selected_lambda'] else dict(passed=True,applicable=False,reason='Selected lambda changed; no original final-refit trajectory exists at this lambda.')
        schedule=f['adam_steps']==CONFIG['budgets']['B3']['adam']
        checks.append(dict(role='refit',lam=r['selected_lambda'],computed=computed,loss_match=bool(loss_match),trace=traced,prefix=prefix,full_adam_schedule=schedule,passed=bool(loss_match and traced['passed'] and prefix['passed'] and schedule)))
        chosen=b.LAM[int(np.nanargmin(r['scores']))] if r['scores'] else .01
        record=dict(path=str(path.relative_to(ROOT)),selected_lambda_correct=chosen==r['selected_lambda'],checks=checks,passed=chosen==r['selected_lambda'] and all(c['passed'] for c in checks))
        records.append(record)
    result=dict(extensions=len(records),passed=sum(r['passed'] for r in records),records=records)
    (ROOT/'audit/stability_validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))

if __name__=='__main__':main()
