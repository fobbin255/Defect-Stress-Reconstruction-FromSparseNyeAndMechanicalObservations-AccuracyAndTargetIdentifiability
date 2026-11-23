"""Post-hoc B3 stability completion, preserving every original B3 endpoint.

Only unresolved candidates are repeated. Stable candidate scores are reused with
explicit provenance. Refit continuation preserves the selected objective; if the
selected lambda changes, the refit starts from its prescribed original seed.
"""
from training import *
import argparse, copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from evaluate import evaluate

DEST=ROOT/'results/stability/B3'
PLAN=dict(status='candidate',posthoc=True,trigger='B3 candidate or refit fails tolerance plus historical-window plateau',
    unchanged=['physics','loss arithmetic','observations','spatial folds','seed list','lambda grid','Adam schedules','response metric'],
    candidate_adam=1500,refit_adam=3000,lbfgs_round=500,max_rounds=200,tolerance_grad=1e-7,tolerance_change=1e-9,
    historical_window=50,relative_plateau_threshold=.01,
    rule='First accept tolerance exit plus <=1% historical final-50-accepted-step change. If a tolerance exit has a steep historical tail, clear only L-BFGS memory and continue the identical objective to another tolerance exit. Accept only if this independent continuation changes objective by <=1%; record actual accepted steps, including zero. No duplicated zero steps are counted as accepted updates.',
    score_reuse='Original B3 candidates already meeting tolerance+historical plateau retain exact scores. Unresolved candidates are rerun from their original initialization with unchanged candidate Adam steps, then extended. Selection is recomputed over all six scores.',
    refit='When lambda is unchanged, continue the original B3 refit model with fresh L-BFGS memory (no extra Adam). When lambda changes, use original initialization and 3000 Adam. All extensions are separate artifacts.',
    interpretation='Stationarity and repeatability under this optimizer are local numerical diagnostics, not global optimality.')

def qualifies(f):return f['optimizer_tolerance_reached'] and f['trailing_50_plateau']

class StableTrace(FitTrace):
    def __init__(self,owner,*args):
        super().__init__(owner,*args);self.role=owner.role;self.confirmation=None;self.stability_pass=False;self.model=None
    def optimize(self,opt,closure):
        self.optimizer=opt;self.phase='LBFGS';self.step=0;anchor=None;epoch=0
        for repeat in range(PLAN['max_rounds']):
            before=len(opt.audit_iterations);tic=time.perf_counter();opt.step(closure)
            states=opt.audit_iterations[before:]
            for item in states:item['memory_epoch']=epoch
            accepted=[x['loss'] for x in opt.audit_iterations if x['event']=='accepted']
            if opt.audit_iterations:accepted=[opt.audit_iterations[0]['loss']]+accepted
            tail=relative_tail(accepted);end=states[-1]['loss'];reason=opt.audit_reason
            record=dict(round=repeat,memory_epoch=epoch,reason=reason,seconds=time.perf_counter()-tic,accepted_iterations=sum(s['event']=='accepted' for s in states),tail=tail,total_iterations=sum(s['event']=='accepted' for s in opt.audit_iterations),func_evals=len([s for s in self.records if s['phase']=='LBFGS']))
            self.rounds.append(record)
            (self.owner.out/'live.json').write_text(json.dumps(dict(role=self.role,lam=self.lam,round=record,updated_unix=time.time()),indent=2),encoding='utf8')
            torch.save(dict(model=self.model.state_dict(),optimizer=opt.state_dict(),round=repeat,role=self.role,lam=self.lam),self.owner.out/'checkpoint.pt')
            if reason.startswith('tolerance_'):
                if anchor is not None:
                    drift=(end-anchor)/max(abs(anchor),1e-30)
                    self.confirmation=dict(start_objective=anchor,end_objective=end,relative_change=drift,memory_epoch=epoch,accepted_iterations=sum(s['event']=='accepted' and s['memory_epoch']==epoch for s in opt.audit_iterations),termination_reason=reason)
                    if abs(drift)<=PLAN['relative_plateau_threshold']:
                        self.stability_pass=True;break
                if tail['relative_change'] is not None and abs(tail['relative_change'])<=PLAN['relative_plateau_threshold']:
                    self.stability_pass=True;break
                anchor=end;epoch+=1;opt.state.clear()
        self.phase='final';self.step=0
    def summary(self):
        r=super().summary();r.update(stability_pass=self.stability_pass,independent_confirmation=self.confirmation,criterion='historical plateau or independently confirmed optimizer-tolerance endpoint')
        return r

class StableAudit(Audit):
    def __init__(self,out,role,init_seed=None,start_state=None):
        super().__init__('B3','fixed',init_seed);self.out=out;self.role=role;self.start_state=start_state
    def begin(self,*args):return StableTrace(self,*args)

def one_source():
    src=NEURAL_SOURCE
    src=replace_once(src,'reg_q=12,audit=None):','reg_q=12,audit=None,lam_override=.01,mask_override=None):')
    src=replace_once(src,'model=Potential(arch);opt=torch.optim.Adam(model.parameters(),lr=.006);mask=torch.as_tensor(mask);history=[]',
        'model=Potential(arch);trace.model=model\n        if audit.start_state is not None:model.load_state_dict(audit.start_state)\n        opt=torch.optim.Adam(model.parameters(),lr=.006);mask=torch.as_tensor(mask);history=[]')
    pos=src.index('    lams=[.01]')
    ending=src[src.index('    model,history,loss=fit(chosen,'):]
    ending=replace_once(ending,'fit(chosen,np.ones(len(y),bool),steps)','fit(chosen,mask_override,steps)')
    src=src[:pos]+"    chosen=lam_override;scores=[]\n"+ending
    ns=b.__dict__.copy();exec(compile(src,'<budget_sensitivity stability single-fit>','exec'),ns);return ns['neural'],src

one_fit,SOURCE=one_source()

def fit_single(job,out,role,lam,mask,steps,start_state=None,init_seed=None):
    out.mkdir(parents=True,exist_ok=True)
    d=b.dataset(job['case'],job['seed']);audit=StableAudit(out,role,init_seed,start_state)
    r=one_fit(d,job['count'],job['nye'],job['seed'],order=job['order'],variant=job['variant'],coupling=job['coupling'],steps=steps,audit=audit,lam_override=lam,mask_override=mask)
    summary=audit.save(out)[0];summary['artifact_directory']=str(out.relative_to(ROOT)).replace('\\','/');torch.save(r['model'].state_dict(),out/'model.pt')
    (out/'single_fit.json').write_text(json.dumps({k:v for k,v in r.items() if k not in ['model','stress','eta','p']},indent=2),encoding='utf8')
    return r,summary

def process(pathstr):
    original=Path(pathstr);r0=json.loads((original/'fit.json').read_text());key=r0['key'];out=DEST/original.name
    if (out/'fit.json').exists():return dict(key=key,status='existing')
    if DEST==ROOT/'results/stability/B3' and (ROOT/'audit/auxiliary_retirement.json').exists():
        return dict(key=key,original=original.name,status='retired_before_unstarted_auxiliary_fit')
    job={k:r0[k] for k in ['case','seed','count','nye','order','method','variant','kind','coupling','key','scope_reasons']}
    init_seed=r0['initialization_seed'];d=b.dataset(job['case'],job['seed']);active=job['nye'] and job['variant']!='no_coupling'
    ids,y,tr,selection=b.observation(d,job['count'],active);out.mkdir(parents=True,exist_ok=True);tic=time.perf_counter()
    scores=list(r0['scores']);candidate_records=[]
    if scores:
        for i,lam in enumerate(b.LAM):
            f=r0['optimization'][i];rec=dict(lam=lam,original_score=scores[i],original_source=str(original.relative_to(ROOT))+f'/fit.json#optimization[{i}]')
            if qualifies(f):rec.update(reused=True,score=scores[i],optimization=f)
            else:
                sub=out/f'candidate_{i:02d}';saved=sub/'candidate_result.json'
                if saved.exists():rec.update(json.loads(saved.read_text()))
                else:
                    rr,ss=fit_single(job,sub,'candidate',lam,tr,1500,init_seed=init_seed)
                    sol=b.build(job['order']);M=b.tensor(sol['M'][ids]/d['scales'][ids,None]);p=job['coupling']*b.fields(rr['model'],sol['sol'].qp,1).ravel()
                    pred=torch.cat([b.fields(rr['model'],d['sp'])[1].ravel() if active else torch.empty(0),M@p])
                    score=float((pred[~tr]-b.tensor(y)[~tr]).square().mean().detach())
                    rec.update(reused=False,score=score,optimization=ss,source=str(saved.relative_to(ROOT)))
                    saved.write_text(json.dumps(rec,indent=2),encoding='utf8')
                scores[i]=rec['score']
            candidate_records.append(rec)
    chosen=b.LAM[int(np.nanargmin(scores))] if scores and np.isfinite(scores).any() else .01
    (out/'candidate_selection.json').write_text(json.dumps(dict(original_lambda=r0['selected_lambda'],selected_lambda=chosen,scores=scores,candidates=candidate_records),indent=2),encoding='utf8')
    if chosen==r0['selected_lambda'] and qualifies(r0['optimization'][-1]):
        model=b.Potential({'wide':'wide','sine':'sine'}.get(job['variant'],'tanh'));model.load_state_dict(torch.load(original/'model.pt',weights_only=True))
        a=np.load(original/'prediction.npz');rr={k:r0[k] for k in ['train_loss','failed','closure_calls','history','selection','train_count','validation_count','seconds']}
        rr.update(model=model,stress=a['stress'],eta=a['eta'],p=a['p']);refit_summary=dict(r0['optimization'][-1],reused_original=True,original_source=str(original.relative_to(ROOT)))
    else:
        same=chosen==r0['selected_lambda'];state=torch.load(original/'model.pt',weights_only=True) if same else None
        rr,refit_summary=fit_single(job,out/'refit','refit',chosen,np.ones(len(y),bool),0 if same else 3000,start_state=state,init_seed=init_seed)
        refit_summary.update(reused_original=False,continued_original=same)
    rr['scores']=scores;rr['selected_lambda']=chosen
    np.savez_compressed(out/'prediction.npz',**{k:rr[k] for k in ['stress','eta','p']},truth_stress=d['stress'],truth_eta=d['eta'])
    torch.save(rr['model'].state_dict(),out/'model.pt');np.savez_compressed(out/'diagnostics.npz',**diagnostics(rr['model'],d,job))
    good=lambda f:qualifies(f) or f.get('stability_pass',False)
    optimizations=[copy.deepcopy(c['optimization']) for c in candidate_records]+[copy.deepcopy(refit_summary)]
    for f in optimizations:
        base=ROOT/f['artifact_directory'] if 'artifact_directory' in f else original
        for name in ['curve_file','iterations_file']:
            f[name]=os.path.relpath(base/f[name],out).replace('\\','/')
    summary={**job,**{k:v for k,v in rr.items() if k not in ['model','stress','eta','p']},'budget':'B3','initialization_seed':init_seed,
        'training_wall_seconds':time.perf_counter()-tic,'total_wall_seconds':time.perf_counter()-tic,'stress_error_train_operator':b.metric(rr['stress'],d['stress'],[1,1,2]),'eta_error':b.metric(rr['eta'],d['eta']),
        'poor_data_fit':not np.isfinite(rr['train_loss']) or rr['train_loss']>.1,'optimization':optimizations,
        'original_source':str(original.relative_to(ROOT)),'stability_complete':all(good(c['optimization']) for c in candidate_records) and good(refit_summary),'posthoc_stability':True,'status':'candidate'}
    (out/'fit.json').write_text(json.dumps(summary,indent=2),encoding='utf8');evaluate(out)
    return dict(key=key,original=original.name,seconds=summary['total_wall_seconds'],stability_complete=summary['stability_complete'],lambda_before=r0['selected_lambda'],lambda_after=chosen)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);parser.add_argument('--watch',action='store_true');parser.add_argument('--key');parser.add_argument('--exclude',nargs='*',default=[]);args=parser.parse_args()
    (ROOT/'audit/stability_plan.json').write_text(json.dumps(PLAN,indent=2),encoding='utf8')
    (ROOT/'audit/stability_single_fit_source.py').write_text(SOURCE,encoding='utf8')
    expected=len(CONFIG['jobs'])+2*len(set(CONFIG['focus_keys']+CONFIG['poor_keys']))-len(args.exclude)
    start=time.time()
    while True:
        if (ROOT/'audit/auxiliary_retirement.json').exists():
            (ROOT/'logs/stability_retired.json').write_text(json.dumps(dict(status='retired_at_idle_boundary',updated_unix=time.time(),wall_seconds=time.time()-start),indent=2),encoding='utf8')
            return
        paths=[p.parent for p in sorted((ROOT/'results/B3').glob('*/fit.json'))]
        paths=[p for p in paths if p.name not in args.exclude]
        if args.key:paths=[p for p in paths if p.name==args.key]
        pending=[p for p in paths if not all(qualifies(f) for f in json.loads((p/'fit.json').read_text())['optimization']) and not (DEST/p.name/'fit.json').exists()]
        bykey={j['key']:j for j in CONFIG['jobs']}
        pending.sort(key=lambda p:(9 if '__init' in p.name else 0 if 'focus' in bykey[p.name]['scope_reasons'] else 1 if 'main45' in bykey[p.name]['scope_reasons'] else 2 if 'poor_data_fit' in bykey[p.name]['scope_reasons'] else 3,p.name))
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(process,[str(p) for p in pending]):
                    with (ROOT/'logs/stability.jsonl').open('a',encoding='utf8') as log:log.write(json.dumps(dict(result,time_unix=time.time()))+'\n')
                    print(json.dumps(result),flush=True)
        status=dict(original_B3=len(paths),expected=expected,extensions=sum(1 for _ in DEST.glob('*/fit.json')),updated_unix=time.time(),wall_seconds=time.time()-start)
        (ROOT/'logs/stability_state.json').write_text(json.dumps(status,indent=2),encoding='utf8')
        if not args.watch or len(paths)==expected:break
        time.sleep(45)

if __name__=='__main__':main()
