"""baseline training with loss-preserving instrumentation and explicit budget overrides.

The baseline neural source is transformed by exact anchored replacements. The objective,
model, data, split, lambda selection, and arithmetic order remain unchanged.
"""
import os, sys
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[_k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASELINE_ROOT=ROOT.parent/'baseline'
sys.path.insert(0,str(BASELINE_ROOT/'code'))
import benchmark as b
import torch, numpy as np, inspect, textwrap, importlib, json, time, hashlib

CONFIG=json.loads((ROOT/'config.json').read_text(encoding='utf8'))

def replace_once(s,old,new):
    assert s.count(old)==1,(old,s.count(old))
    return s.replace(old,new,1)

def build_optimizer():
    module=importlib.import_module('torch.optim.lbfgs')
    src=textwrap.dedent(inspect.getsource(torch.optim.LBFGS.step))
    src=replace_once(src,'    # Make sure the closure is always called with grad enabled',
                     '    self.audit_reason = "unknown"\n    # Make sure the closure is always called with grad enabled')
    src=replace_once(src,'    # optimal condition\n    if opt_cond:\n        return orig_loss',
        '    self.audit_iterations.append(dict(iteration=state["n_iter"],loss=loss,grad_inf=float(flat_grad.abs().max()),event="initial"))\n    # optimal condition\n    if opt_cond:\n        self.audit_reason = "tolerance_grad_initial"\n        return orig_loss')
    conditions=[('gtd > -tolerance_change','tolerance_directional_derivative'),
        ('n_iter == max_iter','max_iter'),('current_evals >= max_eval','max_eval'),
        ('opt_cond','tolerance_grad'),('d.mul(t).abs().max() <= tolerance_change','tolerance_parameter_change'),
        ('abs(loss - prev_loss) < tolerance_change','tolerance_loss_change')]
    for cond,reason in conditions:
        old=f'        if {cond}:\n            break'
        new=f'        if {cond}:\n            self.audit_reason = "{reason}"\n            break'
        src=replace_once(src,old,new)
    src=replace_once(src,'        # update func eval',
        '        self.audit_iterations.append(dict(iteration=state["n_iter"],loss=float(loss),grad_inf=float(flat_grad.abs().max()),step_inf=float(d.mul(t).abs().max()),event="accepted"))\n        # update func eval')
    ns=module.__dict__.copy();exec(compile(src,'<budget_sensitivity instrumented LBFGS>','exec'),ns)
    class LoggedLBFGS(torch.optim.LBFGS):
        step=ns['step']
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.audit_iterations=[];self.audit_reason='not_started'
    return LoggedLBFGS,src

LoggedLBFGS,OPTIMIZER_SOURCE=build_optimizer()

def relative_tail(values,window=50):
    if not values:return dict(relative_change=None,start=None,end=None,n=0)
    start=values[max(0,len(values)-window-1)];end=values[-1]
    return dict(relative_change=float((end-start)/max(abs(start),1e-30)),start=float(start),end=float(end),n=min(window,len(values)-1))

class FitTrace:
    def __init__(self,owner,lam,mask,nsteps):
        self.owner=owner;self.lam=float(lam);self.mask=mask.tolist();self.nsteps=nsteps
        self.records=[];self.phase='Adam';self.step=0;self.start=time.perf_counter();self.optimizer=None;self.rounds=[]
        self.role='candidate' if len(owner.fits)<6 and owner.selection=='spatial_holdout' else 'refit'
        owner.fits.append(self)
    def record(self,total,data,reg,phys):
        self.records.append(dict(phase=self.phase,step=self.step,total=float(total.detach()),data=float(data.detach()),source=float(reg.detach()),physics=float(phys.detach()),regularization_weighted=self.lam*float(reg.detach()),physics_weighted=.01*float(phys.detach()),wall_seconds=time.perf_counter()-self.start))
    def optimize(self,opt,closure):
        self.optimizer=opt;self.phase='LBFGS';self.step=0
        for repeat in range(1+CONFIG['continuation_round_limit']):
            before=len(opt.audit_iterations);t=time.perf_counter();opt.step(closure)
            states=opt.audit_iterations[before:]
            tail=relative_tail([x['loss'] for x in opt.audit_iterations])
            self.rounds.append(dict(round=repeat,reason=opt.audit_reason,seconds=time.perf_counter()-t,
                accepted_iterations=sum(x['event']=='accepted' for x in states),tail=tail,
                total_iterations=int(opt.state[opt._params[0]].get('n_iter',0)),
                func_evals=int(opt.state[opt._params[0]].get('func_evals',0))))
            # B1/B2 are fixed budgets. B3 may run to a documented tolerance.
            # A tolerance exit is logged even when a historical tail is still changing.
            if self.owner.budget!='B3' or opt.audit_reason.startswith('tolerance_'):break
        self.phase='final';self.step=0
    def summary(self):
        adam=[r['total'] for r in self.records if r['phase']=='Adam']
        states=self.optimizer.audit_iterations if self.optimizer else []
        accepted=[s['loss'] for s in states if s['event']=='accepted']
        initial=[s['loss'] for s in states if s['event']=='initial']
        if initial: accepted=[initial[0]]+accepted
        tail=relative_tail(accepted)
        last=relative_tail(accepted,1)
        reason=self.optimizer.audit_reason if self.optimizer else 'zero_observations'
        # Explicit two-part completion criterion: recent accepted objective plateau
        # plus actual optimizer tolerance, with full historical tail always exposed.
        stable=reason.startswith('tolerance_') and last['relative_change'] is not None and abs(last['relative_change'])<=CONFIG['plateau_relative_threshold']
        return dict(role=self.role,lam=self.lam,mask=self.mask,adam_steps=self.nsteps,
            seconds=self.records[-1]['wall_seconds'] if self.records else 0.,adam_tail=relative_tail(adam),lbfgs_tail=tail,
            lbfgs_last_step=last,termination_reason=reason,rounds=self.rounds,
            optimizer_tolerance_reached=reason.startswith('tolerance_'),endpoint_stationary=stable,
            trailing_50_plateau=(tail['relative_change'] is not None and abs(tail['relative_change'])<=CONFIG['plateau_relative_threshold']),
            short_tail=tail['n']<50,final=self.records[-1] if self.records else None,
            closure_count=sum(r['phase']=='LBFGS' for r in self.records))

class Audit:
    def __init__(self,budget,selection,init_seed=None):
        self.budget=budget;self.spec=CONFIG['budgets'][budget];self.fits=[];self.selection=selection;self.init_seed=init_seed
    def begin(self,lam,mask,nsteps):return FitTrace(self,lam,mask,nsteps)
    def optimizer(self,parameters):
        return LoggedLBFGS(parameters,max_iter=self.spec['lbfgs'],line_search_fn='strong_wolfe',
            tolerance_grad=CONFIG['tolerance_grad'],tolerance_change=CONFIG['tolerance_change'])
    def save(self,out):
        summaries=[]
        for i,fit in enumerate(self.fits):
            stem=f'{i:02d}_{fit.role}';summary=fit.summary();summary['curve_file']=f'{stem}.jsonl';summary['iterations_file']=f'{stem}_accepted.json'
            (out/(stem+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in fit.records),encoding='utf8')
            (out/(stem+'_accepted.json')).write_text(json.dumps(fit.optimizer.audit_iterations if fit.optimizer else [],indent=2),encoding='utf8')
            summaries.append(summary)
        (out/'optimization.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')
        return summaries

def build_neural():
    src=inspect.getsource(b.neural)
    src=replace_once(src,"steps=300,reg_q=12):","steps=300,reg_q=12,audit=None):")
    src=replace_once(src,'        nonlocal calls\n        torch.manual_seed(seed);',
        '        nonlocal calls\n        trace=audit.begin(lam,mask,nsteps)\n        torch.manual_seed(seed if audit.init_seed is None else audit.init_seed);')
    src=replace_once(src,'            return data+lam*reg+.01*phys,data',
        '            total=data+lam*reg+.01*phys\n            trace.record(total,data,reg,phys)\n            return total,data')
    src=replace_once(src,'        for i in range(nsteps):\n            opt.zero_grad();',
        '        for i in range(nsteps):\n            trace.step=i\n            opt.zero_grad();')
    src=replace_once(src,"        opt=torch.optim.LBFGS(model.parameters(),max_iter=25,line_search_fn='strong_wolfe')",'        opt=audit.optimizer(model.parameters())')
    src=replace_once(src,'        def closure():opt.zero_grad();v,_=loss();v.backward();return v',
        '        def closure():\n            trace.step+=1\n            opt.zero_grad();v,_=loss();v.backward();return v')
    src=replace_once(src,'        opt.step(closure);return model,history,float(loss()[1].detach())',
        '        trace.optimize(opt,closure);return model,history,float(loss()[1].detach())')
    ns=b.__dict__.copy();exec(compile(src,'<budget_sensitivity instrumented neural>','exec'),ns)
    return ns['neural'],src

neural,NEURAL_SOURCE=build_neural()

def diagnostics(model,d,j):
    """Read-only spatial diagnostics, on exactly the baseline training observation map."""
    build=b.build(j['order']);active=j['nye'] and j['variant']!='no_coupling'
    ids,y,tr,selection=b.observation(d,j['count'],active)
    p=j['coupling']*b.fields(model,build['sol'].qp,1).detach().numpy().ravel()
    pred_m=build['M']@p
    pred_a=b.fields(model,d['sp'])[1].detach().numpy()
    residual_m=(pred_m[ids]-d['ym'][ids])/d['scales'][ids]
    residual_a=pred_a-d['ya'].reshape(-1,2)
    ev=build['ev'];_,alpha,eta=b.fields(model,ev,3)
    _,truth_alpha,truth_eta=b.fields(b.Truth(j['case']),ev,3)
    return dict(mechanical_points=build['mp'][ids//5],mechanical_components=ids%5,mechanical_ids=ids,
        mechanical_residual=residual_m,nye_points=d['sp'],nye_residual=residual_a,
        nye_active=np.array(active),evaluation_points=ev,alpha=alpha.detach().numpy(),truth_alpha=truth_alpha.detach().numpy(),
        eta=eta.detach().numpy(),truth_eta=truth_eta.detach().numpy(),
        train_mask=tr,observation_target=y,observed_mechanics=d['ym'],observed_nye=d['ya'],acquisition_order=d['order'],
        physics_residual=build['sol'].gap@p/b.SCALES[0])

def train_job(job,budget,init_seed=None):
    key=job['key'];suffix='' if init_seed is None else f'__init{init_seed}'
    out=ROOT/'results'/budget/(key+suffix);out.mkdir(parents=True,exist_ok=True)
    if (out/'fit.json').exists():return dict(key=key,budget=budget,status='existing')
    start=time.perf_counter();d=b.dataset(job['case'],job['seed'])
    active=job['nye'] and job['variant']!='no_coupling'
    selection=b.observation(d,job['count'],active)[3]
    audit=Audit(budget,selection,init_seed)
    r=neural(d,job['count'],job['nye'],job['seed'],order=job['order'],variant=job['variant'],coupling=job['coupling'],steps=audit.spec['adam'],audit=audit)
    train_seconds=time.perf_counter()-start
    summaries=audit.save(out)
    np.savez_compressed(out/'prediction.npz',**{k:r[k] for k in ['stress','eta','p']},truth_stress=d['stress'],truth_eta=d['eta'])
    torch.save(r['model'].state_dict(),out/'model.pt')
    np.savez_compressed(out/'diagnostics.npz',**diagnostics(r['model'],d,job))
    meta={**job,**{k:v for k,v in r.items() if k not in ['model','stress','eta','p']},
          'budget':budget,'initialization_seed':job['seed'] if init_seed is None else init_seed,
          'training_wall_seconds':train_seconds,'total_wall_seconds':time.perf_counter()-start,
          'stress_error_train_operator':b.metric(r['stress'],d['stress'],[1,1,2]),
          'eta_error':b.metric(r['eta'],d['eta']),'poor_data_fit':not np.isfinite(r['train_loss']) or r['train_loss']>.1,
          'optimization':summaries,'status':'candidate'}
    (out/'fit.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return dict(key=key,budget=budget,seconds=meta['total_wall_seconds'],loss=meta['train_loss'],reason=summaries[-1]['termination_reason'])

if __name__=='__main__':
    (ROOT/'audit/instrumented_neural.py').write_text(NEURAL_SOURCE,encoding='utf8')
    (ROOT/'audit/instrumented_lbfgs.py').write_text(OPTIMIZER_SOURCE,encoding='utf8')
    print(train_job(CONFIG['jobs'][0],'B1'))
