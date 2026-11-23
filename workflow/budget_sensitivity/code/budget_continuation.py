"""Strict budget-only B3 continuation: preserve every L-BFGS state transition."""
import inspect,argparse,os,json,time,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import stability as st
from training import ROOT,CONFIG,FitTrace,relative_tail,replace_once,torch

DEST=ROOT/'results/budget_continuation/B3'
PLAN=dict(status='candidate',protocol='budget_only',candidate_adam=1500,refit_adam=3000,lbfgs_round=500,max_rounds=1000,tolerance_grad=1e-7,tolerance_change=1e-9,
    rule='Preserve L-BFGS memory across every call. Accept a tolerance exit with <=1% historical final-50 accepted-step change, or a subsequent tolerance exit whose same-state continuation changes the objective by <=1%. Record the actual accepted count, including zero; never add artificial accepted steps.',
    original_prefix='When a saved original fit is unresolved, repeat its prescribed initialization and full Adam schedule, then replay and extend L-BFGS with the same state. The original optimizer state was not saved; a fresh-memory continuation from its final weights is excluded from the main budget comparison.',
    reuse='Retain scores and models already meeting original tolerance plus historical plateau. Re-select lambda after unresolved candidates finish.',
    retained_diagnostics='results/stability/B3 contains separate fresh-memory diagnostics; those values are excluded from primary budget summaries.',
    scope='Only optimization budgets and logs change; loss, physics, initialization, data, folds, lambda grid, and evaluation metric remain the baseline implementation.')

class PreservedTrace(st.StableTrace):
    def optimize(self,opt,closure):
        self.optimizer=opt;self.phase='LBFGS';self.step=0;anchor=None;segment=0;accepted=[]
        for repeat in range(PLAN['max_rounds']):
            before=len(opt.audit_iterations);tic=time.perf_counter();opt.step(closure)
            states=opt.audit_iterations[before:]
            for item in states:item['memory_epoch']=segment;item['optimizer_history_preserved']=True
            if not accepted and states:accepted.append(states[0]['loss'])
            accepted.extend(x['loss'] for x in states if x['event']=='accepted')
            tail=relative_tail(accepted);end=states[-1]['loss'];reason=opt.audit_reason
            record=dict(round=repeat,continuation_segment=segment,memory_epoch=segment,optimizer_history_preserved=True,reason=reason,seconds=time.perf_counter()-tic,accepted_iterations=sum(s['event']=='accepted' for s in states),tail=tail,total_iterations=len(accepted)-1,func_evals=self.step)
            self.rounds.append(record)
            (self.owner.out/'live.json').write_text(json.dumps(dict(role=self.role,lam=self.lam,round=record,updated_unix=time.time()),indent=2),encoding='utf8')
            torch.save(dict(model=self.model.state_dict(),optimizer=opt.state_dict(),round=repeat,role=self.role,lam=self.lam,optimizer_history_preserved=True),self.owner.out/'checkpoint.pt')
            if reason.startswith('tolerance_'):
                if anchor is not None:
                    drift=(end-anchor)/max(abs(anchor),1e-30)
                    self.confirmation=dict(start_objective=anchor,end_objective=end,relative_change=drift,memory_epoch=segment,accepted_iterations=sum(s['event']=='accepted' and s['memory_epoch']==segment for s in opt.audit_iterations),termination_reason=reason,optimizer_history_preserved=True)
                    if abs(drift)<=.01:self.stability_pass=True;break
                if tail['relative_change'] is not None and abs(tail['relative_change'])<=.01:self.stability_pass=True;break
                anchor=end;segment+=1
        self.phase='final';self.step=0
    def summary(self):
        r=super().summary();r['criterion']='tolerance plus historical plateau or measured same-state continuation plateau';r['optimizer_history_preserved']=True
        return r

st.DEST=DEST;st.PLAN=PLAN;st.StableTrace=PreservedTrace
PROCESS_SOURCE=inspect.getsource(st.process)
PROCESS_SOURCE=replace_once(PROCESS_SOURCE,"same=chosen==r0['selected_lambda'];state=",'same=False;state=')
PROCESS_SOURCE=replace_once(PROCESS_SOURCE,"'posthoc_stability':True", "'posthoc_stability':False,'budget_only_continuation':True,'optimizer_history_preserved':True")
exec(compile(PROCESS_SOURCE,'<budget_sensitivity strict budget continuation>','exec'),st.__dict__)

def task(path):
    original=st.Path(path);result=DEST/original.name/'fit.json'
    if result.exists():return dict(key=original.name,status='existing')
    locks=ROOT/'logs/budget_locks';locks.mkdir(parents=True,exist_ok=True);lock=locks/(original.name+'.json')
    try:
        with lock.open('x',encoding='utf8') as stream:json.dump(dict(pid=os.getpid(),path=path,started_unix=time.time()),stream)
    except FileExistsError:return dict(key=original.name,status='owned_by_other_worker')
    try:return st.process(path)
    finally:lock.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--watch',action='store_true');p.add_argument('--key');p.add_argument('--after-unix',type=float);p.add_argument('--wait-for-log');args=p.parse_args()
    if args.wait_for_log:
        wait_path=st.Path(args.wait_for_log).resolve();assert wait_path.is_relative_to(ROOT/'logs')
        while not any(json.loads(line).get('event')=='finished' for line in wait_path.read_text(encoding='utf8').splitlines() if line):time.sleep(45)
    (ROOT/'audit/budget_continuation_plan.json').write_text(json.dumps(PLAN,indent=2),encoding='utf8')
    (ROOT/'audit/budget_continuation_process_source.py').write_text(PROCESS_SOURCE,encoding='utf8')
    expected=len(CONFIG['jobs'])+2*len(set(CONFIG['poor_keys']+CONFIG['focus_keys']));started=time.time()
    bykey={j['key']:j for j in CONFIG['jobs']}
    log_name='budget_continuation' if args.after_unix is None else f'budget_continuation_after_{int(args.after_unix)}_{int(started)}'
    with (ROOT/'logs'/(log_name+'.jsonl')).open('a',encoding='utf8') as log:
        log.write(json.dumps(dict(event='start',workers=args.workers,time_unix=started,key=args.key,expected=expected,after_unix=args.after_unix))+'\n');log.flush()
        while True:
            raw_paths=sorted((ROOT/'results/B3').glob('*/fit.json'));originals=[p.parent for p in raw_paths if args.after_unix is None or p.stat().st_mtime>args.after_unix]
            if args.key:originals=[p for p in originals if p.name==args.key]
            pending=[p for p in originals if not all(st.qualifies(f) for f in json.loads((p/'fit.json').read_text())['optimization']) and not (DEST/p.name/'fit.json').exists()]
            pending.sort(key=lambda p:(9 if '__init' in p.name else 0 if 'focus' in bykey[p.name]['scope_reasons'] else 1 if 'main45' in bykey[p.name]['scope_reasons'] else 2 if 'poor_data_fit' in bykey[p.name]['scope_reasons'] else 3,p.name))
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures=[pool.submit(task,str(p)) for p in pending]
                for future in as_completed(futures):
                    result=future.result();record=dict(result,event='fit_saved',time_unix=time.time());log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
            state=dict(original_B3=len(originals),expected=expected,extensions=len(list(DEST.glob('*/fit.json'))),started_unix=started,updated_unix=time.time(),wall_seconds=time.time()-started)
            (ROOT/'logs'/(log_name+'_state.json')).write_text(json.dumps(state,indent=2),encoding='utf8')
            unresolved=[p for p in originals if not all(st.qualifies(f) for f in json.loads((p/'fit.json').read_text())['optimization']) and not (DEST/p.name/'fit.json').exists()]
            if not args.watch or len(raw_paths)==expected and not unresolved:break
            time.sleep(45)
        log.write(json.dumps(dict(event='finished',time_unix=time.time(),wall_seconds=time.time()-started))+'\n')

if __name__=='__main__':main()
