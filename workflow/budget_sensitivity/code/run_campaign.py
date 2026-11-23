"""Resume-safe CPU campaign; all writes stay in budget_sensitivity."""
from training import *
import argparse, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

def task(args):
    j,budget,init=args
    try:return train_job(j,budget,init)
    except Exception:
        out=ROOT/'logs'/f"error_{budget}_{j['key']}_{init}.txt"
        out.write_text(traceback.format_exc(),encoding='utf8');raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6)
    p.add_argument('--budgets',nargs='+',default=['B1','B2','B3']);p.add_argument('--scope',default='all',choices=['all','required','controls','restarts'])
    a=p.parse_args();jobs=CONFIG['jobs'];tasks=[]
    if a.scope=='required':jobs=[j for j in jobs if set(j['scope_reasons'])&{'focus','poor_data_fit','main45','m5'}]
    if a.scope=='controls':jobs=[j for j in jobs if 'diagnostic_control' in j['scope_reasons'] and not set(j['scope_reasons'])&{'focus','poor_data_fit','main45','m5'}]
    if a.scope=='restarts':
        jobs=[j for j in jobs if j['key'] in set(CONFIG['poor_keys']+CONFIG['focus_keys'])]
        tasks=[(j,'B3',s) for j in jobs for s in [s for s in CONFIG['seeds'] if s!=j['seed']][:2]]
    else:
        # Complete all three budgets on hard cases and main45 before extension cases.
        tasks=[(j,bu,None) for j in jobs for bu in a.budgets]
    pending=[]
    for j,bu,init in tasks:
        suffix='' if init is None else f'__init{init}'
        if not (ROOT/'results'/bu/(j['key']+suffix)/'fit.json').exists():pending.append((j,bu,init))
    start=time.time();log=ROOT/'logs'/f'campaign_{a.scope}_{int(start)}.jsonl'
    header=dict(event='start',time_unix=start,workers=a.workers,planned=len(tasks),pending=len(pending),scope=a.scope,budgets=a.budgets)
    print(json.dumps(header),flush=True)
    with log.open('a',encoding='utf8') as f:
        f.write(json.dumps(header)+'\n');f.flush()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(task,t):t for t in pending}
            for fut in as_completed(futures):
                r=fut.result();r['event']='fit_saved';r['time_unix']=time.time();f.write(json.dumps(r)+'\n');f.flush();print(json.dumps(r),flush=True)
        tail=dict(event='finished',time_unix=time.time(),wall_seconds=time.time()-start)
        f.write(json.dumps(tail)+'\n');print(json.dumps(tail),flush=True)

if __name__=='__main__':main()
