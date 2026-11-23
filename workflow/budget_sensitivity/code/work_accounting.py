"""Actual optimizer work on the saved effective trajectory, excluding replay costs."""
import numpy as np


def summarize(rows, restarts, config):
    main={j['key'] for j in config['jobs'] if 'main45' in j['scope_reasons']}
    hard=set(config['focus_keys']+config['poor_keys'])
    records=[]
    for source_rows,initialization in [(rows,False),(restarts,True)]:
        for r in source_rows:
            cohorts=['initializations'] if initialization else ['selected_all']+(['main45'] if r['key'] in main else [])+(['hard'] if r['key'] in hard else [])
            for i,f in enumerate(r['optimization']):
                records.append(dict(budget=r['budget'],key=r['key'],initialization_seed=r['initialization_seed'],role=f['role'],cohorts=cohorts,
                    adam_steps=f['adam_steps'],lbfgs_calls=len(f['rounds']),
                    accepted_updates=sum(q['accepted_iterations'] for q in f['rounds']),closure_evaluations=f['closure_count'],
                    source=r['fit_source']+f'#optimization[{i}]'))
    summaries=[]
    for cohort in ['selected_all','main45','hard','initializations']:
        for budget in ['B1','B2','B3']:
            for role in ['candidate','refit']:
                selected=[r for r in records if cohort in r['cohorts'] and r['budget']==budget and r['role']==role]
                if not selected:continue
                fields={field:dict(min=min(r[field] for r in selected),median=float(np.median([r[field] for r in selected])),max=max(r[field] for r in selected),sum=sum(r[field] for r in selected)) for field in ['adam_steps','lbfgs_calls','accepted_updates','closure_evaluations']}
                summaries.append(dict(cohort=cohort,budget=budget,role=role,n=len(selected),**fields,sources=[r['source'] for r in selected]))
    return dict(scope='Saved effective trajectories only. Replayed work spent reaching an already-recorded original endpoint is included in wall-time accounting but is not added a second time to the effective optimization trajectory. Unfinished extensions retain the saved original endpoint until their completion.',records=records,summaries=summaries)
