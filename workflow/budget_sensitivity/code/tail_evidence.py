"""Associate accepted objectives with recorded closure loss components."""
import json
from pathlib import Path

def tail(xs,n=50):
    if not xs:return dict(relative_change=None,n=0,start=None,end=None)
    start=xs[max(0,len(xs)-n-1)];end=xs[-1]
    return dict(relative_change=(end-start)/max(abs(start),1e-30),n=min(n,len(xs)-1),start=start,end=end)

def component_tails(root,row):
    out=(root/row['fit_source']).parent;f=row['optimization'][-1]
    curve=[json.loads(s) for s in (out/f['curve_file']).read_text().splitlines()]
    states=json.loads((out/f['iterations_file']).read_text());accepted=[s for s in states if s['event']=='accepted']
    if states:accepted=[states[0]]+accepted
    lookup={}
    for r in curve:
        if r['phase'] in ['LBFGS','final']:lookup.setdefault(r['total'],[]).append(r)
    values=[];unmatched=0;ambiguous=0
    for state in accepted:
        matches=lookup.get(state['loss'],[])
        if not matches:unmatched+=1;continue
        dat=[r['data'] for r in matches]
        if max(dat)-min(dat)>1e-10*max(1.,abs(max(dat))):ambiguous+=1
        values.append(matches[-1])
    valid=not unmatched and not ambiguous
    result=dict(matching='Exact serialized total-loss value; matches with materially different data loss are marked ambiguous.',unmatched=unmatched,ambiguous=ambiguous,accepted_count=len(accepted),source=row['fit_source']+'#optimization[-1]',curve_file=str((out/f['curve_file']).resolve().relative_to(root)))
    for name in ['total','data','regularization_weighted','physics_weighted']:
        result['lbfgs_'+name]=tail([r[name] for r in values]) if valid else dict(relative_change=None,n=0,start=None,end=None)
    adam=[r for r in curve if r['phase']=='Adam'];first=next((r for r in curve if r['phase']=='LBFGS'),None)
    if adam and first:adam=adam+[first]
    for name in ['total','data']:result['adam_'+name]=tail([r[name] for r in adam])
    if not adam and f.get('continued_original'):
        original=root/row['original_source'].replace('\\','/')/'fit.json';old=json.loads(original.read_text());old['fit_source']=str(original.relative_to(root));prior=component_tails(root,old)
        result['adam_total']=prior['adam_total'];result['adam_data']=prior['adam_data'];result['adam_source']=str(original.relative_to(root))
    return result
