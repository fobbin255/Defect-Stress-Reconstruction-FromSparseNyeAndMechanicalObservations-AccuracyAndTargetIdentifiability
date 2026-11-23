"""Recover the budget study cohort and settings from the original baseline fits."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
BASELINE_ROOT=ROOT.parent/"baseline"

def main():
    rows = []
    for p in sorted((BASELINE_ROOT/'fits').glob('*_PINN_*.json')):
        r=json.loads(p.read_text());r['key']=p.stem; rows.append(r)
    focus = [f'localized_{s}_{m}_{ny}_{o}_PINN_full' for s,m,ny,o in [(71,10,True,6),(71,10,True,10),(59,10,True,6),(71,45,True,10),(59,10,False,6)]]
    poor = [r['key'] for r in rows if r['poor_data_fit']]
    chosen=[]
    for r in rows:
        reasons=[]
        if r['key'] in focus: reasons.append('focus')
        if r['key'] in poor: reasons.append('poor_data_fit')
        if r['case'] in ['smooth','localized','nonsmooth'] and r['count']==45 and r['nye'] and r['order'] in [6,10] and r['variant']=='full': reasons.append('main45')
        if r['case'] in ['smooth','localized','nonsmooth'] and r['count']==5 and r['order']==6 and r['variant']=='full': reasons.append('m5')
        # All paired m10 standard/width/activation/physics and sign/scale controls.
        if r['case']=='localized' and r['count']==10 and (r['order']==6 or r['variant']=='full'): reasons.append('diagnostic_control')
        if reasons:
            j={k:r[k] for k in ['case','seed','count','nye','order','method','variant','kind','coupling','key']}
            j['scope_reasons']=reasons;chosen.append(j)
    chosen.sort(key=lambda j:(0 if 'focus' in j['scope_reasons'] else 1 if 'poor_data_fit' in j['scope_reasons'] else 2 if 'main45' in j['scope_reasons'] else 3 if 'm5' in j['scope_reasons'] else 4,j['key']))
    config=dict(status='candidate',seeds=[17,29,43,59,71],budgets={
        'B1':dict(adam=300,candidate_adam=150,lbfgs=25),
        'B2':dict(adam=900,candidate_adam=450,lbfgs=100),
        'B3':dict(adam=3000,candidate_adam=1500,lbfgs=500)},
        adam_lr=.006,tolerance_grad=1e-7,tolerance_change=1e-9,lbfgs_lr=1.,history_size=100,
        line_search_fn='strong_wolfe',max_eval='floor(1.25 * max_iter), unchanged PyTorch default',
        plateau_relative_threshold=.01,plateau_window=50,
        completion='Each budget is a measured endpoint, not a convergence claim. B3 continuation uses the same optimizer state if capped. Optimizer stationarity requires a tolerance exit and <=1% last accepted-step change. Historical plateau separately requires <=1% change over the final 50 accepted steps (or available steps); both fields and short tails are reported. No long-window convergence claim is made when this criterion fails.',
        continuation_round_limit=20,continuation_note='Per-fit limit is a safety cap; exhausting it remains unresolved, never converged.',
        response_orders=[20,28,40,56,64],response_threshold=.01,
        input_contract='baseline core, benchmark data/splits/loss/metrics are read-only. Only budgets, logging, and explicitly labelled initialization controls vary.',
        focus_keys=focus,poor_keys=poor,jobs=chosen)
    archived=json.loads((ROOT/"config.json").read_bytes())
    if config != archived:
        raise ValueError("Recomputed cohort differs from the frozen experimental design")
    print(len(chosen), "selected settings")

if __name__=="__main__":
    main()
