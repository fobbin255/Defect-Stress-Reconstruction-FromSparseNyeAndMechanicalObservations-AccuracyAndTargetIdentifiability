"""Recompute aggregate results from referenced raw endpoints, independently."""
from pathlib import Path
from functools import lru_cache
import itertools,json,re,hashlib,statistics as py_statistics,numpy as np
from artifacts import row_stable
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf8'))

@lru_cache(None)
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))

def endpoint(ref):
    path=ref.split('#',1)[0];match=re.search(r'\[key=([^]]+)\]$',path)
    if match:
        data=read(str((ROOT/path[:match.start()]).resolve()))
        records=[r for r in data if r['key']==match.group(1)]
        assert len(records)==1,(ref,len(records));return records[0]
    resolved=(ROOT/path).resolve();record=read(str(resolved));fit=resolved.parent/'fit.json'
    return {**read(str(fit)),**record} if fit.exists() else record

def statistics(values):
    values=np.asarray(values,float);assert values.shape==(5,) and np.isfinite(values).all()
    # Enumerate ordered resampling outcomes explicitly, separately from analyze.py.
    resampled=sorted(float(np.median(sample)) for sample in itertools.product(values,repeat=5))
    return dict(median=float(np.median(values)),low=float(np.quantile(resampled,.025)),high=float(np.quantile(resampled,.975)),n=5,values=values.tolist())

def compare(row,calc):return all(row[k]==v for k,v in calc.items())

@lru_cache(None)
def optimizer_work(ref):
    name,field=ref.rsplit('#',1);index=int(re.fullmatch(r'optimization\[(\d+)\]',field).group(1))
    path=ROOT/name;f=read(str(path))['optimization'][index]
    states=json.loads((path.parent/f['iterations_file']).read_text(encoding='utf8'))
    return dict(adam_steps=f['adam_steps'],lbfgs_calls=len(f['rounds']),accepted_updates=sum(s['event']=='accepted' for s in states),closure_evaluations=f['closure_count'])

def main():
    summaries=read(str(ROOT/'analysis/summaries.json'));pairs=read(str(ROOT/'analysis/paired.json'));checks=[]
    def check(kind,label,passed,detail):checks.append(dict(kind=kind,label=label,passed=bool(passed),detail=detail))
    for r in summaries:
        raw=[endpoint(s) for s in r['sources']];seeds=[z['seed'] for z in raw]
        assert seeds==CFG['seeds'],(r,seeds)
        calc=statistics([z['stress_error'] for z in raw]);check('summary',[r[k] for k in ['budget','case','count','nye','order','method']],compare(r,calc),calc)
    for r in pairs:
        a=[endpoint(s) for s in r['sources_a']];b=[endpoint(s) for s in r['sources_b']]
        assert [z['seed'] for z in a]==[z['seed'] for z in b]==CFG['seeds']
        delta=np.array([x['stress_error']-y['stress_error'] for x,y in zip(a,b)])
        calc=dict(statistics(delta),wins=int(sum(delta<0)),ties=int(sum(delta==0)),losses=int(sum(delta>0)))
        check('paired',[r[k] for k in ['budget','case','count','order','kind']],compare(r,calc),calc)
    expected_summary={(bu,c,45,True,o,'PINN') for bu in ['baseline','B1','B2','B3'] for c in ['smooth','localized','nonsmooth'] for o in [6,10]}
    expected_summary|={(bu,c,5,n,6,'PINN') for bu in ['baseline','B1','B2','B3'] for c in ['smooth','localized','nonsmooth'] for n in [False,True]}
    expected_summary|={('baseline',c,45,True,o,m) for c in ['smooth','localized','nonsmooth'] for o in [6,10] for m in ['SF32','SF128','TE32','TE128','TA32','TA128']}
    present={(r['budget'],r['case'],r['count'],r['nye'],r['order'],r['method']) for r in summaries}
    counts=read(str(ROOT/'analysis/counts.json'));original=read(str((ROOT.parent/'baseline/response/endpoints.json').resolve()));new=read(str(ROOT/'analysis/all_endpoints.json'))
    source={(r['budget'],r['key']):endpoint(r['source']) for r in new}
    source.update({('baseline',r['key']):r for r in original if r['folder']=='fits'})
    for r in counts:
        raw=[source[(r['budget'],k)] for k in r['keys']]
        calc=dict(actual=len(raw),poor_data_fit=int(sum(z['train_loss']>.1 or not np.isfinite(z['train_loss']) for z in raw)),error_gt1=int(sum(z['stress_error']>1 for z in raw)),response_sensitive=int(sum(z.get('response_change',0)>=CFG['response_threshold'] for z in raw)))
        check('counts',[r['budget'],r['cohort']],compare(r,calc),calc)
    findings=read(str(ROOT/'analysis/emergent_findings.json'))
    for r in findings:
        changed=[];raw_ok=True
        for p in r['pairs']:
            a=endpoint(p['baseline_source'])[p['baseline_source'].rsplit('#',1)[1]]
            b=endpoint(p['current_source'])[p['current_source'].rsplit('#',1)[1]]
            flag=b!=a if r['id']=='selected_lambda_vs_baseline' else b>a
            raw_ok &= a==p['baseline'] and b==p['current'] and flag==p['changed']
            changed.append(flag)
        expected=len(set(CFG['poor_keys']+CFG['focus_keys'])) if r['id']=='source_quadrature_gap_vs_B1' else sum('main45' in j['scope_reasons'] for j in CFG['jobs'])
        calc=dict(count=sum(changed),n=len(changed),expected=expected,complete=len(changed)==expected)
        check('emergent',[r['budget'],r['id']],raw_ok and compare(r,calc),calc)
    finding_keys={(r['budget'],r['id']) for r in findings}
    expected_findings={(bu,kind) for bu in ['B2','B3'] for kind in ['stress_error_vs_baseline','selected_lambda_vs_baseline']}|{('B3','source_quadrature_gap_vs_B1')}
    check('emergent_coverage','expected findings',finding_keys==expected_findings,dict(expected=len(expected_findings),present=len(finding_keys)))
    work=read(str(ROOT/'analysis/optimization_work.json'));work_failures=[]
    for r in work['records']:
        if not compare(r,optimizer_work(r['source'])):work_failures.append(r['source'])
    expected_work={r['source'] for r in read(str(ROOT/'analysis/convergence.json'))}
    actual_work={r['source'] for r in work['records']}
    check('optimizer_work_records','saved effective trajectories',not work_failures and expected_work==actual_work,dict(records=len(work['records']),failures=work_failures,missing=sorted(expected_work-actual_work),unexpected=sorted(actual_work-expected_work)))
    for r in work['summaries']:
        raw=[optimizer_work(ref) for ref in r['sources']]
        calc=dict(n=len(raw),**{field:dict(min=min(v[field] for v in raw),median=py_statistics.median(v[field] for v in raw),max=max(v[field] for v in raw),sum=sum(v[field] for v in raw)) for field in ['adam_steps','lbfgs_calls','accepted_updates','closure_evaluations']})
        check('optimizer_work_summary',[r['cohort'],r['budget'],r['role']],compare(r,calc),calc)
    for h in read(str(ROOT/'analysis/hard_cases.json')):
        impact=h.get('quadrature_objective_impact')
        if not impact:continue
        energies=read(str(ROOT/impact['sources'][0].split('#',1)[0]))['energies']
        fit=read(str(ROOT/impact['sources'][1].split('#',1)[0]))
        delta=fit['selected_lambda']*(energies['48']-energies['12']);total=fit['optimization'][-1]['final']['total']
        calc=dict(selected_lambda=fit['selected_lambda'],weighted_source_change_12_48=delta,training_total=total,relative_to_training_total=abs(delta)/max(abs(total),1e-30))
        check('quadrature_objective_impact',h['key'],compare(impact,calc),calc)
    mapping=read(str(ROOT/'analysis/manuscript_claim_map.json'));paper=(ROOT.parent/'baseline/paper/manuscript.tex').read_bytes();paper_lines=paper.decode('utf8').splitlines()
    check('manuscript_claim_source','authoritative manuscript',mapping['manuscript_sha256']==hashlib.sha256(paper).hexdigest(),dict(source='../baseline/paper/manuscript.tex'))
    qualitative=read(str(ROOT/'analysis/qualitative_claims.json'));expected_cases={j['case'] for j in CFG['jobs'] if 'main45' in j['scope_reasons']}
    for entry in mapping['claims']:
        anchor=entry['manuscript']['anchor'];locations=[i+1 for i,line in enumerate(paper_lines) if anchor in line]
        check('manuscript_claim_anchor',entry['id'],bool(locations) and locations==entry['manuscript']['lines'],dict(lines=locations))
        if entry['id']=='residual_field_gap':
            rules=read(str(ROOT/'analysis/cause_rules.json'))
            check('manuscript_gap_thresholds',entry['id'],entry['thresholds']['data_max']==rules['poor_data_fit_threshold'] and entry['thresholds']['stress_min']==rules['large_target_error'],entry['thresholds'])
            for budget,record in entry['budgets'].items():
                witnesses=[];confirmed=[]
                for row in new:
                    if row['budget']!=budget:continue
                    raw=source[(budget,row['key'])]
                    if raw['variant']=='full' and raw['train_loss']<=rules['poor_data_fit_threshold'] and raw['stress_error']>rules['large_target_error']:
                        stable=row_stable(raw);witnesses.append(dict(key=row['key'],train_loss=raw['train_loss'],stress_error=raw['stress_error'],stable=stable,response_converged=raw['response_converged'],source=row['source']))
                        if stable and raw['response_converged']:confirmed.append(row['key'])
                display=('保持（端点现象）' if budget!='B3' else '保持（有稳定且响应通过的例证）' if confirmed else '待收敛或数值确认') if witnesses else '本次阈值下未观察到'
                check('manuscript_gap_witnesses',budget,record['witnesses']==witnesses and record['confirmed_keys']==confirmed and record['display']==display,dict(witnesses=len(witnesses),confirmed=len(confirmed)))
        elif 'quantity' in entry:
            for budget,record in entry['budgets'].items():
                matches=[c for c in qualitative if c['budget']==budget and c['claim']==entry['quantity']]
                actual={(e['case'],e['baseline'],e['current'],e['endpoint_comparison'],e['status']) for e in record['evidence']}
                expected={(c['case'],c['baseline'],c['current'],c['endpoint_comparison'],c['status']) for c in matches}
                changed=[c['case'] for c in matches if c['endpoint_comparison']=='改变'];pending=[c['case'] for c in matches if c['status']=='待收敛确认'];sensitive=[c['case'] for c in matches if c['status']=='待数值确认']
                point='未知' if {c['case'] for c in matches}!=expected_cases else '改变：'+', '.join(changed) if changed else '保持'
                display=point+('；待收敛：'+', '.join(pending) if pending else '')+('；待数值确认：'+', '.join(sensitive) if sensitive else '')
                check('manuscript_claim_comparison',[entry['id'],budget],actual==expected and record['display']==display and record['point_status']==point,dict(sources=len(matches),point_status=point,display=display))
    result=dict(status='verified' if all(c['passed'] for c in checks) else 'failed',complete=expected_summary==present and finding_keys==expected_findings and all(r['complete'] for r in findings),summary_count=len(summaries),expected_summary_count=len(expected_summary),missing_summary_groups=sorted(expected_summary-present),checks=checks,scope='Medians, exhaustive paired-seed bootstrap intervals, paired wins/ties/losses, failure counts and new budget-dependent observations independently recomputed from referenced raw files. Actual optimization work is reconciled with accepted-state records and saved fit metadata. Coverage is checked separately from numeric agreement.')
    (ROOT/'audit/summary_validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['checks','missing_summary_groups','scope']}))

if __name__=='__main__':main()
