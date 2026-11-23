"""Traceable summaries of saved experiments; supports partial progress reports."""
from pathlib import Path
import os, json, csv, itertools, collections, numpy as np
from artifacts import primary_paths,effective_path,row_stable,optimization_stable
from causes import enrich,RULES
from tail_evidence import component_tails
from emergent import build as build_emergent
from work_accounting import summarize as summarize_work
from precompute_accounting import summarize as summarize_precompute
from manuscript_claims import build as build_manuscript_claims
ROOT=Path(__file__).resolve().parents[1];BASELINE_ROOT=ROOT.parent/'baseline'
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
OUT=ROOT/'analysis';OUT.mkdir(exist_ok=True)
SEEDS=CFG['seeds'];CASES=['smooth','localized','nonsmooth'];BUDGETS=['baseline','B1','B2','B3']

def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
def csvout(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
def stats(values):
    x=np.array(values,float)
    assert len(x)==5 and np.isfinite(x).all()
    boot=np.median(x[np.array(list(itertools.product(range(5),repeat=5)))],axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(median=float(np.median(x)),low=float(lo),high=float(hi),values=x.tolist(),n=len(x),confidence_level=.95,bootstrap_quantiles=[.025,.975],bootstrap_replicates=len(boot),bootstrap_method='All ordered seed-resampling outcomes with replacement; percentile interval for the median.')
def select(rows,**kw):return sorted([r for r in rows if all(r.get(k)==v for k,v in kw.items())],key=lambda r:r['seed'])
def stat_rows(rs,field='stress_error'):
    assert [r['seed'] for r in rs]==SEEDS
    return dict(**stats([r[field] for r in rs]),sources=[r['source']+'#'+field for r in rs],response_sensitive_keys=[r['key'] for r in rs if r.get('response_change',0)>=CFG['response_threshold']],optimization_unconfirmed_keys=[r['key'] for r in rs if r['budget']=='B3' and not r.get('all_fits_stability_confirmed',False)])
def pair(a,c):
    assert [r['seed'] for r in a]==[r['seed'] for r in c]==SEEDS
    delta=np.array([r['stress_error'] for r in a])-np.array([r['stress_error'] for r in c])
    return dict(**stats(delta),wins=int((delta<0).sum()),ties=int((delta==0).sum()),losses=int((delta>0).sum()),sources_a=[r['source'] for r in a],sources_b=[r['source'] for r in c],response_sensitive_keys=sorted(set(r['key'] for r in a+c if r.get('response_change',0)>=CFG['response_threshold'])),optimization_unconfirmed_keys=sorted(set(r['key'] for r in a+c if r['budget']=='B3' and not r.get('all_fits_stability_confirmed',False))))
def fmt(x):return '未知' if x is None else f'{x:.6g}'

def load():
    baseline=[]
    for r in json.loads((BASELINE_ROOT/'response/endpoints.json').read_text()):
        if r['folder']=='fits':baseline.append(dict(r,budget='baseline',source=f'../baseline/response/endpoints.json[key={r["key"]}]'))
    rows=[];restarts=[]
    initial=[];extensions=[]
    for rawpath in primary_paths():
        p=effective_path(rawpath)
        r=json.loads(p.read_text());e=p.parent/'endpoint.json'
        if not e.exists():continue
        r.update(json.loads(e.read_text()));r['source']=str(e.relative_to(ROOT)).replace('\\','/')
        r['fit_source']=str(p.relative_to(ROOT)).replace('\\','/')
        r['original_fit_source']=str(rawpath.relative_to(ROOT)).replace('\\','/')
        r['all_fits_stability_confirmed']=row_stable(r)
        if rawpath.parent.parent.name=='B3':
            raw=json.loads(rawpath.read_text());raw_e=rawpath.parent/'endpoint.json'
            if raw_e.exists():raw.update(json.loads(raw_e.read_text()))
            initial.append({k:v for k,v in raw.items() if k!='optimization'})
            extensions.append(dict(key=r['key'],initialization_seed=r['initialization_seed'],used_extension=p!=rawpath,stability_confirmed=row_stable(r),original_path=str(rawpath.relative_to(ROOT)),effective_path=str(p.relative_to(ROOT)),lambda_before=raw['selected_lambda'],lambda_after=r['selected_lambda'],loss_before=raw['train_loss'],loss_after=r['train_loss'],error_before=raw.get('stress_error'),error_after=r['stress_error']))
        if '__init' in p.parent.name:restarts.append(r)
        else:rows.append(r)
    dump('b3_initial_endpoints.json',initial);dump('stability_extensions.json',extensions)
    return baseline,rows,restarts

def main():
    old,rows,restarts=load();allrows=old+rows
    summary=[];paired=[];claims=[]
    for bu in BUDGETS:
      for c in CASES:
        for order in [6,10]:
          rs=select(allrows,budget=bu,case=c,count=45,nye=True,order=order,method='PINN',variant='full')
          if len(rs)!=5:continue
          row=dict(budget=bu,case=c,count=45,order=order,nye=True,method='PINN',**stat_rows(rs));summary.append(row)
          for method in ['SF32','SF128','TE32','TE128','TA32','TA128']:
            comp=select(old,case=c,count=45,nye=True,order=order,method=method,variant='full')
            paired.append(dict(budget=bu,case=c,count=45,order=order,kind=f'PINN-{method}',**pair(rs,comp)))
            if bu=='baseline':summary.append(dict(budget='baseline',case=c,count=45,order=order,nye=True,method=method,**stat_rows(comp)))
        for nye in [False,True]:
          rs=select(allrows,budget=bu,case=c,count=5,nye=nye,order=6,method='PINN',variant='full')
          if len(rs)==5:summary.append(dict(budget=bu,case=c,count=5,order=6,nye=nye,method='PINN',**stat_rows(rs)))
        a=select(allrows,budget=bu,case=c,count=5,nye=True,order=6,method='PINN',variant='full');c0=select(allrows,budget=bu,case=c,count=5,nye=False,order=6,method='PINN',variant='full')
        if len(a)==len(c0)==5:paired.append(dict(budget=bu,case=c,count=5,order=6,kind='Nye-noNye',**pair(a,c0)))
        a=select(allrows,budget=bu,case=c,count=45,nye=True,order=10,method='PINN',variant='full');c0=select(allrows,budget=bu,case=c,count=45,nye=True,order=6,method='PINN',variant='full')
        if len(a)==len(c0)==5:paired.append(dict(budget=bu,case=c,count=45,order='10-6',kind='order10-order6',**pair(a,c0)))
    # Claim-level comparisons use the quantities actually stated in baseline.
    for bu in ['B1','B2','B3']:
      for c in CASES:
        for kind,count,order in [('PINN-SF128',45,6),('PINN-SF32',45,6),('Nye-noNye',5,6),('order10-order6',45,'10-6')]:
          v=[p for p in paired if p['budget']=='baseline' and p['case']==c and p['kind']==kind and p['count']==count and p['order']==order]
          q=[p for p in paired if p['budget']==bu and p['case']==c and p['kind']==kind and p['count']==count and p['order']==order]
          if not v or not q:continue
          claims.append(dict(budget=bu,case=c,claim=kind,quantity='median paired stress-error difference',baseline=v[0]['median'],current=q[0]['median'],status='保持' if np.sign(v[0]['median'])==np.sign(q[0]['median']) else '改变',baseline_wins=v[0]['wins'],current_wins=q[0]['wins'],source=f'analysis/paired.json[budget={bu},case={c},kind={kind}]'))
        for comparator in ['SF32','SF128']:
          v=[s for s in summary if s['budget']=='baseline' and s['case']==c and s['count']==45 and s['order']==6]
          q=[s for s in summary if s['budget']==bu and s['case']==c and s['count']==45 and s['order']==6]
          if not q:continue
          pin0=next(s['median'] for s in v if s['method']=='PINN');comp=next(s['median'] for s in v if s['method']==comparator);pin=q[0]['median']
          claims.append(dict(budget=bu,case=c,claim=f'PINN vs {comparator} group median',quantity='difference of group medians',baseline=pin0-comp,current=pin-comp,status='保持' if np.sign(pin0-comp)==np.sign(pin-comp) else '改变',source=f'analysis/summaries.json[budget={bu},case={c},count=45,order=6]'))
        vals={}
        for b0 in ['baseline',bu]:
            a=[s for s in summary if s['budget']==b0 and s['case']==c and s['count']==5]
            if len(a)==2:vals[b0]=next(s['median'] for s in a if s['nye'])-next(s['median'] for s in a if not s['nye'])
        if len(vals)==2:claims.append(dict(budget=bu,case=c,claim='m5 Nye effect on group median',quantity='with-Nye minus without-Nye group median',baseline=vals['baseline'],current=vals[bu],status='保持' if np.sign(vals['baseline'])==np.sign(vals[bu]) else '改变',source=f'analysis/summaries.json[budget={bu},case={c},count=5]'))
    for claim in claims:
        claim['endpoint_comparison']=claim['status']
        if claim['budget']=='B3':
            count=5 if 'm5' in claim['claim'] or claim['claim']=='Nye-noNye' else 45
            orders=[6,10] if claim['claim']=='order10-order6' else [6]
            contributing=[r for r in rows if r['budget']=='B3' and r['case']==claim['case'] and r['count']==count and r['order'] in orders and r['variant']=='full' and (count==5 or r['nye'])]
            claim['optimization_unconfirmed_keys']=[r['key'] for r in contributing if not r['all_fits_stability_confirmed']]
            claim['response_sensitive_keys']=[r['key'] for r in contributing if not r['response_converged']]
            if claim['optimization_unconfirmed_keys']:claim['status']='待收敛确认'
            elif claim['response_sensitive_keys']:claim['status']='待数值确认'
    counts=[];jobkeys={j['key'] for j in CFG['jobs']}
    requiredkeys={j['key'] for j in CFG['jobs'] if set(j['scope_reasons'])&{'focus','poor_data_fit','main45','m5'}}
    for bu in BUDGETS:
      for cohort,keys in [('selected_all',jobkeys),('required',requiredkeys),('original_poor',set(CFG['poor_keys'])),('focus',set(CFG['focus_keys'])),('main45',{j['key'] for j in CFG['jobs'] if 'main45' in j['scope_reasons']}),('m5',{j['key'] for j in CFG['jobs'] if 'm5' in j['scope_reasons']})]:
        rr=[r for r in allrows if r['budget']==bu and r['key'] in keys and r['method']=='PINN']
        counts.append(dict(budget=bu,cohort=cohort,actual=len(rr),expected=len(keys),complete=len(rr)==len(keys),poor_data_fit=sum(r['poor_data_fit'] for r in rr),error_gt1=sum(r['stress_error']>1 for r in rr),response_sensitive=sum(r.get('response_change',0)>=CFG['response_threshold'] for r in rr),keys=[r['key'] for r in rr]))
    transitions=[]
    old_by={r['key']:r for r in old if r['method']=='PINN'}
    for r in rows:
        z=old_by[r['key']]
        for measure,oldflag,newflag in [('poor_data_fit',z['poor_data_fit'],r['poor_data_fit']),('error_gt1',z['stress_error']>1,r['stress_error']>1)]:
            if oldflag!=newflag:transitions.append(dict(budget=r['budget'],key=r['key'],measure=measure,status='新出现' if newflag else '消失',baseline_train_loss=z['train_loss'],train_loss=r['train_loss'],baseline_stress_error=z['stress_error'],stress_error=r['stress_error'],baseline_lambda=z['selected_lambda'],selected_lambda=r['selected_lambda'],optimization_confirmed=r['all_fits_stability_confirmed'],response_converged=r['response_converged'],source=r['source']))
    convergence=[]
    for r in rows+restarts:
        for i,f in enumerate(r['optimization']):
            convergence.append(dict(key=r['key'],budget=r['budget'],initialization_seed=r['initialization_seed'],fit_index=i,role=f['role'],lam=f['lam'],termination_reason=f['termination_reason'],adam_tail_relative=f['adam_tail']['relative_change'],lbfgs_tail_relative=f['lbfgs_tail']['relative_change'],lbfgs_tail_n=f['lbfgs_tail']['n'],last_step_relative=f['lbfgs_last_step']['relative_change'],optimizer_tolerance_reached=f['optimizer_tolerance_reached'],endpoint_stationary=f['endpoint_stationary'],trailing_50_plateau=f['trailing_50_plateau'],stability_confirmed=optimization_stable(f),independent_confirmation=f.get('independent_confirmation'),final_total=f['final']['total'],final_data=f['final']['data'],source_weighted=f['final']['regularization_weighted'],physics_weighted=f['final']['physics_weighted'],source=r['fit_source']+f'#optimization[{i}]'))
    hard=[]
    hardkeys=list(dict.fromkeys(CFG['focus_keys']+CFG['poor_keys']))
    for k in hardkeys:
        rr=[r for r in rows if r['key']==k];baseline=next(r for r in old if r['key']==k)
        entry=dict(key=k,baseline_train_loss=baseline['train_loss'],baseline_lambda=baseline['selected_lambda'],baseline_stress_error=baseline['stress_error'],budgets={},restarts=[])
        for r in rr:
            f=r['optimization'][-1];tails=component_tails(ROOT,r)
            if optimization_stable(f):
                data_change=tails['lbfgs_data']['relative_change']
                trajectory=('总目标走平，数据残差末段变化未知' if data_change is None else '总目标走平，数据残差仍变化' if abs(data_change)>.01 else '高残差走平' if r['train_loss']>.1 else '低残差走平')
            elif f['lbfgs_tail']['relative_change'] is not None and f['lbfgs_tail']['relative_change']<-.01:trajectory='总目标仍下降（本档预算不足）'
            elif f['trailing_50_plateau']:trajectory='历史窗口走平，优化容差未通过'
            else:trajectory='无法分辨'
            entry['budgets'][r['budget']]=dict(train_loss=r['train_loss'],stress_error=r['stress_error'],lam=r['selected_lambda'],total=f['final']['total'],regularization=f['final']['regularization_weighted'],physics=f['final']['physics_weighted'],tail_relative=f['lbfgs_tail']['relative_change'],adam_tail_relative=f['adam_tail']['relative_change'],reason=f['termination_reason'],plateau=f['trailing_50_plateau'],stationary=f['endpoint_stationary'],stability_confirmed=optimization_stable(f),trajectory=trajectory,component_tails=tails,source=r['fit_source'])
            candidates=[q for q in r['optimization'] if q['role']=='candidate']
            entry['budgets'][r['budget']]['candidate_selection']=[dict(lam=q['lam'],validation_score=score,training_data=q['final']['data'],training_total=q['final']['total'],selected=q['lam']==r['selected_lambda'],termination_reason=q['termination_reason'],stability_confirmed=optimization_stable(q)) for q,score in zip(candidates,r['scores'])]
        for r in restarts:
            if r['key']==k:entry['restarts'].append(dict(init_seed=r['initialization_seed'],lam=r['selected_lambda'],train_loss=r['train_loss'],stress_error=r['stress_error'],total=r['optimization'][-1]['final']['total'],source=r['fit_source']))
        latest=entry['budgets'].get('B3')
        entry['cause']='无法分辨';entry['evidence_strength']='不足';entry['interpretation']='B3 或初始化诊断尚未完成。'
        if latest:
            if latest['train_loss']<.1 and baseline['train_loss']>.1:
                entry['cause']='预算敏感（优化与选择共同变化）' if latest['lam']!=baseline['selected_lambda'] else '预算不足'
                entry['evidence_strength']='中';entry['interpretation']='增加训练预算后越过数据残差阈值；λ 是否改变决定能否隔离优化效应。'
            elif latest['train_loss']>.1 and latest['stationary']:
                entry['cause']='正则化/模型选择主导；局部优化与容量无法分辨';entry['evidence_strength']='中' if entry['restarts'] else '有限'
                entry['interpretation']='高数据残差与容差退出并存；必须比较相同 λ 的初始化和宽度，才能归因局部优化或容量。'
            elif not latest['stationary']:
                entry['cause']='预算不足或优化停滞，无法分辨';entry['evidence_strength']='有限';entry['interpretation']='终点未通过所记录的优化容差与末步变化判据。'
            else:
                entry['cause']='低数据残差下的目标误差；欠定/正则完成与表示效应无法分辨';entry['evidence_strength']='有限';entry['interpretation']='小数据残差与场误差并存；局部 Jacobian 证据只适用于指定表示和线性化邻域。'
            effective=next(r for r in rr if r['budget']=='B3');base=(ROOT/effective['fit_source']).parent
            qp=base/'source_quadrature.json'
            if qp.exists():
                q=json.loads(qp.read_text());q['source']=str(qp.relative_to(ROOT)).replace('\\','/');entry['source_quadrature']=q
                if q['relative_12_48']>.1:
                    entry['cause']='离散源积分欠分辨；与优化/选择共同作用'
                    entry['evidence_strength']='强（离散敏感性）；因果占比无法分辨'
                    entry['interpretation']='相同模型在训练源积分与加密积分下的能量明显不同；未改损失的延长训练暴露离散目标的局限，连续源能量仍需加密确认。'
            lp=base/'local_identifiability.json'
            if lp.exists():entry['local_identifiability']=json.loads(lp.read_text())
        hard.append(enrich(entry,rows,restarts,ROOT))
    widths=[]
    for bu in BUDGETS:
        standard=select(allrows,budget=bu,case='localized',count=10,nye=True,order=6,method='PINN',variant='full')
        wide=select(allrows,budget=bu,case='localized',count=10,nye=True,order=6,method='PINN',variant='wide')
        if len(standard)==len(wide)==5:
            widths.append(dict(budget=bu,stress_wide_minus_standard=pair(wide,standard),standard_data=stat_rows(standard,'train_loss'),wide_data=stat_rows(wide,'train_loss'),per_seed=[dict(seed=a['seed'],standard_lambda=a['selected_lambda'],wide_lambda=w['selected_lambda'],standard_loss=a['train_loss'],wide_loss=w['train_loss'],standard_error=a['stress_error'],wide_error=w['stress_error'],same_lambda=a['selected_lambda']==w['selected_lambda']) for a,w in zip(standard,wide)]))
    variants=[]
    for bu in BUDGETS:
        rr=[r for r in allrows if r['budget']==bu and r['method']=='PINN']
        for v in sorted({r['variant'] for r in rr}):
            ss=[r for r in rr if r['variant']==v]
            variants.append(dict(budget=bu,variant=v,n=len(ss),poor=sum(r['poor_data_fit'] for r in ss),error_gt1=sum(r['stress_error']>1 for r in ss),scope='all baseline PINNs' if bu=='baseline' else 'selected budget_sensitivity cases; denominator differs from baseline'))
    variant_cohort=[]
    matched_variants=sorted({j['variant'] for j in CFG['jobs'] if j['case']=='localized' and j['count']==10 and j['nye'] and j['order']==6})
    for bu in BUDGETS:
        for variant in matched_variants:
            rr=select(allrows,budget=bu,case='localized',count=10,nye=True,order=6,method='PINN',variant=variant)
            variant_cohort.append(dict(budget=bu,variant=variant,n=len(rr),expected=len(SEEDS),complete=len(rr)==len(SEEDS),poor=sum(r['poor_data_fit'] for r in rr),error_gt1=sum(r['stress_error']>1 for r in rr),seeds=[r['seed'] for r in rr],sources=[r['source'] for r in rr],scope='Matched localized m10, Nye branch, training order6; no_coupling disables the Nye term as in baseline.'))
    for name,data in [('summaries',summary),('paired',paired),('qualitative_claims',claims),('counts',counts),('convergence',convergence),('hard_cases',hard),('variants',variants),('failure_transitions',transitions),('width_comparisons',widths)]:dump(name+'.json',data);csvout(name+'.csv',data)
    dump('claim_status_summary.json',dict(by_budget={bu:dict(available=len([c for c in claims if c['budget']==bu]),endpoint_retained=sum(c['endpoint_comparison']=='保持' for c in claims if c['budget']==bu),endpoint_changed=sum(c['endpoint_comparison']=='改变' for c in claims if c['budget']==bu),optimization_unconfirmed=sum(c['status']=='待收敛确认' for c in claims if c['budget']==bu),response_unconfirmed=sum(c['status']=='待数值确认' for c in claims if c['budget']==bu)) for bu in ['B1','B2','B3']},source='analysis/qualitative_claims.json#endpoint_comparison,status',interpretation='Endpoint direction uses the unchanged baseline finite-order metric. Response and optimization confirmation are separate. Retained directions are not equivalence tests.'))
    dump('cause_rules.json',RULES)
    dump('variant_matched_cohort.json',variant_cohort);csvout('variant_matched_cohort.csv',variant_cohort)
    dump('cause_summary.json',dict(cases=len(hard),B3_available=sum('B3' in h['budgets'] for h in hard),all_candidate_and_refit_stable=sum(h.get('selection_and_refit_stability_confirmed',False) for h in hard),counts=dict(collections.Counter(h['cause'] for h in hard)),source='analysis/hard_cases.json#cause,selection_and_refit_stability_confirmed'))
    new_findings=build_emergent(rows,old,hard,ROOT,{j['key'] for j in CFG['jobs'] if 'main45' in j['scope_reasons']})
    dump('emergent_findings.json',new_findings);csvout('emergent_findings.csv',new_findings)
    trajectories=[dict(key=h['key'],budget=bu,**v) for h in hard for bu,v in h['budgets'].items()]
    dump('hard_case_trajectories.json',trajectories);csvout('hard_case_trajectories.csv',trajectories)
    clean=[{k:v for k,v in r.items() if k not in ['optimization','history']} for r in rows];dump('all_endpoints.json',clean);csvout('all_endpoints.csv',clean)
    dump('manuscript_claim_map.json',build_manuscript_claims(ROOT,claims,rows))
    originals=[json.loads(p.read_text()) for p in primary_paths() if '__init' not in p.parent.name]
    extension_rows=[json.loads(p.read_text()) for p in (ROOT/'results/budget_continuation/B3').glob('*/fit.json')]
    auxiliary=[]
    for p in sorted((ROOT/'results/stability/B3').glob('*/fit.json')):
        r=json.loads(p.read_text());ep=p.parent/'endpoint.json'
        auxiliary.append(dict(source=str(p.relative_to(ROOT)).replace('\\','/'),training_wall_seconds=r['training_wall_seconds'],total_wall_seconds=r['total_wall_seconds'],response_seconds=json.loads(ep.read_text())['response_seconds'] if ep.exists() else None))
    dump('auxiliary_compute.json',dict(scope='Saved fresh-memory diagnostic fits only; excluded from primary budget comparisons. In-progress unsaved fits are not included.',count=len(auxiliary),training_wall_sum=sum(r['training_wall_seconds'] for r in auxiliary),fit_wall_sum=sum(r['total_wall_seconds'] for r in auxiliary),response_wall_sum=sum(r['response_seconds'] or 0 for r in auxiliary),records=auxiliary))
    progress=dict(planned_primary=len(CFG['jobs'])*3,trained_primary=len(originals),evaluated_primary=len(rows),restarts=len(restarts),primary_training_wall_sum=sum(r['training_wall_seconds'] for r in originals),primary_fit_wall_sum=sum(r['total_wall_seconds'] for r in originals),response_wall_sum=sum(r['response_seconds'] for r in rows),stability_extension_count=len(extension_rows),stability_extension_wall_sum=sum(r['training_wall_seconds'] for r in extension_rows),B3_stability_confirmed=sum(r['all_fits_stability_confirmed'] for r in rows if r['budget']=='B3'),B3_stability_expected=len(CFG['jobs']),restart_stability_confirmed=sum(r['all_fits_stability_confirmed'] for r in restarts),restart_stability_expected=2*len(set(CFG['poor_keys']+CFG['focus_keys'])),required_complete=all(r['complete'] for r in counts if r['cohort']=='required'))
    dump('progress.json',progress)
    work=summarize_work(rows,restarts,CFG)
    dump('optimization_work.json',work);csvout('optimization_work_summary.csv',work['summaries'])
    dump('candidate_precompute_compute.json',summarize_precompute(ROOT))
    timing=[]
    for p in sorted((ROOT/'logs').glob('campaign_*.jsonl')):
        records=[json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line]
        begin=records[0];ends=[r for r in records if r['event']=='finished'];saved=[r for r in records if r['event']=='fit_saved']
        timing.append(dict(file=str(p.relative_to(ROOT)),scope=begin['scope'],workers=begin['workers'],planned=begin['planned'],pending_at_start=begin['pending'],saved=len(saved),start_unix=begin['time_unix'],end_unix=ends[-1]['time_unix'] if ends else None,elapsed_wall_seconds=ends[-1]['wall_seconds'] if ends else None,completed=bool(ends)))
    for continuation_log in sorted((ROOT/'logs').glob('budget_continuation*.jsonl')):
        records=[json.loads(line) for line in continuation_log.read_text(encoding='utf8').splitlines() if line];starts=[i for i,r in enumerate(records) if r['event']=='start']
        for n,i in enumerate(starts):
            batch=records[i:starts[n+1] if n+1<len(starts) else len(records)];begin=batch[0];ends=[r for r in batch if r['event']=='finished']
            cutoff=begin.get('after_unix');global_originals=list((ROOT/'results/B3').glob('*/fit.json'))
            planned=begin['expected'] if cutoff is None else sum(p.stat().st_mtime>cutoff for p in global_originals) if len(global_originals)==begin['expected'] else None
            timing.append(dict(file=str(continuation_log.relative_to(ROOT)),scope='budget_continuation' if cutoff is None else 'budget_continuation_late_partition',workers=begin['workers'],planned=planned,global_expected=begin['expected'],after_unix=cutoff,pending_at_start=None,saved=sum(r['event']=='fit_saved' and 'stability_complete' in r for r in batch),start_unix=begin['time_unix'],end_unix=ends[-1]['time_unix'] if ends else None,elapsed_wall_seconds=ends[-1]['wall_seconds'] if ends else None,completed=bool(ends)))
    for p in sorted((ROOT/'logs').glob('candidate_precompute_*.jsonl')):
        records=[json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line];begin=records[0];ends=[r for r in records if r['event']=='finished']
        timing.append(dict(file=str(p.relative_to(ROOT)),scope='parallel_candidate_precomputation',workers=begin['workers'],planned=begin['planned'],saved=sum(r['event']=='candidate_done' and 'artifact' in r for r in records),start_unix=begin['time_unix'],end_unix=ends[-1]['time_unix'] if ends else None,elapsed_wall_seconds=ends[-1]['wall_seconds'] if ends else None,completed=bool(ends)))
    dump('timing.json',timing)
    print(json.dumps(progress,ensure_ascii=False))

if __name__=='__main__':main()
