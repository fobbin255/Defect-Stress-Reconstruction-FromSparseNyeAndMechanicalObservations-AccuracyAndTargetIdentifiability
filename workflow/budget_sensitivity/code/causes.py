"""Evidence-linked, explicitly heuristic hard-case classification."""
import json
from pathlib import Path
import numpy as np

RULES=dict(posthoc=True,poor_data_fit_threshold=.1,substantial_same_objective_gain=.10,original_tail_decline=.01,
    large_target_error=.5,source_quadrature_relative_flag=.10,source_quadrature_objective_impact_flag=.10,local_target_null_energy_flag=1e-6,
    priority=['unresolved optimization','discrete source quadrature sensitivity','same-lambda initialization improvement','budget/selection sensitivity','low-residual target ambiguity','regularized high-residual plateau'],
    limitation='Cause labels are bounded interpretations of observed controls. A width advantage alone cannot separate representation capacity from optimization; a local numerical kernel is not global uniqueness evidence.')

def enrich(entry,rows,restarts,root):
    current=next((r for r in rows if r['key']==entry['key'] and r['budget']=='B3'),None)
    if not current:return entry
    out=(root/current['fit_source']).parent;f=current['optimization'][-1]
    entry['evidence']=[];ev=entry['evidence'];entry['effective_source']=current['fit_source']
    refit_stable=f.get('stability_pass',False) or (f['optimizer_tolerance_reached'] and f['trailing_50_plateau'])
    stable=refit_stable and current['all_fits_stability_confirmed']
    entry['final_stability_confirmed']=refit_stable;entry['selection_and_refit_stability_confirmed']=stable
    ev.append(dict(kind='optimization',stable=stable,termination=f['termination_reason'],historical_tail=f['lbfgs_tail'],confirmation=f.get('independent_confirmation'),source=current['fit_source']+'#optimization[-1]'))
    with np.load(out/'diagnostics.npz') as a:
        mech=float(np.sum(a['mechanical_residual']**2));active=bool(a['nye_active']);nye=float(np.sum(a['nye_residual']**2)) if active else 0.
        n=len(a['mechanical_residual'])+(a['nye_residual'].size if active else 0)
        decomposition=dict(mechanical_data=mech/n,nye_data=nye/n,data_total=(mech+nye)/n,
            source_weighted=f['final']['regularization_weighted'],physics_weighted=f['final']['physics_weighted'],total=f['final']['total'],observations=n,
            agrees_with_train_loss=bool(np.isclose((mech+nye)/n,current['train_loss'],rtol=1e-9,atol=1e-13)),source=str((out/'diagnostics.npz').relative_to(root)))
    entry['loss_decomposition']=decomposition;ev.append(dict(kind='loss_decomposition',**decomposition))
    sp=out/'spatial_diagnostics.json'
    if sp.exists():
        spatial=json.loads(sp.read_text());entry['spatial']=spatial
        for kind in ['mechanical','nye']:
            s=spatial[kind];far=s['far_mean_squared'];near=s['near_mean_squared']
            ev.append(dict(kind='spatial_'+kind,active=kind=='mechanical' or spatial['nye_in_objective'],near_n=s['near_n'],far_n=s['far_n'],near_mse=near,far_mse=far,near_far_ratio=near/far if near is not None and far is not None and far>0 else None,source=str(sp.relative_to(root))))
    restart_rows=[r for r in restarts if r['key']==entry['key']]
    same=[r for r in restart_rows if r['selected_lambda']==current['selected_lambda']]
    gains=[]
    for r in same:
        other=r['optimization'][-1];gain=(f['final']['total']-other['final']['total'])/max(abs(f['final']['total']),1e-30)
        gains.append(dict(initialization_seed=r['initialization_seed'],relative_objective_improvement=gain,original_total=f['final']['total'],alternative_total=other['final']['total'],data_loss=r['train_loss'],stress_error=r['stress_error'],stability_confirmed=r['all_fits_stability_confirmed'],source=r['fit_source']))
    entry['same_lambda_initializations']=gains
    entry['initialization_summary']=dict(alternates=len(restart_rows),same_lambda=len(same),stability_confirmed=sum(r['all_fits_stability_confirmed'] for r in restart_rows),poor_alternates=sum(r['poor_data_fit'] for r in restart_rows),same_lambda_max_gain=max([g['relative_objective_improvement'] for g in gains],default=None),lambda_values=[r['selected_lambda'] for r in restart_rows],sources=[r['fit_source'] for r in restart_rows])
    ev.append(dict(kind='initializations',**entry['initialization_summary']))
    b1=entry['budgets'].get('B1')
    budget_gain=None
    if b1:
        budget_gain=dict(same_lambda=b1['lam']==current['selected_lambda'],
            relative_data_improvement=(b1['train_loss']-current['train_loss'])/max(abs(b1['train_loss']),1e-30),
            relative_objective_improvement=(b1['total']-f['final']['total'])/max(abs(b1['total']),1e-30) if b1['lam']==current['selected_lambda'] else None,
            baseline_tail=b1['tail_relative'],stress_improved=current['stress_error']<entry['baseline_stress_error'],
            sources=[b1['source'],current['fit_source']])
        entry['budget_comparison']=budget_gain
        ev.append(dict(kind='budget_comparison',**budget_gain))
    if current['count']==10 and current['nye'] and current['order']==6:
        controls={v:next((r for r in rows if r['budget']=='B3' and r['case']==current['case'] and r['seed']==current['seed'] and r['count']==10 and r['nye'] and r['order']==6 and r['variant']==v),None) for v in ['full','wide']}
        if all(controls.values()):
            std=controls['full'];wide=controls['wide'];sf=std['optimization'][-1];wf=wide['optimization'][-1]
            entry['width_control']=dict(standard_lambda=std['selected_lambda'],wide_lambda=wide['selected_lambda'],same_lambda=std['selected_lambda']==wide['selected_lambda'],standard_data_loss=std['train_loss'],wide_data_loss=wide['train_loss'],standard_total=sf['final']['total'],wide_total=wf['final']['total'],standard_error=std['stress_error'],wide_error=wide['stress_error'],sources=[std['fit_source'],wide['fit_source']],interpretation='This matched width control uses correctly specified full coupling; it does not create a wide counterpart for a sign/scale intervention.')
            ev.append(dict(kind='width',**entry['width_control']))
    if current['variant'] in ['sign_flip','scale_half','scale_double','no_coupling']:
        ref=next((r for r in rows if r['budget']=='B3' and r['case']==current['case'] and r['seed']==current['seed'] and r['count']==current['count'] and r['nye']==current['nye'] and r['order']==current['order'] and r['variant']=='full'),None)
        if ref:
            entry['intervention_control']=dict(variant=current['variant'],full_data_loss=ref['train_loss'],intervention_data_loss=current['train_loss'],full_stress_error=ref['stress_error'],intervention_stress_error=current['stress_error'],full_lambda=ref['selected_lambda'],intervention_lambda=current['selected_lambda'],sources=[ref['fit_source'],current['fit_source']],interpretation='Both are independently retuned; this is a paired intervention association, not an equal-lambda optimization comparison.')
            ev.append(dict(kind='intervention_control',**entry['intervention_control']))
    q=entry.get('source_quadrature');null=entry.get('local_identifiability')
    if q:
        weighted_change=current['selected_lambda']*(q['energies']['48']-q['energies']['12'])
        impact=dict(selected_lambda=current['selected_lambda'],weighted_source_change_12_48=weighted_change,
            training_total=f['final']['total'],relative_to_training_total=abs(weighted_change)/max(abs(f['final']['total']),1e-30),
            sources=[q['source']+'#energies',current['fit_source']+'#selected_lambda,optimization[-1].final.total'],
            interpretation='One-term sensitivity at fixed parameters and fixed lambda; data and CRE are retained at their training discretization. This is not a fully refined objective or a retrained solution.')
        entry['quadrature_objective_impact']=impact
        ev.append(dict(kind='quadrature',relative_change=q['relative_12_48'],ratio_48_12=q['ratio_48_12'],source=q['source'],objective_impact=impact))
    refined=out/'source_quadrature_refined.json'
    if refined.exists():entry['source_quadrature_refined']=json.loads(refined.read_text())
    dense=out/'dense_source_summary.json'
    if dense.exists():entry['dense_source']=json.loads(dense.read_text())
    if null:ev.append(dict(kind='local_null',at_cutoff_1e10=next(v for v in null['cutoffs'] if v['relative_cutoff']==1e-10),witness=null['witness'],source=str((out/'local_identifiability.json').relative_to(root))))
    entry['diagnostics_complete']=bool(q and null and entry.get('spatial') and entry.get('dense_source'))
    if not stable:
        entry.update(cause='优化尚未稳定，预算不足与停滞无法分辨',evidence_strength='未通过终点稳定性验收',interpretation='保留当前数值；稳定性延长完成前不判定失败机制。')
    elif not entry['diagnostics_complete']:
        entry.update(cause='有效模型的诊断尚未齐备',evidence_strength='不足',interpretation='等待当前有效模型的源积分、空间分布及局部核诊断；原因类别暂记无法分辨。')
    elif q and q['relative_12_48']>RULES['source_quadrature_relative_flag'] and entry['quadrature_objective_impact']['relative_to_training_total']>RULES['source_quadrature_objective_impact_flag']:
        entry.update(cause='离散源积分欠分辨，伴随优化/选择效应',evidence_strength='强（同模型积分对比）',interpretation='相同网络的源能量随积分规则显著改变；当前失败分类需要包含离散目标误差，单独归为局部极小或容量不足缺乏依据。')
    elif any(g['stability_confirmed'] and g['relative_objective_improvement']>RULES['substantial_same_objective_gain'] for g in gains):
        entry.update(cause='优化路径敏感，支持局部停滞解释',evidence_strength='中（同观测、同 λ、不同初始化）',interpretation='另一个初始化在同一目标函数下取得较低目标值；这定位到优化路径，但不证明全局最优或精确局部极小。')
    elif entry['baseline_train_loss']>.1 and current['train_loss']<=.1:
        if entry['baseline_lambda']==current['selected_lambda']:
            entry.update(cause='原预算不足',evidence_strength='强（固定目标、延长预算）',interpretation='保持 λ 与观测后，延长优化消除了原有数据残差失败标记。')
        else:entry.update(cause='预算与候选选择敏感',evidence_strength='中',interpretation='较长候选训练改变所选 λ，并消除原有数据残差失败；优化与选择效应尚未分离。')
    elif budget_gain and budget_gain['baseline_tail'] is not None and budget_gain['baseline_tail']<-RULES['original_tail_decline'] and budget_gain['relative_data_improvement']>RULES['substantial_same_objective_gain'] and budget_gain['stress_improved']:
        if budget_gain['same_lambda'] and budget_gain['relative_objective_improvement']>RULES['substantial_same_objective_gain']:
            entry.update(cause='原预算不足',evidence_strength='强（固定目标与原尾段下降）',interpretation='原预算终点仍在下降；同 λ 的稳定长预算同时降低目标函数、数据残差与应力误差。该证据解释原预算的优化不足，尚不证明最终场误差的全部来源。')
        elif not budget_gain['same_lambda']:
            entry.update(cause='预算与候选选择敏感',evidence_strength='中',interpretation='原预算终点仍在下降，延长训练及重新选择 λ 后数据残差与应力误差下降；两个效应的贡献无法分离。')
        else:
            entry.update(cause='数据残差与目标误差改善，优化机制无法分辨',evidence_strength='有限',interpretation='数据与应力误差改善，但固定目标的下降证据不足以单独归因预算不足。')
    elif current['train_loss']<=.1 and current['stress_error']>.5 and null and any(v['target_null_energy']>1e-6 for v in null['cutoffs'] if v['relative_cutoff']==1e-10):
        entry.update(cause='目标欠定完成（局部证据）',evidence_strength='中；其余贡献无法分辨',interpretation='数据项低于既定失败阈值，局部 H 的弱约束方向仍能改变 T；初始化对照和数值积分检查限定这一解释，无法据此量化欠定与表示偏差各自贡献。')
    elif current['train_loss']>.1:
        entry.update(cause='高正则下的稳定高残差；局部优化/容量无法分辨',evidence_strength='中' if len(restart_rows)>=2 else '有限',interpretation='终拟合已通过稳定性检查，所选正则与残差保持高值；该证据排除当前优化轨迹仍快速下降，不能单独区分容量和所选正则化完成。')
    else:
        entry.update(cause='数据拟合通过；目标误差成因无法分辨',evidence_strength='有限',interpretation='已收敛的观测拟合没有唯一指定目标误差来源；保留局部核、宽度和初始化证据，不强制单因分类。')
    cause=entry['cause']
    if cause=='原预算不足':entry['requested_category']='预算不足'
    elif cause=='预算与候选选择敏感':entry['requested_category']='预算不足与选择效应，贡献无法分辨'
    elif cause.startswith('优化路径敏感'):entry['requested_category']='优化卡在局部（候选解释，未证明严格局部极小）'
    elif cause.startswith('目标欠定'):entry['requested_category']='问题欠定（当前表示的局部弱约束证据）'
    elif cause.startswith('高正则'):entry['requested_category']='无法分辨（正则化选择效应尚未分离）'
    else:entry['requested_category']='无法分辨'
    entry['capacity_observation']=('同一网络的某个初始化取得 train_loss<=0.1，原高残差不构成表示不可行的证据。' if current['train_loss']<=.1 or any(r['train_loss']<=.1 for r in restart_rows) else '当前已保存的拟合端点尚未得到低残差解，表示容量与目标函数/优化效应无法分辨。')
    return entry
