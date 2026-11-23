"""Map the manuscript's actual statements to the saved budget comparisons."""
import hashlib,json

MAPPINGS=[
    ('pinn_sf128','主表训练阶次 6：PINN 的组中位数低于 SF128','At $m=45$ with Nye data, PINN versus SF128 medians','PINN vs SF128 group median'),
    ('capacity','训练阶次 6：SF32 在 smooth 优于 PINN，在其余原始源上劣于 PINN','SF32 can beat the PINN on the smooth source','PINN vs SF32 group median'),
    ('nye_m5','训练阶次 6、m=5：smooth/localized 的组中位数改善，nonsmooth 恶化','reduced-smoothness source can worsen at $m=5$','m5 Nye effect on group median'),
    ('training_order','训练阶次变化的配对差方向','For the PINN at $m=45$, order-10-minus-order-6','order10-order6'),
]


def build(root,claims,rows):
    manuscript=root.parent/'baseline/paper/manuscript.tex';raw=manuscript.read_bytes();lines=raw.decode('utf8').splitlines()
    def refs(anchor):
        found=[i+1 for i,line in enumerate(lines) if anchor in line]
        assert found,anchor
        return dict(file='../baseline/paper/manuscript.tex',anchor=anchor,lines=found)
    result=[]
    for ident,label,anchor,kind in MAPPINGS:
        entry=dict(id=ident,statement=label,manuscript=refs(anchor),quantity=kind,budgets={})
        for budget in ['B1','B2','B3']:
            matches=[c for c in claims if c['budget']==budget and c['claim']==kind]
            changed=[c['case'] for c in matches if c['endpoint_comparison']=='改变']
            pending=[c['case'] for c in matches if c['status']=='待收敛确认'];sensitive=[c['case'] for c in matches if c['status']=='待数值确认']
            point='未知' if len(matches)!=3 else '改变：'+', '.join(changed) if changed else '保持'
            display=point
            if pending:display+='；待收敛：'+', '.join(pending)
            if sensitive:display+='；待数值确认：'+', '.join(sensitive)
            entry['budgets'][budget]=dict(display=display,point_status=point,changed_sources=changed,pending_sources=pending,response_sensitive_sources=sensitive,
                evidence=[dict(case=c['case'],baseline=c['baseline'],current=c['current'],quantity=c['quantity'],endpoint_comparison=c['endpoint_comparison'],status=c['status'],source=f"analysis/qualitative_claims.json[budget={budget},case={c['case']},claim={kind}]") for c in matches])
        result.append(entry)
    rules=json.loads((root/'analysis/cause_rules.json').read_text(encoding='utf8'))
    gap=dict(id='residual_field_gap',statement='低观测残差可与较高场误差并存',manuscript=refs('small acquired-data residual can coexist with appreciable full-field error'),
        quantity='Existence in the selected full-model settings, using the declared posthoc hard-case thresholds.',
        thresholds=dict(data_max=rules['poor_data_fit_threshold'],stress_min=rules['large_target_error'],source='analysis/cause_rules.json#poor_data_fit_threshold,large_target_error'),budgets={})
    for budget in ['B1','B2','B3']:
        witnesses=[r for r in rows if r['budget']==budget and r['variant']=='full' and r['train_loss']<=rules['poor_data_fit_threshold'] and r['stress_error']>rules['large_target_error']]
        confirmed=[r for r in witnesses if r['all_fits_stability_confirmed'] and r['response_converged']]
        display=('保持（端点现象）' if budget!='B3' else '保持（有稳定且响应通过的例证）' if confirmed else '待收敛或数值确认') if witnesses else '本次阈值下未观察到'
        gap['budgets'][budget]=dict(display=display,witnesses=[dict(key=r['key'],train_loss=r['train_loss'],stress_error=r['stress_error'],stable=r['all_fits_stability_confirmed'],response_converged=r['response_converged'],source=r['source']) for r in witnesses],confirmed_keys=[r['key'] for r in confirmed])
    result.append(gap)
    for ident,label,anchor,display in [
        ('kernel_condition','固定源空间的目标可辨识性条件及新增观测的核单调性','exact target identifiability on a declared source space requires','理论命题；预算不改变该条件'),
        ('ensemble_design','ensemble 覆盖率与主动采样比较','Ensemble coverage stays below','未检验；本次预算结果不外推'),
    ]:result.append(dict(id=ident,statement=label,manuscript=refs(anchor),budgets={budget:dict(display=display) for budget in ['B1','B2','B3']}))
    return dict(manuscript_sha256=hashlib.sha256(raw).hexdigest(),claims=result,
        interpretation='The manuscript m5 statement is about group medians. A reversal of the median paired difference alone does not reverse that statement. Point-direction retention is not statistical equivalence. The residual-gap row is an explicitly thresholded existence check in the selected full-model subset, not a causal proof.',
        not_retested=['ensemble coverage','prospective acquisition','shifted cusp locations','refitted higher source-quadrature metric'],
        source='config.json#jobs; analysis/qualitative_claims.json; analysis/all_endpoints.json')
