"""New observations from the budget experiment, with per-pair raw provenance."""
import json


def build(rows, baseline, hard, root, main_keys):
    old = {r['key']: r for r in baseline if r['method'] == 'PINN'}
    findings = []
    for budget in ['B2', 'B3']:
        current = [r for r in rows if r['budget'] == budget and r['key'] in main_keys]
        for field, label in [('stress_error', '主表中部分种子的应力误差高于 baseline'),
                             ('selected_lambda', '主表中部分所选正则值随训练预算改变')]:
            pairs = []
            for r in current:
                v = old[r['key']]
                changed = r[field] > v[field] if field == 'stress_error' else r[field] != v[field]
                pairs.append(dict(key=r['key'],baseline=v[field],current=r[field],changed=changed,
                    optimization_confirmed=r['all_fits_stability_confirmed'],
                    response_converged=r['response_converged'],
                    baseline_source=v['source']+'#'+field,
                    current_source=(r['fit_source'] if field=='selected_lambda' else r['source'])+'#'+field))
            findings.append(dict(id=field+'_vs_baseline',budget=budget,label=label,
                status='新出现（本预算实验）' if any(p['changed'] for p in pairs) else '未观察到',
                count=sum(p['changed'] for p in pairs),n=len(pairs),expected=len(main_keys),
                complete=len(pairs)==len(main_keys),
                optimization_confirmed=sum(p['optimization_confirmed'] for p in pairs),
                response_unconfirmed=sum(not p['response_converged'] for p in pairs),pairs=pairs,
                interpretation=('有限阶次端点的逐种子变化；不等同于组中位数或统计显著性。' if field=='stress_error'
                    else '预算效应包含候选排名及终拟合变化；该计数不能单独归因于终拟合优化。')))
    pairs=[]
    for h in hard:
        if not h.get('source_quadrature') or 'B1' not in h['budgets'] or 'B3' not in h['budgets']:continue
        baseline_path=(root/h['budgets']['B1']['source']).parent/'source_quadrature.json'
        if not baseline_path.exists():continue
        a=json.loads(baseline_path.read_text(encoding='utf8'));b=h['source_quadrature']
        pairs.append(dict(key=h['key'],baseline=a['relative_12_48'],current=b['relative_12_48'],
            changed=b['relative_12_48']>a['relative_12_48'],
            optimization_confirmed=h['selection_and_refit_stability_confirmed'],
            baseline_source=str(baseline_path.relative_to(root)).replace('\\','/')+'#relative_12_48',
            current_source=b['source']+'#relative_12_48'))
    findings.append(dict(id='source_quadrature_gap_vs_B1',budget='B3',
        label='难例中源积分差异随预算扩大',status='新出现（本预算实验）' if any(p['changed'] for p in pairs) else '未观察到',
        count=sum(p['changed'] for p in pairs),n=len(pairs),expected=len(hard),complete=len(pairs)==len(hard),
        optimization_confirmed=sum(p['optimization_confirmed'] for p in pairs),response_unconfirmed=None,pairs=pairs,
        interpretation='比较同一 case 在各自拟合端点的 q12–q48 相对差异；它记录离散目标敏感性的预算依赖，不能分离选择与优化的因果贡献。'))
    return findings
