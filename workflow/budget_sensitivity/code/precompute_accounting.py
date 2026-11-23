"""Account for all saved cached candidates, whether used or redundant."""
import json


def summarize(root):
    used=set()
    for p in (root/'results/budget_continuation/B3').glob('*/fit.json'):
        r=json.loads(p.read_text())
        used.update(f['artifact_directory'].replace('\\','/') for f in r['optimization'] if f.get('precomputed_candidate'))
    rows=[]
    for p in sorted((root/'results/budget_candidate_cache/B3').glob('*/*/candidate_result.json')):
        r=json.loads(p.read_text());base=p.parent;pub=base/'publication.json';fit=root/'results/budget_continuation/B3'/base.parent.name/'fit.json'
        artifact=str(base.relative_to(root)).replace('\\','/')
        rows.append(dict(source=str(p.relative_to(root)).replace('\\','/'),artifact_directory=artifact,training_wall_seconds=r['precompute_training_wall_seconds'],total_wall_seconds=r['precompute_total_wall_seconds'],used_in_saved_fit=artifact in used,primary_fit_saved=fit.exists(),publication_status=json.loads(pub.read_text())['status'] if pub.exists() else 'unknown'))
    return dict(scope='Additional wall time spent computing immutable candidates in parallel. Primary per-case elapsed times exclude this work; effective trajectory counts include an adopted candidate exactly once. Redundant candidates are retained and included in compute costs.',saved=len(rows),used_in_saved_fits=sum(r['used_in_saved_fit'] for r in rows),unused_after_primary_completion=sum(r['primary_fit_saved'] and not r['used_in_saved_fit'] for r in rows),awaiting_primary_completion=sum(not r['primary_fit_saved'] for r in rows),training_wall_sum=sum(r['training_wall_seconds'] for r in rows),total_wall_sum=sum(r['total_wall_seconds'] for r in rows),records=rows)
