"""Normalize extension provenance paths and compute accounting from saved logs."""
from pathlib import Path
import json,hashlib,os
ROOT=Path(__file__).resolve().parents[1]
audit=ROOT/'audit/extension_metadata_repairs.json'
records=json.loads(audit.read_text(encoding='utf8')) if audit.exists() else []
for p in sorted((ROOT/'results/budget_continuation/B3').glob('*/fit.json')):
    before=p.read_bytes();r=json.loads(before);out=p.parent;original=ROOT/r['original_source'].replace('\\','/');old=json.loads((original/'fit.json').read_text())
    selection=json.loads((out/'candidate_selection.json').read_text());new_calls=0
    for i,f in enumerate(r['optimization']):
        if i<len(selection['candidates']):
            reused=selection['candidates'][i]['reused'];base=original if reused else out/f'candidate_{i:02d}'
            if f.get('precomputed_candidate'):
                base=ROOT/f['artifact_directory'];assert base.resolve().is_relative_to(ROOT/'results/budget_candidate_cache/B3') and not reused
        else:reused=f.get('reused_original',False);base=original if reused else out/'refit'
        for name in ['curve_file','iterations_file']:
            f[name]=os.path.relpath(base/Path(f[name]).name,out).replace('\\','/')
        f['artifact_directory']=str(base.relative_to(ROOT)).replace('\\','/')
        if not reused:new_calls+=sum(1 for _ in (out/f['curve_file']).open(encoding='utf8'))
    r['extension_loss_evaluations']=new_calls;r['original_loss_evaluations']=old['closure_calls'];r['closure_calls']=old['closure_calls']+new_calls
    r['closure_calls_scope']='All loss evaluations expended in original B3 plus post-hoc extension, including Adam; actual L-BFGS closure counts remain in per-fit optimization records.'
    after=json.dumps(r,indent=2).encode('utf8')
    if before!=after:
        records.append(dict(path=str(p.relative_to(ROOT)),before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(after).hexdigest(),change='Provenance path normalization and loss-evaluation accounting; numerical fit fields, arrays and model weights unchanged.'))
        p.write_bytes(after)
audit.write_text(json.dumps(records,indent=2),encoding='utf8')
print('metadata repair records',len(records))
