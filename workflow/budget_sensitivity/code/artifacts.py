"""Resolve an original fit to its separately saved, verified stability extension."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]

def load_json(path):return json.loads(path.read_text(encoding='utf8'))

def primary_paths():
    return [p for bu in ['B1','B2','B3'] for p in sorted((ROOT/'results'/bu).glob('*/fit.json'))]

def extension_path(original):
    return ROOT/'results/budget_continuation/B3'/original.parent.name/'fit.json'

def effective_path(original):
    if original.parent.parent.name!='B3':return original
    ext=extension_path(original)
    if ext.exists() and load_json(ext).get('stability_complete') and (ext.parent/'endpoint.json').exists():return ext
    return original

def optimization_stable(f):
    return f.get('stability_pass',False) or (f['optimizer_tolerance_reached'] and f['trailing_50_plateau'])

def row_stable(r):return all(optimization_stable(f) for f in r['optimization'])
