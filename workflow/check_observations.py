"""Compare regenerated observations with all distributed layouts and historic training inputs."""
import json
from pathlib import Path
import sys
import numpy as np

run=Path(__file__).resolve().parent
baseline=Path(sys.argv[1])
files=sorted((run/"baseline/observations").glob("*.npz"))
assert len(files)==25 and {p.name for p in files}=={p.name for p in baseline.glob("*.npz")}
arrays=0
for f in files:
    with np.load(f) as actual, np.load(baseline/f.name) as expected:
        assert set(actual.files)==set(expected.files)
        for key in actual.files:
            if not np.allclose(actual[key],expected[key],rtol=1e-11,atol=1e-13):
                raise ValueError(f"{f.name}: {key}")
            arrays+=1
matched=0
for d in (run/"budget_sensitivity/results/B1").glob("*/diagnostics.npz"):
    fit=json.loads((d.parent/"fit.json").read_bytes())
    with np.load(d) as historic, np.load(run/"baseline/observations"/f"{fit['case']}_{fit['seed']}.npz") as derived:
        for a,b in [("observed_nye","observed_nye"),("nye_points","nye_points"),("observed_mechanics","observed_mechanics"),("acquisition_order","mechanical_acquisition_order")]:
            np.testing.assert_allclose(historic[a],derived[b],rtol=1e-11,atol=1e-13)
    matched+=1
assert matched==114
print(json.dumps({"datasets":len(files),"arrays":arrays,"paired_B1_observation_checks":matched}))

