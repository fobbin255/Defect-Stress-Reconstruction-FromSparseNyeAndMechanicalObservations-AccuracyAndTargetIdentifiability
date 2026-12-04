"""Plot stored two-component Nye fields and verify them against the original fits."""
import json
import os
import sys
from pathlib import Path

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS_ROOT.parent
BASELINE_ROOT = ROOT / "baseline"
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASELINE_ROOT / "code"))
os.environ["MPLCONFIGDIR"] = str(ANALYSIS_ROOT / "audit" / ".mpl-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from core import Potential, Truth, fields, grid, torch

CASES = "baseline/paper/figures/reconstruction_cases_manifest.json"
ENDPOINTS = "baseline/response/endpoints.json"
LABELS = {"smooth": "Smooth", "localized": "Localized", "nonsmooth": "Reduced smoothness"}


def load_cases():
    cases = json.loads((ROOT / CASES).read_text())["cases"]
    endpoints = {r["key"]: r for r in json.loads((ROOT / ENDPOINTS).read_text()) if r["folder"] == "fits"}
    points = grid(17, .37)
    metadata, images = [], []
    for row in cases:
        key = row["key"]
        saved = f"budget_sensitivity/results/B1/{key}/diagnostics.npz"
        weights = f"baseline/fits/{key}.pt"
        legacy = f"baseline/fits/{key}.npz"
        network = Potential()
        network.load_state_dict(torch.load(ROOT / weights, map_location="cpu", weights_only=True))
        ref = Truth(row["case"])
        with np.load(ROOT / saved) as data, np.load(ROOT / legacy) as old:
            np.testing.assert_array_equal(data["evaluation_points"], points)
            pred, truth = data["alpha"], data["truth_alpha"]
            for model, alpha, eta in [(network, pred, old["eta"]), (ref, truth, old["truth_eta"])]:
                _, from_weights, third_derivative = fields(model, points, 3)
                np.testing.assert_array_equal(from_weights.detach().numpy(), alpha)
                np.testing.assert_array_equal(third_derivative.detach().numpy(), eta)
        endpoint = endpoints[key]
        stressfile = f"baseline/response/{endpoint['evaluation_order']}/{key}.npz"
        with np.load(ROOT / stressfile) as response:
            weight = np.sqrt([1., 1., 2.])
            checked = np.linalg.norm((response["stress"] - response["truth"]) * weight) / np.linalg.norm(response["truth"] * weight)
        np.testing.assert_allclose(checked, [endpoint["stress_error"], row["stress_error"]], rtol=0, atol=1e-12)
        difference = pred - truth
        ratio = np.linalg.norm(difference) / np.linalg.norm(truth)
        metadata.append(dict(label=row["case_label"], key=key, case=row["case"], seed=row["seed"],
                             m=row["count"], alpha_error=float(ratio), stress_error=endpoint["stress_error"],
                             stress_recomputed=float(checked), evaluation_order=endpoint["evaluation_order"],
                             alpha_source=saved + "#alpha,truth_alpha,evaluation_points",
                             stress_source=ENDPOINTS + f"[folder=fits,key={key}]#stress_error",
                             stress_arrays=stressfile + "#stress,truth", weight_file=weights, eta_file=legacy,
                             exact_alpha_and_eta_array_checks=True))
        images.append([truth, pred, difference])
    return metadata, images


def draw(rows, vectors, group):
    # One column per case. The fixed width and height reserve space for the baseline stress panel above.
    fig, axes = plt.subplots(3, len(rows), figsize=(8.8, 4.65), layout="constrained")
    for j, (row, components) in enumerate(zip(rows, vectors)):
        magnitudes = [np.linalg.norm(x, axis=-1).reshape(17, 17) for x in components]
        shared = max(magnitudes[0].max(), magnitudes[1].max())
        for i, z in enumerate(magnitudes):
            ax = axes[i, j]
            vmax = shared if i < 2 else z.max()
            im = ax.imshow(z, origin="lower", interpolation="nearest", vmin=0, vmax=vmax,
                           cmap="viridis" if i < 2 else "magma")
            # Arrows show signed (alpha13,alpha23) or signed prediction minus reference.
            xy = np.arange(2, 17, 4)
            arrow = components[i].reshape(17, 17, 2)[np.ix_(xy, xy)]
            ax.quiver(xy, xy, arrow[:,:,0], arrow[:,:,1], angles="xy", scale_units="xy",
                      scale=vmax/3.4, color="white", edgecolor="0.2", linewidth=.21,
                      width=.012, pivot="mid")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{row['label']}  {LABELS[row['case']]}", fontsize=10)
            if j == 0:
                ax.set_ylabel(["Reference " + r"$\alpha$", "Predicted " + r"$\alpha$",
                               "Vector error"][i], fontsize=10)
            bar = fig.colorbar(im, ax=ax, fraction=.051, pad=.025, ticks=[0, vmax/2, vmax], format="%.2g")
            bar.ax.tick_params(labelsize=8)
    fig.savefig(ANALYSIS_ROOT / "paper" / "figures" / f"source_{group}.pdf", dpi=600, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    rows, images = load_cases()
    for group, part in [("lower", slice(0, 3)), ("higher", slice(3, None))]:
        draw(rows[part], images[part], group)
    output = {"definition": "alpha: Frobenius norm of (prediction-reference) over sites and both components / norm(reference); stress: same over tensor components weighted (1,1,2).",
              "case_manifest": CASES, "cases": rows}
    (ANALYSIS_ROOT / "audit/source_errors.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
