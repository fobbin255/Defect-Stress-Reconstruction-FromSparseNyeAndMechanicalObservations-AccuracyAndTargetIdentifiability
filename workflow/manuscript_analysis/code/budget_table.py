"""Typeset budget_sensitivity sensitivity statistics and record each source field and paired endpoint."""
import json
from pathlib import Path
import numpy as np

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS_ROOT.parent
SOURCES = {"smooth": "Smooth", "localized": "Localized", "nonsmooth": "Reduced smoothness"}


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def one(rows, **criteria):
    hits = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    if len(hits) != 1:
        raise ValueError(f"Expected one match for {criteria}, found {len(hits)}")
    return hits[0]


def build():
    summary_path = "budget_sensitivity/analysis/summaries.json"
    summaries = read(summary_path)
    fields, lines = [], []
    for case, display in SOURCES.items():
        for order in [6, 10]:
            cells = [display, str(order)]
            for budget, method in [("B1","PINN"), ("B2","PINN"), ("B3","PINN"), ("baseline","SF128")]:
                criteria = dict(case=case, order=order, nye=True, count=45, budget=budget, method=method)
                row = one(summaries, **criteria)
                values = row["values"]
                np.testing.assert_allclose([row["median"], row["low"], row["high"]],
                                           [np.median(values), min(values), max(values)], rtol=0, atol=1e-14)
                assert row["confidence_level"] == .95 and row["n"] == len(values) == 5
                cell = "{median:.3f} [{low:.3f}, {high:.3f}]".format(**row)
                marker = r"$^{\dagger}$" if row["response_sensitive_keys"] else ""
                cells.append(cell + marker)
                fields.append(dict(display=cell, criteria=criteria, path=summary_path,
                                   fields={k:row[k] for k in ["median","low","high","n","confidence_level"]},
                                   underlying=row["sources"], response_sensitive=row["response_sensitive_keys"]))
            lines.append(" & ".join(cells) + r"\\")
    table = r"""\begin{table}[htbp]\centering\small
\caption{Training-budget sensitivity of relative defect-stress error at $m=45$ with Nye observations. Entries are medians [nominal 95\% bootstrap intervals] across five paired seeds (with $n=5$, the nominal 95\% percentile interval spans the sample extrema). The three budget columns use the PINN. SF128 is the linear fit at the indicated elastic training order. A dagger marks groups containing endpoints that failed response refinement.}
\label{tab:budget}\setlength{\tabcolsep}{3.5pt}
\resizebox{\linewidth}{!}{\begin{tabular}{llcccc}\toprule
Source & Order & B1 & B2 & B3 & SF128\\\midrule
""" + "\n".join(lines) + "\n" + r"\bottomrule\end{tabular}}\end{table}"
    (ANALYSIS_ROOT/"paper"/"budget_table.tex").write_text(table + "\n", encoding="utf-8")
    (ANALYSIS_ROOT/"audit"/"budget_cells.json").write_text(json.dumps(fields, indent=2), encoding="utf-8")


if __name__ == "__main__":
    build()
