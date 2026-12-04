"""Apply the submission layout to regenerated table bodies and collect scientific figures."""
from pathlib import Path
import json
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parent
TABLE = re.compile(r"\\begin\{(table|longtable)\}.*?\\end\{\1\}", re.S)
ROW = re.compile(r"^(?!\\)(?=[^\n]* & )[^\n]+?\\\\$", re.M)
FIGURE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")

def read_text(path):
    # The distributed final TeX uses both CRLF and CRCRLF.
    return path.read_bytes().replace(b"\r\r\n", b"\n").replace(b"\r\n", b"\n").decode("utf8")

def read_json(path):
    return json.loads(path.read_bytes())

def budget_check_rows():
    """Derive supplementary Tables S26 and S27 from the effective primary fits."""
    config = read_json(ROOT / "budget_sensitivity/config.json")
    endpoints = read_json(ROOT / "budget_sensitivity/analysis/all_endpoints.json")
    selected = {job["key"] for job in config["jobs"]}
    main_keys = {job["key"] for job in config["jobs"] if "main45" in job["scope_reasons"]}
    threshold = config["response_threshold"]
    source_names = {"smooth": "Smooth", "localized": "Localized", "nonsmooth": "Reduced smoothness"}
    summary, details = [], []
    for budget in ("B1", "B2", "B3"):
        fits = [row for row in endpoints if row["budget"] == budget]
        if len(fits) != len(selected) or {row["key"] for row in fits} != selected:
            raise ValueError(f"Incomplete or duplicate primary fits for {budget}")
        failures = sorted((row for row in fits if row["response_change"] >= threshold),
                          key=lambda row: row["key"])
        confirmed = sum(row["all_fits_stability_confirmed"] for row in fits)
        main_failed = sum(row["key"] in main_keys for row in failures)
        summary.append(f"{budget} & {len(fits)} & {len(failures)} & {confirmed} & "
                       f"{main_failed}/{len(main_keys)}" + r"\\")
        if budget == "B3":
            for row in failures:
                name = source_names[row["case"]]
                if row["key"] in main_keys:
                    name += r"$^{\dagger}$"
                fields = [name, str(row["seed"]), str(row["count"]), str(row["order"]),
                          row["variant"].replace("_", " "), f"{row['response_change']:.6f}",
                          str(row["evaluation_order"]), f"{row['stress_error']:.6f}"]
                details.append(" & ".join(fields) + r"\\")
    return summary, details


def compose(template, computed, edition, saved):
    data_rows = [ROW.findall(block.group()) for block in TABLE.finditer(computed)]
    if edition == "supplement":
        data_rows[25:25] = budget_check_rows()
    expected = 7 if edition == "main" else 29
    if len(data_rows) != expected or len(TABLE.findall(template)) != expected:
        raise ValueError(f"Unexpected number of {edition} tables")
    accepted = []

    def replace(match):
        index = len(accepted)
        raw = match.group(0)
        original = list(ROW.finditer(raw))
        reference_rows = [row.group() for row in original]
        if edition == "main" and index == 0:
            accepted.append(dict(number=1, kind="literature comparison", rows=len(reference_rows)))
            return raw
        calculated = data_rows[index]
        if edition == "main" and r"\label{tab:design}" in raw:
            calculated = [re.sub(r"-?\d+\.\d{3}", lambda n:"$"+n[0]+"$", row) for row in calculated]
        same = calculated == reference_rows
        if saved and not same:
            raise ValueError(f"{edition} table {index+1} differs from the reference")
        accepted.append(dict(number=index+1, rows=len(calculated), matches_reference=same))
        if edition == "supplement" and index == 26:
            # Retraining can change the number of B3 refinement failures.
            return raw[:original[0].start()] + "\n".join(calculated) + raw[original[-1].end():]
        if not calculated or len(calculated) != len(original):
            raise ValueError(f"Unexpected dimensions for {edition} table {index+1}")
        rows = iter(calculated)
        return ROW.sub(lambda _: next(rows), raw)

    result = TABLE.sub(replace, template)
    return result, accepted

def main(reference, mode):
    saved = mode == "saved"
    root = ROOT / "publication"
    report = {"mode":mode, "tables":{}, "figure_files":[]}
    for edition, filename in [("main","manuscript.tex"),("supplement","supplement.tex")]:
        folder = root / edition
        (folder / "figures").mkdir(parents=True, exist_ok=True)
        template = read_text(reference / edition / filename)
        generated = read_text(ROOT / "baseline/paper" / filename)
        result, checks = compose(template, generated, edition, saved)
        (folder / filename).write_text(result, encoding="utf8")
        report["tables"][edition]=checks
        for name in FIGURE.findall(result):
            base = Path(name).name
            generated = ROOT / ("manuscript_analysis" if base.startswith("source_") else "baseline") / "paper/figures" / base
            shutil.copyfile(generated, folder / name)
            report["figure_files"].append(f"{edition}/{name}")
    for filename in ["references.bib", "SageV.bst", "sagej.cls", "sage-template-readme.txt"]:
        shutil.copyfile(reference / "main" / filename, root / "main" / filename)
    budget = read_text(ROOT/"manuscript_analysis/paper/budget_table.tex")
    expected = read_text(reference/"main/budget_table.tex")
    # Include the caption, order, precision, brackets and dagger positions in this check.
    budget_equal = budget.strip() == expected.strip()
    if saved and not budget_equal:
        raise ValueError("Table 8 differs from the final TeX")
    (root/"main/budget_table.tex").write_text(budget,encoding="utf8")
    report["tables"]["main"].append(dict(number=8, rows=len(ROW.findall(budget)), matches_reference=budget_equal))
    b1 = read_json(ROOT/"budget_sensitivity/audit/b1_reproduction.json")
    budget_checks = read_json(ROOT/"budget_sensitivity/audit/summary_validation.json")
    counts = read_json(ROOT/"budget_sensitivity/analysis/progress.json")
    fit_counts = read_json(ROOT/"baseline/response/COMPLETE.json")
    cohorts = read_json(ROOT/"budget_sensitivity/analysis/counts.json")
    baseline = read_json(ROOT/"baseline/response/endpoints.json")
    b3 = next(r for r in cohorts if r["budget"]=="B3" and r["cohort"]=="selected_all")
    main_b3 = next(r for r in cohorts if r["budget"]=="B3" and r["cohort"]=="main45")
    assert b1["n"] == 114 and counts["evaluated_primary"] == 342 and counts["restarts"] == 38
    assert fit_counts["endpoints"] == len(baseline) == 2295
    assert budget_checks["status"]=="verified" and budget_checks["complete"]
    if saved:
        assert b1["exact"] == 114 and (b3["response_sensitive"],main_b3["response_sensitive"],b3["poor_data_fit"]) == (15,3,9)
    report["numerical"] = dict(baseline=len(baseline), budgets=counts["evaluated_primary"], restarts=counts["restarts"],
        b1_exact=b1["exact"], budget_summary_groups=budget_checks["summary_count"], b3_sensitive=b3["response_sensitive"],
        b3_main_sensitive=main_b3["response_sensitive"], b3_poor_fits=b3["poor_data_fit"])
    assert len(report["figure_files"]) == len(set(report["figure_files"])) == 15
    (root/"exhibits.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report["numerical"]))

if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])

