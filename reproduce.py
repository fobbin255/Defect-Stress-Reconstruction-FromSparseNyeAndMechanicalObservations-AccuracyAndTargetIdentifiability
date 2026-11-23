"""Rebuild the submission's scientific exhibits in a fresh working directory."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

REPO = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_bytes())

def verify():
    manifest = read(REPO / "SHA256.json")
    for name, expected in manifest.items():
        with (REPO / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Repository checksum mismatch in {name}")
    print(f"Verified {len(manifest)} repository files", flush=True)

def unpack(root):
    members = read(REPO / "data/members.json")
    parts = defaultdict(dict)
    for name, (digest, size, part) in members.items():
        parts[part][name] = (digest, size)
    for part, expected in sorted(parts.items()):
        with ZipFile(REPO / "data" / part) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError(f"Member list mismatch in {part}")
            for name, (digest, size) in expected.items():
                # Keep archived summaries outside the computation tree. Every reported
                # table and figure must be regenerated even when a saved copy exists.
                base = root
                if name.startswith(("baseline/analysis/", "budget_sensitivity/analysis/", "budget_sensitivity/audit/")):
                    base = root / "archived"
                destination = (base / name).resolve()
                if not destination.is_relative_to(root) or destination.exists():
                    raise ValueError(f"Invalid extraction destination for {name}")
                data = archive.read(name)
                if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Member checksum mismatch in {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
    print(f"Verified and extracted {len(members)} records in {len(parts)} archives", flush=True)

def stage(root, name, *args, python=None):
    script = root / name
    label = "_".join([name.replace("/", "_"), *(Path(arg).name for arg in args)])
    log = root / "logs" / (label + ".log")
    print(f"Running {name} {' '.join(args)}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", MPLCONFIGDIR=str(root / ".matplotlib"), PYTHONDONTWRITEBYTECODE="1")
    with log.open("wb") as stream:
        result = subprocess.run([python or sys.executable, "-B", str(script), *args], cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf8", errors="replace")[-4000:], file=sys.stderr)
        raise RuntimeError(f"Stage failed. See {log}")
    with (root / "logs/completed.txt").open("a", encoding="utf8") as stream:
        stream.write(f"{name} {' '.join(args)}\n")

def prepare(root, mode):
    if root.exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    if (REPO.is_relative_to(root) or root.is_relative_to(REPO / "workflow") or
        root.is_relative_to(REPO / "reference") or root.is_relative_to(REPO / "data")):
        raise ValueError("Choose an independent output directory.")
    root.mkdir(parents=True)
    shutil.copytree(REPO / "workflow", root, dirs_exist_ok=True)
    for name in ["logs", "baseline/paper/figures", "baseline/analysis", "baseline/validation", "budget_sensitivity/logs", "budget_sensitivity/audit",
                 "budget_sensitivity/results", "budget_sensitivity/analysis", "manuscript_analysis/paper/figures", "manuscript_analysis/audit"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    if mode == "saved":
        unpack(root)

def run(mode, root, workers, plot_python, resume):
    state = root / "run_mode.json"
    if resume:
        if mode != "full" or not state.is_file() or read(state) != {"mode":"full"}:
            raise ValueError("--resume requires the output of an interrupted full run")
    else:
        prepare(root, mode)
        state.write_text(json.dumps({"mode":mode}), encoding="utf8")
    stage(root, "baseline/code/export_observations.py")
    if mode == "full":
        for module in ["validate", "operator_cost", "campaign", "quadrature_controls", "ensembles", "nullspace",
                       "response", "validate_response", "source_energy_check", "replay_selected"]:
            stage(root, f"baseline/code/{module}.py")
        stage(root, "baseline/code/prepare_operators.py")
        stage(root, "baseline/code/prepare_operators.py", "--high")
    for module in ["analyze", "write_paper"]:
        stage(root, f"baseline/code/{module}.py")
    stage(root, "budget_sensitivity/code/cohort.py")
    if mode == "full":
        for scope in ["all", "restarts"]:
            stage(root, "budget_sensitivity/code/run_campaign.py", "--workers", str(workers), "--scope", scope)
        stage(root, "budget_sensitivity/code/evaluate.py")
        stage(root, "budget_sensitivity/code/budget_continuation.py", "--workers", str(workers))
        for module in ["normalize_extensions", "validate_stability", "diagnose", "refine_source_diagnostic"]:
            stage(root, f"budget_sensitivity/code/{module}.py")
    stage(root, "check_observations.py", str(REPO / "observations"))
    for module in ["check_b1", "analyze", "validate_summaries"]:
        stage(root, f"budget_sensitivity/code/{module}.py")
    for module in ["source_panels", "budget_table"]:
        stage(root, f"manuscript_analysis/code/{module}.py")
    stage(root, "redraw_final.py", python=plot_python)
    stage(root, "exhibits.py", str(REPO / "reference"), mode)
    print(f"Rebuilt exhibits: {root / 'publication'}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "saved", "full"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue a stopped full run in its existing output directory")
    parser.add_argument("--plot-python", type=Path, help="Python with NumPy and Matplotlib 3.11.2 for the three final redraws")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent budget-study fits in full mode")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    verify()
    if args.mode != "verify":
        if args.out is None:
            parser.error("Supply --out NEW_DIRECTORY")
        run(args.mode, args.out.resolve(), args.workers, args.plot_python.resolve() if args.plot_python else None, args.resume)

if __name__ == "__main__":
    main()

