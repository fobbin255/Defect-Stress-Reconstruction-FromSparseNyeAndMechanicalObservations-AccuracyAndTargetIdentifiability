# Reproducibility package

Companion code and synthetic data for *Defect-Stress Reconstruction from Sparse Nye and Mechanical Observations: Accuracy and Target Identifiability*, by Zihang Bin. The benchmark compares a physics-informed neural network with six regularized linear estimators for a two-dimensional isotropic problem.

The [manuscript source](reference/main/manuscript.tex) and [supplement source](reference/supplement/supplement.tex) compile to 24 and 15 pages, respectively. The reference directories include the BibTeX database, Sage Vancouver bibliography style, document class, table input and all 15 scientific figure files. The four field panels in Figures 3 and 4 are exported at 600 dpi. Repository filenames are stable; the TeX input paths correspond to those filenames. A rebuild writes its outputs to `publication/main/` and `publication/supplement/` in the output directory.

## Reproduce the published exhibits

Run the commands from the repository root. The tested environment used 64-bit CPython 3.14.6 on Windows and CPU PyTorch. Allow about 7 GB of additional disk space for a saved-output run. The first environment matches the numerical study. The smaller plotting environment matches the separate Matplotlib release used in the final redraw of Figure 7 and Supplementary Figures S1 and S3.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
python -m venv .plot-venv
.\.plot-venv\Scripts\python -m pip install -r requirements-figures.txt
.\.venv\Scripts\python reproduce.py saved --out ../rebuilt --plot-python .plot-venv/Scripts/python.exe
```

The output directory must be new. The equivalent POSIX interpreter paths are `.venv/bin/python` and `.plot-venv/bin/python`. Windows was used for the recorded acceptance run. The optional `--plot-python` argument selects the redraw interpreter. Omitting it uses the numerical environment for every figure. The original chart typography uses Arial. Font revisions can affect text spacing, PDF geometry and file hashes.

The completed output contains `publication/main/manuscript.tex`, `publication/main/budget_table.tex`, `publication/supplement/supplement.tex`, and the 15 scientific figure PDFs referenced by the two documents. Table 1 of the manuscript is an editorial literature comparison. The other seven manuscript tables and all 29 supplementary tables use regenerated data rows. The final TeX supplies captions, narrative text and page layout. `publication/exhibits.json` lists the checks. Supplementary Tables S26 and S27 use the effective primary endpoints at each budget, including completed B3 continuations, to recompute stability counts and list the cases that failed response refinement. Per-stage output is under `logs/`.

To compile the two documents, install Tectonic 0.17.0 and run the following commands. On first use Tectonic may need its standard TeX resource bundle.

```powershell
tectonic --keep-logs ../rebuilt/publication/main/manuscript.tex
tectonic --keep-logs ../rebuilt/publication/supplement/supplement.tex
```

## Inputs and saved results

| Location | Contents |
|---|---|
| `observations/` | 25 source/layout datasets covering three primary sources and two cusp shifts, each at seeds 17, 29, 43, 59 and 71. Each NPZ contains observed mechanical and Nye scalars, positions, acquisition order, scales and reference arrays. |
| `workflow/baseline/` | Synthetic source and noise generation, elastic operators, observation-only spatial selection, baseline estimators, ablations, acquisition, quadrature controls, response refinement, and baseline analysis. `protocol.json` defines the observation and evaluation conventions. |
| `workflow/budget_sensitivity/` | Frozen list of 114 budget-study settings, optimizer budgets and seeds, fitting and continuation code, and independent summary checks. `code/cohort.py` reconstructs the selection rule from the baseline fits. |
| `workflow/manuscript_analysis/code/` | Seven illustrated Nye-field reconstructions checked against model weights and the final stress metric, and the Table 8 generator. |
| `workflow/redraw_final.py` | Regenerates Figure 7 and the two revised supplementary plots from seed-level stress endpoints. |
| `data/` | 98 ZIP files grouped under `data/baseline/` and `data/budget_sensitivity/` containing 28,189 original research records. These include model states, linear coefficients, candidate scores, prediction arrays, loss histories, ensemble and acquisition records, response-refinement trajectories, and archived verification. `members.json` maps each unpacked relative path to its SHA-256, uncompressed size and ZIP filename. |
| `reference/` | The final TeX sources, bibliography, document class and scientific figures. `page_text_sha256.json` records the normalized text digest of each page in the original documents. The hashes of the original submission PDFs and LaTeX archive are in `submission_sha256.json`. |
| `verification/` | Acceptance results, Figure 7 values, and the rebuilt Figure 7 and Table 8. |

The saved workflow verifies each extracted file and places archived summaries outside the calculation directories. It regenerates observations and compares them with the distributed datasets and 114 saved B1 training inputs. It then recomputes baseline and budget statistics, checks B1 against the original model states and predictions, and typesets the tables. The 2,295 baseline evaluation endpoints include 1,550 primary/control fits, 255 common-quadrature controls, 250 ensemble-member fits and 240 linear fits on acquired data. The extended-budget experiment adds 342 primary endpoints and 38 initialization controls. In result tables, `baseline` identifies the original estimator campaign. B1 repeats its training budget on 114 selected settings, and B2 and B3 extend the budget on those same settings.

## Rerun the experiments

```powershell
.\.venv\Scripts\python reproduce.py full --out ../retrained --workers 4 --plot-python .plot-venv/Scripts/python.exe
```

This path regenerates observations, constructs elastic operators, trains the baseline estimators and ensembles, performs spatial model selection, fits the three budget levels, runs the prescribed initialization controls and B3 continuation, and evaluates and plots the results. It uses the published settings in `workflow/budget_sensitivity/config.json`. `--workers` controls the budget campaign. The baseline training code uses four CPU workers with one numerical thread each. Allow hours of CPU time, substantial RAM for high-order response operators, and space for multi-gigabyte optimizer histories. After an interruption, use the same full command with `--resume` and the same destination after the previous invocation has stopped. The individual fit drivers reuse completed records. Wall-clock costs reflect the machine and scheduling of each run.

The original optional parallel candidate cache and the retired fresh-memory diagnostic trials are preserved in the archive. The full command uses the sequential candidate protocol within each fit and the state-preserving continuation for published comparisons. The original timing and auxiliary scheduling histories belong to the saved run.

## Verify an upload or a rebuild

```powershell
python reproduce.py verify
.\.plot-venv\Scripts\python verify_publication.py --out ../rebuilt --report ../rebuilt/pdf-comparison.json
```

The first command verifies the distributed files. The second compares all 15 regenerated figures with the reference figures, including the plotted medians and interval bounds in Figure 7. After compiling both documents, add `--compiled` to check the text of all 39 pages against the recorded digests and verify the printed Figure 7 and Tables 8, S26 and S27. If you have the submitted ZIP or its extracted directory, `--submission PATH_TO_SUBMISSION` also verifies its file hashes and checks the exhibits in those PDFs.

For this five-seed design, the reported nominal 95% percentile interval for a median reaches the sample extrema. Fifteen of the 114 B3 settings, including three of the 30 main-table endpoints, missed the terminal response-refinement criterion. These settings and the affected Table 8 daggers are retained. The study uses synthetic observations throughout.


The research code and data are distributed under the MIT License; see `LICENSE`. The third-party SAGE class and BibTeX style are subject to their publisher’s terms; see [template notice](reference/main/sage-template-readme.txt).
