# Reproduction acceptance record

The reference set is the 24-page manuscript and the 15-page supplement supplied for submission. The numerical checks below use the saved experiment and independently regenerated exhibits. The published TeX sources can be compiled locally. The page text check normalizes Unicode using NFKC, removes whitespace, and hashes each page as UTF-8 with SHA-256.

| Exhibit or record | Observed result |
|---|---|
| Manuscript | The six inherited numerical tables and budget Table 8 match the final rows. The literature comparison in Table 1 uses the final authored text. |
| Supplement | All 29 tables match, including 386 data rows. Table S26 compares 114 settings at each budget. Table S27 lists the 15 B3 response-refinement failures, including the three main-table cases. The four scientific figures were regenerated. |
| Figure 7 | The graphics stream on manuscript page 15 is identical to the reference figure stream. In both the rebuilt figure and the reference, the 24 medians and 48 interval ends agree with the seed-level values to within `5.5e-9` when decoded from PDF coordinates. The two upper axis limits are approximately 2.05468658 and 0.55. The largest interval endpoints are 1.96706970 and 0.47521481. |
| Table 8 | The six rows, 24 median/interval entries, all 72 displayed numbers, two daggers and the sample-extrema caption match the typeset table on manuscript page 17. The rebuilt and submitted TeX differ only in newline representation. |
| Other scientific figures | Twelve of the 15 figure files have identical decoded PDF drawing streams. Figure 7 and Supplementary Figures S1 and S3 have matching data geometry. The maximum discrepancy of normalized plot coordinates for S1 and S3 is below `6e-9` of the respective axes extent. All 15 figures have matching extracted text and drawing operator sequences. In Figures 3a, 3b, 4a and 4b, all 70 embedded raster images match the reference in dimensions and decoded pixel data. |
| Typesetting | Tectonic 0.17.0 compiled the manuscript to 24 pages and the supplement to 15 pages. All 39 pages match the corresponding final PDFs after Unicode and whitespace normalization of the extracted text. |
| Archived records | The member inventory verifies all 28,189 records in the 98 archives. All 2,027 model-state files, 9,610 numeric array files and 2,542 loss-history files retain their source bytes. Experiment names and paths were updated in 1,283 JSON and nine CSV records. Historical audit digests identify inputs as recorded during the original research runs. |
| Baseline and budget runs | 2,295 baseline endpoints, 342 primary budget endpoints and 38 initialization controls. Every one of the 114 saved B1 repeats agreed exactly with its original fit under the recorded checks. Independent aggregation recovered all 84 expected budget summary groups. |
| Training smoke test | In the earlier numerical acceptance run, a fit for the smooth source, seed 17, 45 mechanical observations and Nye data, training order 6 and B1 budget, independently reproduced all six candidate scores, the selected regularization `0.0001`, six weight tensors and prediction arrays exactly. The full experimental campaign was not rerun during packaging. |

The embedded Arial font in the submitted Figure 7 is version 7.06. The local redraw used version 7.07. Text spacing and page boxes differ, so PDF file hashes for these redraws differ. Numeric plotting checks use coordinates decoded separately from each PDF. The original publication figures are available under `reference/`.

`publication.json` contains per-figure hashes and coordinate checks. `figure7_values.json` contains the five seed values, median, bounds and axis limits for every plotted point. `table8_cells.json` identifies the source endpoint for each cell.

