"""Combine the baseline narrative with freshly computed scientific sections."""
from pathlib import Path
import json,re
P=Path(__file__).resolve().parent.parent
TITLE='Conditional defect-stress recovery from sparse Nye and mechanical observations'
def main():
    from reconstruction_figures import main as figures
    figures()
    paper=P/'paper'; generated=(paper/'manuscript.tex').read_text(encoding='utf8')
    template=(P/'code/templates/manuscript_baseline.tex').read_text(encoding='utf8')
    nums=json.loads((P/'analysis/paper_numbers.json').read_text());sums=json.loads((P/'analysis/summaries.json').read_text())
    cases=json.loads((paper/'figures/reconstruction_cases_manifest.json').read_text())['cases']
    def s(case,m=45,nye=True,method='PINN'):
        return next(r['median'] for r in sums if (r['case'],r['count'],r['nye'],r['method'],r['order'],r['variant'])==(case,m,nye,method,6,'full'))
    stats='; '.join(f"{c}: {s(k):.3f} versus {s(k,method='SF128'):.3f}" for k,c in [('smooth','smooth'),('localized','localized'),('nonsmooth','reduced smoothness')])
    abstract=r'''Sparse Nye observations constrain a dislocation source and its elastic stress unequally. We couple a neural plastic potential to a differentiable elastic solver through the inc--Nye relation, and compare it with source-energy, stress-energy and stress-active Tikhonov estimators that share the same source metric and observation budget. Across three fixed synthetic sources and five seeds, adding 24 Nye scalars to paired mechanical data yields conditional stress-error gains: smooth and localized sources improve at most budgets, whereas the reduced-smoothness source worsens at $m=5$ (medians '''+f"{s('nonsmooth',5,False):.3f} without Nye versus {s('nonsmooth',5):.3f} with Nye). At $m=45$ with Nye data, PINN versus SF128 medians are {stats}; SF32 remains lower on the smooth source ({s('smooth',method='SF32'):.3f}). "+r'''Refined field maps and residual diagnostics show how close observation fits can coexist with elevated field errors. The study is a controlled two-dimensional isotropic synthetic evaluation; measured EBSD transfer is outside its scope.'''
    cov=nums['coverage']
    conclusion=r'''Within a hard inc--Nye coupling, sparse Nye observations improve defect-stress reconstruction conditionally. At $m=45$ with Nye data, PINN versus SF128 medians are '''+stats+f"; the smooth-source SF32 median of {s('smooth',method='SF32'):.3f} remains below the PINN. "+r'''The reduced-smoothness source worsens at $m=5$. Stress and incompatibility diverge in the null-space diagnostic, and ensemble intervals under-cover at nominal 95\% ('''+f"{100*cov['localized']['median']:.1f}\\% and {100*cov['nonsmooth']['median']:.1f}\\%"+r'''). The study is a controlled two-dimensional isotropic synthetic evaluation of three primary fields and five seeds per setting.'''
    core=generated[generated.index(r'\section{Results}'):generated.index(r'\section{Discussion and experimental scope}')]
    diag=r'''\subsection{Representative reconstructions and fit-versus-field diagnostics}
Figures~\ref{fig:reconstruction_cases} and \ref{fig:reconstruction_higher} display the lowest- and highest-error seed for each primary source at $m=45$ with Nye, plus the highest-error reduced-smoothness case at $m=5$. Ranking uses the final refined relative stress error, with ties resolved by seed number. Selection takes place after evaluation and serves illustration; all five seeds enter the reported statistics. Labels L and H denote within-setting error ranks, and B5 denotes the additional low-budget case. The supplement lists every candidate rank.

The stress panels use the final response order for each fit and the reference evaluated at that same order. Their third column is $\sqrt{(\Delta\sigma_{xx})^2+(\Delta\sigma_{yy})^2+2(\Delta\sigma_{xy})^2}$, consistent with the tensor norm in the aggregate metric. The incompatibility panel uses automatic derivatives of the saved potential at the same 289 evaluation positions. Color limits span all displayed values; reference and predicted stress share a scale within each row.

\begin{figure}[t]\centering\includegraphics[width=0.98\linewidth]{figures/reconstruction_cases_lower.pdf}\caption{Lower-error reconstructions L1--L3: the minimum refined stress-error seed within each source at $m=45$ with Nye. Columns show reference and predicted defect-stress magnitude, stress tensor error norm, and absolute incompatibility error. Scales vary by row; each reference/prediction pair shares one scale.}\label{fig:reconstruction_cases}\end{figure}
\begin{figure}[t]\centering\includegraphics[width=0.98\linewidth]{figures/reconstruction_cases_higher.pdf}\caption{Higher-error reconstructions H1--H3: the maximum refined stress-error seed within each source at $m=45$ with Nye. B5 is the maximum at reduced-smoothness $m=5$ with Nye. Columns and scale conventions match the lower-error panels.}\label{fig:reconstruction_higher}\end{figure}

Figure~\ref{fig:fit_vs_field_error} compares final refined field error with observation residuals. The all-data MSE belongs to the final refit on every acquired observation. The separate validation panel uses the held-out MSE of the selected candidate before refitting; that score guided selection and is not an independent test of the final fit. The $m=5$ cases use fixed regularization and have no selection-validation score. Filled circles denote Nye-assisted fits and open triangles mechanics-only fits.
'''
    low=min(r['train_loss'] for r in cases);high=max(r['train_loss'] for r in cases)
    b5=next(r for r in cases if r['case_label']=='B5')
    diag+=f"The seven displayed cases have all-data MSEs from {low:.2e} to {high:.2e}. B5 has relative stress error {b5['stress_error']:.3f} and all-data MSE {b5['train_loss']:.2e}. These observations establish that a small acquired-data residual can accompany appreciable field error. The controls below assess candidate mechanisms.\n"
    diag+=r'''\begin{figure}[ht]\centering\includegraphics[width=0.98\linewidth]{figures/fit_vs_field_error.pdf}\caption{Final refined field error versus normalized observation MSE for 120 primary PINN fits (training order 6). Panels distinguish all fits, 30 fixed-regularization fits, 90 spatial-selection fits, and the selected candidates' pre-refit validation scores. The dashed line is the acquired-data poor-fit threshold 0.1, and is not applied to the validation panel.}\label{fig:fit_vs_field_error}\end{figure}
'''
    core=core.replace(r'\subsection{Capacity and regularization geometry}',diag+r'\FloatBarrier'+'\n'+r'\subsection{Capacity and regularization geometry}',1)
    text=template.replace('@@ABSTRACT@@',abstract).replace('@@CONCLUSION@@',conclusion).replace('@@RESULTS_AND_IDENTIFIABILITY@@',core)
    assert re.search(r'\\title\{([^}]+)',text).group(1)==TITLE
    assert '@@' not in text
    (paper/'manuscript.tex').write_text(text,encoding='utf8')
    from write_paper import table
    sup=(paper/'supplement.tex').read_text(encoding='utf8')
    ranks=json.loads((paper/'figures/reconstruction_cases_manifest.json').read_text())['all_rankings']
    addition=r'''\clearpage\section{Reconstruction cases and residual diagnostics}
The main-text reconstruction and residual figures use final refined stress arrays. Case selection is a post-evaluation illustration and does not alter training, hyperparameter selection or the complete five-seed summaries. The following table includes all five candidates in each selection group. The minimum and maximum at $m=45$ and the maximum at reduced-smoothness $m=5$ are shown. Ties use ascending seed.
'''
    labels={'smooth':'Smooth','localized':'Localized','nonsmooth':'Reduced smoothness'}
    addition+=table(['Source','$m$','Rank','Seed','Final order','Stress error'],[[labels[r['case']],r['count'],r['rank'],r['seed'],r['evaluation_order'],f"{r['stress_error']:.6f}"] for r in ranks],'Complete candidate ordering for the reconstruction panels.')
    addition+=table(['Case','Seed','All-data MSE','Selected-candidate validation MSE'],[[r['case_label'],r['seed'],f"{r['train_loss']:.3e}",'-- (fixed)' if r['selection_validation_mse'] is None else f"{r['selection_validation_mse']:.3e}"] for r in cases],'Residuals have distinct fitting roles: all-data residual after refit, and held-out selection score before refit. Neither is an independent test score of the final refitted model.')
    addition+=r'''The stress error map is the weighted norm of the tensor difference, rather than the difference between two tensor magnitudes. Incompatibility comes from saved automatic derivatives and does not depend on the elastic response order. The residual scatter includes every primary order-6 PINN fit at $m=5,10,20,45$, with both Nye branches (120 fits). It separates 30 fixed-regularization fits from 90 fits with spatial selection. The selected-candidate scores are minima over the six regularization candidates. They are used for selection and should be interpreted accordingly.
'''
    sup=sup.replace(r'\end{document}',addition+r'\end{document}');(paper/'supplement.tex').write_text(sup,encoding='utf8')
if __name__=='__main__':main()
