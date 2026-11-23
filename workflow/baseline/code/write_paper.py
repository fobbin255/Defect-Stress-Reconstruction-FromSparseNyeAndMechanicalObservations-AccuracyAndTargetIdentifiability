"""Data-linked manuscript, supplement and author review materials."""
from analyze import *
P=HERE/'paper'
def f(x):return f'{x:.3f}'
def fs(s):return f"{s['median']:.3f} [{s['low']:.3f}, {s['high']:.3f}]"
def esc(x):return str(x).replace('_',r'\_').replace('%',r'\%')
def vlabel(v):
    labels={'full':'Full','no_CRE':'No CRE','no_coupling':'Nye disconnected','wide':'Width 24','sine':'Sine','sign_flip':r'$\kappa=-1$','scale_half':r'$\kappa=0.5$','scale_double':r'$\kappa=2$','quad24':r'$q_\alpha=24,\kappa=1$','quad24_sign_flip':r'$q_\alpha=24,\kappa=-1$','quad24_scale_half':r'$q_\alpha=24,\kappa=0.5$','quad24_scale_double':r'$q_\alpha=24,\kappa=2$'}
    return labels[v]
def table(headers,rr,caption,label='',long=False,colspec=None):
    body='\n'.join(' & '.join(map(str,r))+r'\\' for r in rr)
    if long:return '\n\\begin{longtable}{'+('l'*len(headers))+'}\\caption{'+caption+'}\\\\\n\\toprule '+' & '.join(headers)+r'\\\midrule\endfirsthead\toprule '+' & '.join(headers)+r'\\\midrule\endhead'+'\n'+body+'\n\\bottomrule\\end{longtable}\n'
    return '\n\\begin{table}[htbp]\\centering\\small\\caption{'+caption+'}'+('\\label{'+label+'}' if label else '')+'\\sbox{\\tablebox}{\\begin{tabular}{'+(colspec or 'l'*len(headers))+'}\\toprule '+' & '.join(headers)+r'\\\midrule'+'\n'+body+'\n\\bottomrule\\end{tabular}}\\ifdim\\wd\\tablebox>\\linewidth\\resizebox{\\linewidth}{!}{\\usebox{\\tablebox}}\\else\\usebox{\\tablebox}\\fi\\end{table}\n'
def figure(name,caption,label=None,width='\\linewidth'):
    return '\n\\begin{figure}[htbp]\\centering\\includegraphics[width='+width+']{figures/'+name+'.pdf}\\caption{'+caption+'}\\label{fig:'+str(label or name)+'}\\end{figure}\n'

def main():
    summaries=json.loads((OUT/'summaries.json').read_text());pairs=json.loads((OUT/'paired.json').read_text());er=json.loads((OUT/'ensembles.json').read_text());rows=json.loads((HERE/'response/endpoints.json').read_text());costs=json.loads((OUT/'cost_failure.json').read_text());nr=json.loads((HERE/'validation/nullspace.json').read_text());check=json.loads((HERE/'validation/mathematical_checks.json').read_text());refine=json.loads((HERE/'response/COMPLETE.json').read_text())
    def s(c,m=45,method='PINN',nye=True,order=6,variant='full'):
        rr=filterrows(summaries,case=c,count=m,method=method,nye=nye,order=order,variant=variant);assert len(rr)==1;return rr[0]
    def pr(kind,**kw):
        a=[r for r in pairs if r['kind']==kind and all(r.get(k)==v for k,v in kw.items())];assert len(a)==1;return a[0]
    def ensemble(c,d='initial'):return filterrows(er,case=c,design=d)
    cov={c:stat([r['coverage']['0.95'] for r in ensemble(c)]) for c in ['localized','nonsmooth']}
    sig6=sum(pr('perturbed minus correct',case=c,order=6,variant='sign_flip')['a_better'] for c in CASES)
    sig10=sum(pr('perturbed minus correct',case=c,order=10,variant='sign_flip')['a_better'] for c in CASES)
    mainstats='; '.join(f"{LABELS[c].lower()}: {f(s(c)['median'])} versus {f(s(c,method='SF128')['median'])}" for c in CASES)
    old=(HERE/'audit/manuscript_previous.tex').read_text(encoding='utf8')
    physical=old[old.index('\\section{Physical problem'):old.index('\\section{Experimental protocol}')]
    physical=physical.replace(r'\lambda\langle|\alpha_\theta|^2\rangle',r'\lambda\mathcal R_{\alpha}(\psi_\theta)')
    physical=physical.replace('The source penalty is averaged over a fixed regular grid.',r'The source penalty is $\mathcal R_{\alpha}=\tfrac12\sum_{q=1}^{144}w_q(|\alpha_{13}(x_q)|^2+|\alpha_{23}(x_q)|^2)$, with a common $12\times12$ Gauss rule on the unit-area domain for every representation.')
    physical=physical.replace('for every representation.',r'for every primary representation. A separate common $24\times24$ source-metric control is defined in Section 3.3.')
    physical=physical.replace('A degree-three, 32-coordinate version is retained as a capacity control in the supplement. This enlargement was made before final comparative claims; every enlarged-baseline outcome is included.',r'Both degree-three (32-coordinate) and degree-seven (128-coordinate) versions are evaluated. In each space, whitening uses exactly the same $\mathcal R_\alpha$ as the neural model: $Q=\tfrac12 A_\alpha^TWA_\alpha$, $b=Q^{-1/2}c$. Thus $\mathcal R_\alpha=c^Tc$ for SF at either capacity. TE and TA deliberately change the direction-dependent penalty. Their common scalar parameter grid does not equalize implicit priors or approximation classes.')
    physical=physical.replace(r'\mathrm{tr}(S^TS)/128',r'\mathrm{tr}(S^TS)/d').replace('The three priors are',r'For source dimension $d\in\{32,128\}$, the three priors are')
    physical=physical.replace('Stress norms use tensor weights $(1,1,2)$.',r'Stress norms use tensor weights $(1,1,2)$. Mechanical data are stored after subtracting the homogeneous stress and displacement solutions; the displacement subtraction is $u^L=((1-\nu^2)Tx,-\nu(1+\nu)Ty)$ for $E=1$.')
    physical=physical.replace('Stress norms use tensor weights $(1,1,2)$.',r'All reported stress targets concern the in-plane components $(\sigma_{xx},\sigma_{yy},\sigma_{xy})$, with tensor weights $(1,1,2)$.')
    source=old[old.index('\\subsection{Sources, observations'):old.index('\\subsection{Selection, optimization')]
    source=source.replace('The cases test smooth, localized and reduced-smoothness completion without selecting cases after observing method rankings.','These are three fixed fields. Two additional reduced-smoothness fields move the cusp locations from $(0.43,-0.11)$ to $(0.31,-0.21)$ and $(0.61,0.09)$, with the same amplitudes and boundary bubble; all methods and all five seeds are retained at $m=10,45$. These locations were specified before their fits. They test local sensitivity to source placement within one functional form.')
    source=source.replace('A source-disjoint generalization claim is not made: these are three deterministic fields and five realizations of sensor layout, noise and neural initialization per field.','The primary comparison contains three deterministic fields and five realizations of sensor layout, noise and neural initialization per field. The two shifted fields form a separate sensitivity experiment.')
    source=source.replace('Reference observations use a higher elastic order than training.','Reference observations use order 12 with $28\times28$ Gauss integration. Primary training uses order 6 with $12\times12$ integration; a paired order-10 training experiment uses $22\times22$ integration.')
    head=r'''\documentclass[preprint,11pt]{elsarticle}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,geometry}
\newsavebox{\tablebox}
\geometry{margin=25mm}
\hypersetup{colorlinks=true,urlcolor=blue,citecolor=blue,hypertexnames=false}
\begin{document}\begin{frontmatter}
\title{Defect-stress reconstruction from sparse Nye and mechanical observations}
\author{Zihang Bin}
\address{Department of Materials Science and Engineering, University of Toronto; Corresponding author: zihang.bin@mail.utoronto.ca; ORCID: 0009-0000-4962-0444}
\begin{abstract}
Sparse dislocation-density measurements constrain a defect source and its elastic stress unequally. We formulate a reduced-space physics-informed neural network whose potential generates plastic distortion and Nye density by automatic differentiation, coupled through the inc--Nye relation to a differentiable primal--dual elastic solver. The study tests three fixed synthetic sources, five paired seeds and 0, 5, 10, 20 or 45 mechanical scalars, with and without 24 Nye scalars. Source-, stress-energy and stress-active linear priors at 32 and 128 dimensions use the same source metric, observations and observation-only selection budget. Paired capacity, kinematic misspecification, training-order and source-location controls characterize the conditions that change the method ranking. At 45 mechanical scalars with Nye data, PINN and 128-coordinate source-energy median stress errors are '''+mainstats+'. SF32 has lower smooth-source error ('+f(s('smooth',method='SF32')['median'])+r'''). Five-member ensemble intervals are assessed by empirical coverage and prospective scalar acquisition. Finite-space null diagnostics distinguish stress information from incompatibility information. Source-quadrature sensitivity qualifies the kinematic and ensemble interpretations under this finite-data protocol.
\end{abstract}
\begin{keyword}physics-informed neural network \sep Nye tensor \sep inverse elasticity \sep dislocation stress \sep experimental design\end{keyword}
\end{frontmatter}
\begin{minipage}{\linewidth}\centering
\includegraphics[width=.96\linewidth]{figures/problem.pdf}
\refstepcounter{figure}\label{fig:problem}\par\smallskip\raggedright\small
\textbf{Figure \thefigure.} Problem setting and source-to-stress coupling. AD denotes automatic differentiation. The schematic was constructed with Matplotlib plotting primitives.
\end{minipage}
'''
    intro=r'''\section{Introduction}
Reconstructing defect stress from sparse dislocation information requires completing a source field and propagating it through elasticity. These tasks have different identifiability requirements: a source direction may strongly affect incompatibility while producing little stress. This study asks when sparse Nye observations improve the stress target, how neural and linear source representations complete the unobserved directions, and whether the resulting ensemble spread supports useful sensor acquisition.

Nye's geometrical description and Kr\"oner's continuum treatment provide the dislocation-theory setting \cite{r1,r2}. Dislocation field theory, geometrically necessary dislocations and crystal plasticity establish the relation between spatially distributed defects and mechanical response \cite{r3,r4,r5,r7,r8}. Eigenstrain mechanics supplies a complementary description \cite{r6}. Variational eigenstrain reconstruction from incomplete mechanical measurements predates neural inverse methods \cite{r41}. Recent analysis of inverse eigenstrain problems characterizes non-uniqueness and range--null decompositions \cite{r37}. The present formulation builds on these inverse-source and null-space foundations.

PINNs provide established formulations for forward and inverse problems \cite{r17,r18,r23}, including solid-mechanics inversion \cite{r19} and general differential-equation software \cite{r20}. Zhang et al. identify internal void/inclusion geometry and inclusion properties from mechanical measurements \cite{r42}. Here the unknown is a distributed plastic source observed through Nye density and mechanics. PINN conditioning and optimization behavior depend on representation and loss scaling \cite{r21,r22,r40}. The present method assigns the neural representation to the plastic potential and eliminates the elastic coefficients through fixed linear projections. The inc--Nye relation links the measured source branch and the mechanical branch. This arrangement separates source completion from enforcement of elastic equilibrium.

The methodological contribution is this explicit potential--Nye--elastic coupling and its target-specific evaluation. A common source metric permits a controlled comparison with two polynomial capacities and three regularization geometries \cite{r27,r28,r29,r30,r31}. The principal experiment measures the marginal value of adding Nye data to the same mechanical observations. Kinematic misspecification and training-order controls probe the coupling, and a prospective design experiment connects ensemble covariance with observed stress-error changes \cite{r32,r33,r34,r35,r36}. Table~\ref{tab:position} locates these contributions relative to neighboring approaches. All empirical comparisons concern the fixed synthetic fields and five seeds specified below.
'''
    intro+=table(['Related approach','Established capability','Present extension'],[
        [r'Inverse solid-mechanics PINNs \cite{r19}','Physics-constrained field inversion','Potential-derived Nye observations; elastic elimination'],
        [r'Internal-defect PINNs \cite{r42}','Void/inclusion geometry and property identification','Distributed plastic source; Nye-to-stress information'],
        [r'Variational eigenstrain inversion \cite{r41}','Stress reconstruction from incomplete mechanics','Paired incremental Nye experiment; neural completion'],
        [r'Eigenstrain null-space analysis \cite{r37}','Non-uniqueness and unobservable source components','Finite Nye observation map; separate stress and inc targets'],
        [r'Goal-oriented design \cite{r33,r34}','Target covariance reduction','Five-member empirical covariance tested prospectively']],
        'Relation to established inverse-mechanics methods. The comparison identifies differences in unknowns, observation types and numerical formulation.','tab:position',colspec=r'p{.23\linewidth}p{.27\linewidth}p{.40\linewidth}')
    protocol=r'''\subsection{Selection, optimization and five-seed statistics}
Seeds are 17, 29, 43, 59 and 71. The mechanical observations arrive in five-component site blocks. At $m=0$ or 5, both Nye branches use the fixed value $\lambda=10^{-2}$, because a single mechanical site cannot support spatial training and validation. The no-observation case returns the zero field. At $m\ge10$, the first acquired mechanical site is held out, with the remaining mechanical sites assigned to training. Acquired Nye sites with zero-based indices 0, 3, 6 and 9 are held out; a Nye site coinciding with an acquired mechanical site follows that site's fold. All components at a coordinate remain together. Both folds contain observations, and each representation uses the same assignments.

The candidate grid is $\{10^{-6},10^{-4},10^{-2},1,10^2,10^4\}$. Selection minimizes the mean squared normalized held-out residual, followed by a refit to all acquired observations. The fixed-$\lambda$ cases make one fit; the holdout cases use six candidates and one refit per method. SF, TE and TA are separate reported estimators, rather than choices made using true stress. Each neural candidate uses 150 Adam steps, learning rate 0.006, and at most 25 L-BFGS iterations; the final refit uses 300 Adam steps and the same L-BFGS limit. Candidates share the initialization seed. The two hidden layers have width 12, with 218 parameters; width 24 has 722 parameters. Linear solutions minimize their quadratic objectives. Equal candidate counts establish a comparable tuning budget; CPU cost is measured separately.

Stress error is the relative norm of defect stress at the 289 evaluation positions, with tensor weights $(1,1,2)$. The denominators use the independent reference defect field. Incompatibility error uses the corresponding relative scalar norm. For each setting, we report the median and a nominal 95\% percentile bootstrap interval \cite{r26}, enumerating all $5^5=3125$ ordered resamples. With five observations this interval reaches the sample endpoints. For an independent continuous population, the sample-minimum/sample-maximum interval covers its median with probability $1-2(1/2)^5=93.75\%$; thus the nominal bootstrap label is descriptive and does not provide exact 95\% population coverage. Paired comparisons resample the five within-seed differences and report how many favor each method. The number of independent datasets remains five.

\subsection{Kinematic and discretization interventions}
The soft-physics ablation removes only the constitutive-gap term. The disconnected observation ablation removes the Nye residual from the mechanical potential and coincides with the mechanics-only fit under the paired seed. Width and activation controls change the network while retaining the fitting protocol. These ablations leave the hard potential identity intact.

To perturb the kinematic coupling, the observation branch retains $\alpha=\Delta\psi$ while the mechanical branch receives $p_\kappa=\kappa p(\psi)$, with $\kappa=-1,1/2,2$. It therefore has $\mathrm{inc}\,p_\kappa=-\kappa\eta$; $\kappa=1$ obeys the unchanged Eq.~(3). The relative identity mismatch is $|1-\kappa|$. The intervention changes the full source-to-mechanics relation, including plastic boundary traces and the amplitude of the constitutive-gap term. Its outcome measures sensitivity to this declared misspecification.

Primary fits use training order 6. All seven estimators are retrained at order 10 for $m=10,45$ with Nye data on the three original sources; the sign/scale controls are also retrained at order 10 for $m=10$. This paired experiment changes the training operator. Separately, every saved prediction is evaluated at elastic orders 20 and 28, with additional orders 40, 56 and 64 where the change exceeds 1\% of the reference defect-stress norm. Ensemble members within a group use a common final evaluation order. The source penalty retains its common quadrature when training order changes. High-order stress residuals at acquired sensors quantify how well a selected training fit transfers to the refined response.

Source-energy quadrature is checked independently at $12\times12$, $24\times24$ and $48\times48$ sites. A common $24\times24$ fitting-metric control repeats all seven estimators on all three primary sources and all five seeds at $m=10,45$ with Nye data, and repeats the three kinematic perturbations at $m=10$. Elastic training order remains 6. These 255 additional fits isolate source-penalty quadrature from the training-operator change. The original fitting metric and all its outcomes remain reported.

\subsection{Ensemble intervals and prospective sensing}
Five independently initialized members are fitted to each fixed dataset \cite{r38}. Bayesian PINNs provide a distinct posterior-inference approach to noisy inverse problems \cite{r24}. The present interval $\bar\sigma_j\pm z_{(1+p)/2}s_j$ is evaluated at nominal levels $p=0.5,0.8,0.9,0.95$, using sample standard deviation $s_j$. Empirical coverage averages over stress components and positions, then summarizes the five outer datasets. These spatial values are correlated. The intervals measure initialization spread conditional on the data; noise is not resampled across members, and no calibrated posterior interpretation is imposed. Predictive calibration and error describe different properties \cite{r25,r39}.

For the localized and reduced-smoothness fields, an initial set of ten mechanical and 24 Nye scalars is augmented with five individual mechanical scalars from the same remaining pool. Four rules are tested: ensemble covariance, 32-coordinate linear Gaussian covariance, 128-coordinate linear Gaussian covariance, and uniform random scalars without replacement. The linear prior covariance is the identity in common source-energy coordinates, with normalized observation-noise variance $10^{-4}$. Ensemble covariance has rank at most four. All acquisitions use only available observations and model predictions, followed by a complete refit with paired initialization seeds. A five-member PINN reconstructs all acquired datasets; the six linear estimators are also evaluated on each acquisition in the supplement.

For target map $T$, covariance $C$, candidate row $h^T$ and noise variance $r$, the greedy score is
\begin{equation}
\Delta V=\frac{\|W_T^{1/2}TCh\|_2^2}{r+h^TCh},\qquad C_{\rm new}=C-\frac{Chh^TC}{r+h^TCh}.\tag{11}
\end{equation}
The ensemble substitutes empirical target--observation cross-covariance. This criterion ranks predicted variance reductions; the experiment evaluates realized stress-error changes after acquisition.

'''
    results=r'\section{Results}'+'\n'+r'\subsection{Incremental Nye information}'+'\n'
    results+=figure('nye_increment',r'Incremental Nye information at fixed mechanical counts. The PINN and the fixed 128-coordinate SF estimator each use the same five datasets with and without 24 Nye scalars. Points show medians; bars show nominal 95\% bootstrap intervals described in Section 3.2. The six-prior record is retained in the supplementary tables.')
    results+=table(['Source','$m$','PINN','SF128','TE128','TA128'],[[LABELS[c],str(m)]+[fs(s(c,m,me)) for me in ['PINN','SF128','TE128','TA128']] for c in CASES for m in [10,45]],r'Relative defect-stress error with Nye observations. Median [nominal 95\% bootstrap interval], five seeds per entry.','tab:main')
    results+='At $m=45$, the paired PINN-minus-SF128 differences are '+ '; '.join(f"{LABELS[c].lower()}: {fs(pr('PINN minus baseline',case=c,count=45,nye=True,baseline='SF128'))}, with PINN lower in {pr('PINN minus baseline',case=c,count=45,nye=True,baseline='SF128')['a_better']}/5 pairs" for c in CASES)+'. The signs refer to within-seed comparisons; a difference of group medians is a separate quantity.\n\n'
    results+='At $m=5$, the PINN medians without and with Nye data are '+ '; '.join(f"{LABELS[c].lower()}: {f(s(c,5,nye=False)['median'])} and {f(s(c,5)['median'])}" for c in CASES)+'. Both branches use the same fixed regularization value at this count. Adding data changes the fitted completion, and finite regularization and optimization can produce non-monotone target error.\n'
    results+=r'\subsection{Capacity and regularization geometry}'+'\n'
    results+=table(['Source','PINN','SF32','SF128','PINN lower vs SF32'],[[LABELS[c],fs(s(c)),fs(s(c,method='SF32')),fs(s(c,method='SF128')),str(pr('PINN minus baseline',case=c,count=45,nye=True,baseline='SF32')['a_better'])+'/5'] for c in CASES],r'Explicit capacity control at $m=45$ with Nye data. The two SF spaces use the same integrated source metric as the PINN. All TE/TA capacities appear in Supplementary Section S3.','tab:capacity')
    results+='The capacity comparison changes both the available polynomial directions and their conditioning. Neural parameter count does not equal a linear approximation-space dimension. The observed rankings therefore describe regularized completion at the stated capacities. The comparison against SF32 alone would omit the larger space represented in Table~\\ref{tab:capacity}.\n'
    results+=r'\subsection{Soft physics and kinematic coupling}'+'\n'
    results+=table(['Source','Full','No CRE','Nye off','Wide','Sine'],[[LABELS[c]]+[fs(s(c,10,variant=v)) for v in ['full','no_CRE','no_coupling','wide','sine']] for c in CASES],r'Neural ablations at order 6 and $m=10$ with 24 available Nye scalars. Nye off omits those residuals; no CRE retains hard equilibrium and the potential identity.','tab:ablation')
    results+=figure('kinematics',r'Kinematic misspecification at $m=10$ with Nye data, retrained at orders 6 and 10. Scaling changes the mechanical distortion while the measured Nye convention remains fixed. The identity in Eq.~(3) is retained as the correctly specified reference.')
    results+=f'Sign reversal raises stress error in {15-sig6}/15 paired fits at training order 6 and {15-sig10}/15 at order 10. '
    results+='For coefficient doubling, the correct and doubled medians at order 6 are '+ '; '.join(f"{LABELS[c].lower()}: {f(s(c,10)['median'])} and {f(s(c,10,variant='scale_double')['median'])}" for c in CASES)+'. The sign and scale contrasts probe sensitivity of the implemented coupling under the declared kinematic conventions. Boundary traces, finite-space bias and regularization accompany the imposed mismatch.\n'
    results+=r'\subsection{Training resolution and response refinement}'+'\n'
    results+=figure('training_order',r'Independent retraining at two elastic orders. Every point uses the same observations and initialization as its paired counterpart. Final stress errors use the separate response-refinement procedure; this separates training-operator sensitivity from evaluation sensitivity.')
    results+='For the PINN at $m=45$, order-10-minus-order-6 paired differences are '+ '; '.join(f"{LABELS[c].lower()}: {fs(pr('order10 minus order6',case=c,count=45,method='PINN'))}" for c in CASES)+'. These changes quantify the effect of the training discretization under the same optimization budget.\n\n'
    results+=f"Across {refine['endpoints']} saved fits, the maximum final successive response change is {100*refine['max_change']:.4f}\\%; {refine['sensitive_endpoints']} endpoints remain at or above 1\\%. "
    results+='Supplementary Section S9 lists the high-order sensor residuals and every endpoint requiring orders above 28. These are finite refinement comparisons. The reference data were generated at order 12, so their own discrepancy against the refined response is reported separately.\n'
    energy=json.loads((HERE/'validation/source_energy_quadrature.json').read_text());e12=[r for r in energy['rows'] if r['reg_q']==12];e24=[r for r in energy['rows'] if r['reg_q']==24]
    results+=f"The source-energy audit finds {sum(r['relative_fitting_48']>.01 for r in e12)}/{len(e12)} original neural fits with more than 1\\% change between the fitting rule and the 48-by-48 rule; the maximum change is {100*max(r['relative_fitting_48'] for r in e12):.2f}\\%. This exposes under-resolution of the integrated regularizer in some fits, especially misspecified couplings and localized-source ensemble members. "
    results+='At $m=45$, changing the common source rule from 12 to 24 points per axis gives PINN paired stress-error differences of '+ '; '.join(f"{LABELS[c].lower()}: {fs(pr('source_q24 minus q12',case=c,count=45,method='PINN'))}" for c in CASES)+'. '
    results+='The sign-flip control under the 24-by-24 metric raises error in '+str(15-sum(pr('perturbed minus correct q24',case=c,variant='sign_flip')['a_better'] for c in CASES))+'/15 pairs. The complete quadrature and coefficient-scaling comparisons are retained in Supplementary Section S9. Ensemble-design results use the original discrete source metric; their interpretation includes its measured quadrature sensitivity.\n'
    results+=f"Among the 75 neural metric-refinement controls, {sum(r['relative_fitting_48']>.01 for r in e24)} retain source-energy changes above 1\\% against the 48-by-48 rule, with maximum {100*max(r['relative_fitting_48'] for r in e24):.2f}\\%. Source-energy quadrature remains unresolved at the 1-percent criterion for these two fits.\n"
    results+=r'\subsection{Sensitivity to source placement}'+'\n'
    results+=table(['Source location','$m$','PINN','SF32','SF128'],[[LABELS[c],str(m)]+[fs(s(c,m,me)) for me in ['PINN','SF32','SF128']] for c in ['nonsmooth','nonsmooth_left','nonsmooth_right'] for m in [10,45]],r'Three fixed cusp locations within the reduced-smoothness functional form. The original location and two prescribed shifts are all reported; each entry uses five seeds.','tab:shifts')
    results+='Moving the cusp changes its alignment with the sensors and the polynomial representation. Table~\\ref{tab:shifts} measures that local sensitivity. It describes three locations within the same analytic functional form, alongside the primary three-field comparison.\n'
    results+=r'\subsection{Ensemble coverage and observation design}'+'\n'
    results+=figure('uncertainty_design',r'Initial ensemble calibration and prospective acquisition. Coverage is first evaluated within each outer dataset and summarized across five datasets. Acquisition adds five scalars from the same pool; all right-panel reconstructions use five-member PINN ensembles.')
    results+='Initial nominal 95\\% interval coverage is '+ '; '.join(f"{LABELS[c].lower()}: {100*cov[c]['median']:.1f}\\% [{100*cov[c]['low']:.1f}, {100*cov[c]['high']:.1f}]" for c in ['localized','nonsmooth'])+'. Low coverage records the discrepancy between initialization spread and realized prediction error under shared representation, omitted noise resampling and five-member sampling.\n'
    results+=table(['Source','Comparator','Ensemble minus comparator','Ensemble lower'],[[LABELS[c],name,fs(pr('ensemble design minus comparator',case=c,comparator=name)),str(pr('ensemble design minus comparator',case=c,comparator=name)['a_better'])+'/5'] for c in ['localized','nonsmooth'] for name in ['linear32','linear128','random','initial']],r'Paired prospective design effects on ensemble-mean stress error. Negative differences favor ensemble acquisition; the initial comparator uses ten rather than fifteen mechanical scalars.','tab:design')
    results+='The paired intervals and counts in Table~\\ref{tab:design} quantify the observed design ranking. A low-rank empirical covariance can omit directions relevant to actual error; its variance-reduction score is therefore assessed through realized reconstructions.\n'
    results+=r'\subsection{Computational cost and unsuccessful fits}'+'\n'
    results+=table(['Order','Estimator','Fits','Median seconds','Non-finite','Poor fit','Error $>1$'],[[str(r['order']),r['method'],str(r['n']),f(r['seconds_median']),str(r['nonfinite']),str(r['poor_fit']),str(r['error_gt1'])] for r in costs],r'Fitting cost and outcomes for original-source full estimators with $m\ge10$. Timing includes candidate training and final refitting, excludes operator construction, and reflects concurrent CPU execution. Poor fit denotes mean squared normalized acquired-data residual above 0.1. Error above one is an evaluation failure relative to the zero-field predictor.','tab:cost')
    results+='All finite and unsuccessful predictions remain in their assigned settings. Supplementary Section S8 reports ensemble and acquisition overhead; S9 reports response-operator construction. Counts, wall-clock times and optimizer calls are stored per fit.\n'
    trained=[r for r in rows if r['method']=='PINN' and (r['count']>0 or r['nye'])]
    results+=f"Across all {len(trained)} neural fits with observations, {sum(r['failed'] for r in trained)} have non-finite final losses, {sum(r['poor_data_fit'] for r in trained)} exceed the stated acquired-data residual threshold, and {sum(r['stress_error']>1 for r in trained)} have relative stress error above one. The fifteen no-observation outputs are zero fields by convention and are excluded from this training-failure denominator.\n"
    ident=r'''\section{Identifiability of stress and incompatibility}
For an observation map $H$ and a target map $T$, exact target identifiability on a declared source space requires $\ker H\subseteq\ker T$. If $Hh=0$ and $Th\ne0$, two sources produce the same data and different targets. Adding Nye rows to a fixed $H$ intersects its kernel with the kernel of the Nye map. Thus exact linear ambiguity can only decrease, even though regularized finite-sample error can increase.

For a numerical null-space basis $N_\tau$ obtained from an SVD with relative cutoff $\tau$, we report $\|TN_\tau\|_F^2/\|T\|_F^2$ in the common source-energy coordinates. The cutoff sweep distinguishes stable unresolved target energy from a single threshold decision. The 32- and 128-coordinate spaces quantify sensitivity to representation. The stress target includes tensor weights; the incompatibility target differentiates the same source potential a third time.
'''
    ident+=figure('nullspace',r'Numerical null-space target energy at $m=45$, both capacities and five SVD cutoffs. Curves summarize five observation layouts. The coordinate metric is fixed by common integrated Nye energy. Relative-cutoff ranks are numerical diagnostics; exact kernel monotonicity does not require a cutoff.')
    for dim in [32,128]:
        rr=[r for r in nr if r['dimension']==dim and r['count']==45 and r['nye'] and r['cutoff']==1e-4]
        ident+=f"At relative cutoff $10^{{-4}}$ in {dim} dimensions, median unresolved target energy is {np.median([r['eta_null_energy'] for r in rr]):.3f} for incompatibility and {np.median([r['stress_null_energy'] for r in rr]):.3f} for stress. "
    ident+='Differentiation amplifies unobserved spatial variation, while elastic propagation attenuates many such directions. This accounts for a mechanism by which incompatibility and stress recovery diverge. The finite diagnostic describes directions inside its declared span; source approximation, optimizer behavior and elastic discretization contribute additional errors.\n'
    discussion=r'''\section{Discussion and experimental scope}
The neural potential supplies a nonlinear completion rule for partially observed defect fields. Its scientific role is assessed through the incremental Nye experiment, two linear capacities and the paired training-order study. The tested settings provide examples of relative gains and losses. Source-location shifts quantify one additional sensitivity within the reduced-smoothness form; they leave broader source-distribution generalization untested. Equal candidate counts control selection opportunity, while the cost table exposes the substantial difference between quadratic linear fitting and neural optimization.

The sign/scale intervention preserves the measured Nye convention while altering its mechanical meaning. It gives supportive evidence for sensitivity to the specified coupling under the tested observations. Optimization, regularization, boundary traces and finite elastic resolution also affect the result. Equation (3) follows from the stated kinematics and derivative conventions; comparative prediction errors are not a proof of that identity. The source network is queryable at arbitrary coordinates, with discrete elastic projections and quadrature providing its mechanical response.

HR-EBSD offers a route to relative elastic-strain and rotation-gradient information. Wilkinson and collaborators developed high-resolution strain measurement and dislocation-density applications \cite{r9,r10,r14}; Britton and collaborators examined rotation effects, stress fields and pattern-related accuracy \cite{r11,r12,r13,r15}. Relative deviatoric strain and reference-pattern dependence require explicit treatment. Surface derivatives leave some three-dimensional components unobserved. A specimen study needs an anisotropic observation operator, boundary and reference-pattern nuisance parameters, and spatial noise covariance. Nye and mechanical quantities derived from the same patterns share errors. Step size and detector binning also affect inferred dislocation density \cite{r16}. The present study uses fixed two-dimensional isotropic synthetic sources and independent Gaussian noise. Measured EBSD patterns and instrument-noise validation are outside its experiments.

The source-location and training-order experiments quantify two sensitivities within the synthetic setting. Experimental transfer requires the observation and boundary models specified above.
\section{Conclusions}
The potential-based PINN couples sparse Nye measurements to a differentiable elastic reconstruction while retaining the explicit inc--Nye identity. The common-metric baseline comparison and paired order controls characterize source completion at specified capacities and resolutions. At $m=45$ with Nye data, the PINN versus SF128 median errors are '''+mainstats+'. '
    discussion+='At the same count, the smooth-source SF32 median is '+f(s('smooth',method='SF32')['median'])+', below the PINN median; the larger linear space alone does not determine the ranking. The five-member initial intervals attain '+ ' and '.join(f"{100*cov[c]['median']:.1f}\\%" for c in ['localized','nonsmooth'])+' coverage at nominal 95\\% for the localized and reduced-smoothness cases. Paired design effects, source shifts and null-space diagnostics specify the limitations of using those reconstructions for incompatibility recovery and acquisition. These conclusions concern three fixed primary fields, two prescribed same-form shifts and five seeds per setting.\n'
    declarations=old[old.index('\\section*{Author contributions}'):old.index('\\begin{thebibliography}')]
    tex=head+intro+physical+'\\section{Experimental protocol}\n'+source+protocol+results+ident+discussion+declarations+'\\begin{thebibliography}{42}\n\\input{references.tex}\n\\end{thebibliography}\n\\end{document}\n'
    eq=(HERE/'audit/equation3_verbatim.tex').read_text().strip();assert eq in tex
    (P/'manuscript.tex').write_text(tex,encoding='utf8')
    # Supplementary numerical records are complete groups, not selected successful cases.
    sup=r'''\documentclass[11pt]{article}
\usepackage[a4paper,margin=22mm]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,graphicx,hyperref}
\newsavebox{\tablebox}
\renewcommand{\thetable}{S\arabic{table}}\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{secnumdepth}{2}\renewcommand{\thesection}{S\arabic{section}}
\title{Supplementary material: Defect-stress reconstruction from sparse Nye and mechanical observations}
\author{Zihang Bin}\date{}\begin{document}\maketitle
\section{Fixed sources and numerical protocol}
The primary fields are the three potentials in main Eqs. (8)--(10). Two same-form reduced-smoothness fields replace the cusp coordinates by $(0.31,-0.21)$ and $(0.61,0.09)$. Amplitudes, boundary bubble, sensors, noise generation and five seeds remain unchanged. The main evaluation grid contains 289 offset points; the Nye candidate grid has 49 sites and the mechanical grid has nine sites. Every observation design adds five scalar components from the same remaining pool. Measurements are synthetic; no EBSD patterns are used.
\section{Common metric and observation-only selection}
For every source representation, $Q=\tfrac12\sum_q w_q A_\alpha(x_q)^TA_\alpha(x_q)$ uses the same 144 Gauss sites. The linear coefficient transform is $Q^{-1/2}$, with no eigenvalue clipping; positive eigenvalues are checked. Neural regularization integrates the same two-component source energy. The maximum whitening residual is '''+f"{max(r['error'] for r in check['common_metric']):.3e}"+r'''. TE/TA alter stress directions after this common whitening.

At $m<10$, both Nye branches use fixed $\lambda=0.01$; the no-data solution is zero. At larger counts, a mechanical site is held out and collocated Nye values follow the same fold. The following counts include all components; they are identical across the seven primary estimators.
'''
    sup+=table(['Seed','$m$','Nye','Training','Validation','Rule'],[[r['seed'],r['count'],'yes' if r['nye'] else 'no',r['training'],r['validation'],esc(r['rule'])] for r in check['splits'] if r['count']>=10],r'Nonempty spatial folds for all five seeds.')
    sup+=r'\section{Complete estimator and capacity comparison}'+'\n'+r'Every cell contains five paired seeds. Intervals are the descriptive nominal 95\% bootstrap intervals defined in main Section 3.2. Complete individual errors, selected parameters, scores and timings accompany the source package. The main figure uses the fixed SF128 prior; none of the reported comparisons selects a prior using evaluation truth. For the shifted cusp at $x=0.61$, 17 evaluation positions lie on the third-derivative jump. Saved pointwise incompatibility diagnostics there use the automatic-differentiation convention $\partial |z|/\partial z=0$ at $z=0$. The stress comparison uses the continuous plastic-strain response.'+'\n'
    sup+=figure('capacity','Both source-space capacities and all three prior geometries, with the neural estimator.')
    for c in CASES:
      for ny in [False,True]:
        sup+=table(['Estimator']+['$m='+str(m)+'$' for m in COUNTS],[[me]+[fs(s(c,m,me,nye=ny)) for m in COUNTS] for me in METHODS],LABELS[c]+(' with Nye.' if ny else ' mechanics only.'))
    sup+=r'\section{Ablations and paired kinematic effects}'+'\n'+figure('ablations','All network and soft-physics ablations at order 6 and ten mechanical scalars.')
    sup+=table(['Source','Order','Perturbation','Paired difference','Perturbed lower'],[[LABELS[r['case']],r['order'],vlabel(r['variant']),fs(r),str(r['a_better'])+'/5'] for r in pairs if r['kind']=='perturbed minus correct'],r'Perturbed-minus-correct stress error. Each contrast uses the same source, seed, acquired observations and selection protocol.')
    sup+=r'The automatic-differentiation checks of $\|\mathrm{inc}\,p_\kappa+\eta\|/\|\eta\|=|1-\kappa|$ give '+', '.join(f"$\\kappa={r['coupling']:g}$: {r['normalized_inc_nye_residual']:.6f}" for r in check['kinematic_interventions'])+'.\n'
    sup+=r'\section{Paired training-order experiment}'+'\n'
    sup+=table(['Source','$m$','Estimator','Order 10 minus 6','Order 10 lower'],[[LABELS[r['case']],r['count'],r['method'],fs(r),str(r['a_better'])+'/5'] for r in pairs if r['kind']=='order10 minus order6'],r'Effect of retraining at order 10. Final response refinement is independent of training order.')
    sup+=r'\section{Same-form source shifts}'+'\n'+figure('shifted_sources','Complete comparison at the original cusp location and two prescribed shifted locations.')
    for c in PROTOCOL['extra_sources']:
        sup+=table(['Estimator','$m=10$','$m=45$'],[[me]+[fs(s(c,m,me)) for m in [10,45]] for me in METHODS],LABELS[c]+': every fixed prior and capacity.')
    sup+=r'\section{Null-space threshold sensitivity}'+'\n'
    ntable=[]
    for dim in [32,128]:
      for ny in [False,True]:
       for tol in PROTOCOL['svd_cutoffs']:
        rr=[r for r in nr if r['dimension']==dim and r['count']==45 and r['nye']==ny and r['cutoff']==tol]
        ntable.append([dim,'yes' if ny else 'no',f'{tol:.0e}',f(np.median([r['rank'] for r in rr])),fs(stat([r['eta_null_energy'] for r in rr])),fs(stat([r['stress_null_energy'] for r in rr]))])
    sup+=table(['Dimension','Nye','Cutoff','Median rank','inc energy','Stress energy'],ntable,r'Threshold sweep at 45 mechanical scalars. Raw singular values and all observation counts are saved in the numerical record.')
    sup+=r'\section{Ensembles, acquisition and costs}'+'\n'
    et=[]
    for c in ['localized','nonsmooth']:
      for d in ['initial','ensemble','linear32','linear128','random']:
        rr=ensemble(c,d);et.append([LABELS[c],d,fs(stat([r['stress_error'] for r in rr])),fs(stat([r['coverage']['0.95'] for r in rr])),f(np.median([r['seconds'] for r in rr]))])
    sup+=table(['Source','Design','Stress error','Coverage at .95','Median seconds'],et,r'Five-member ensemble summaries, five outer datasets per row. Fitting times sum member wall-clock durations and exclude acquisition overhead.')
    sup+=figure('stress_intervals',r'Initial ensemble predictions for the first declared seed, 17, along the middle row of the offset evaluation grid ($y=-0.007647$). The shaded region is the uncalibrated nominal 95\% initialization-spread interval. Arrays for all five seeds and all design rules are supplied.')
    for c in ['localized','nonsmooth']:
        lr=[r for r in rows if r['kind']=='design_linear' and r['case']==c]
        sup+=table(['Design']+METHODS[1:],[[d]+[fs(stat([r['stress_error'] for r in filterrows(lr,design=d,method=me)])) for me in METHODS[1:]] for d in ['ensemble','linear32','linear128','random']],LABELS[c]+': linear reconstructions on exactly the acquired datasets.')
    sup+=r'\section{Mathematical checks and response refinement}'+'\n'
    sup+=f"The Eq.~(3) residual is {check['equation3_residual']:.3e}; the maximum manufactured-solution error is {max(r['error'] for r in check['manufactured']):.3e}; the independent finite-difference gradient discrepancy is {check['gradient_absolute_error']:.3e}. All checks pass their documented tolerances. The response study includes {refine['endpoints']} predictions, with maximum final relative change {refine['max_change']:.6f} and {refine['sensitive_endpoints']} at or above 0.01.\n"
    ocounts=[]
    for o in PROTOCOL['response_orders']:
        rr=[r for r in rows if r['evaluation_order']==o]
        if rr:ocounts.append([o,len(rr),f"{max(r['response_change'] for r in rr):.6f}"])
    sup+=table(['Final response order','Endpoints','Maximum last change'],ocounts,'Adaptive refinement allocation. Changes are normalized by the independent reference stress norm.')
    sensors=[]
    for c in CASES:
      for order in [6,10]:
        rr=[r for r in rows if r['kind'] in ['main','order'] and r['case']==c and r['order']==order and r['method']=='PINN' and r['count']==45 and r['nye']]
        sensors.append([LABELS[c],order,fs(stat([r['training_order_stress_observation_rmse'] for r in rr])),fs(stat([r['high_order_stress_observation_rmse'] for r in rr]))])
    sup+=table(['Source','Training order','Training response RMSE','Refined response RMSE'],sensors,'Acquired stress-component residuals, normalized by the fixed observation scale. Displacement components are excluded from this diagnostic. The complete data-fit loss includes both displacement and Nye components.')
    bias=[]
    for c in CASES+PROTOCOL['extra_sources']:
        rr=[r for r in rows if r['case']==c];top=max(r['evaluation_order'] for r in rr);tr=json.loads((HERE/'response'/str(top)/(c+'_truth.json')).read_text())
        bias.append([LABELS[c],top,f"{tr['reference12_error']:.6f}",f"{max(r['reference_stress_sensor_bias'] for r in rr):.6f}"])
    sup+=table(['Source','Reference order','Order-12 field discrepancy','Sensor bias RMSE'],bias,'Observation-generator sensitivity. Field discrepancy is relative to refined defect stress; sensor bias uses normalized stress units and all nine mechanical sites. Synthetic noise standard deviation is 0.01 in these units.')
    sup+=table(['Fitting rule','Neural fits','Above 1 percent','Maximum relative change'],[[str(q)+' by '+str(q),len(es),sum(r['relative_fitting_48']>.01 for r in es),f"{max(r['relative_fitting_48'] for r in es):.6f}"] for q,es in [(12,e12),(24,e24)]],r'Source-energy quadrature compared with the 48-by-48 rule. This is a regularizer diagnostic, distinct from the stress-response refinement criterion.')
    sup+=table(['Source','Seed','$m$','Source rule / coupling','Relative change'],[[LABELS[r['case']],r['seed'],r['count'],vlabel(r['variant']),f"{r['relative_fitting_48']:.6f}"] for r in e24 if r['relative_fitting_48']>.01],r'Every remaining source-metric sensitivity above 1\% after common 24-by-24 fitting. Here $q_\alpha$ is the number of Gauss points per axis in the source metric. These fits are retained in all paired comparisons.')
    qcost=[]
    for me in METHODS:
        a=[r for r in rows if r['kind']=='quadrature' and r['method']==me];qcost.append([me,len(a),f(np.median([r['seconds'] for r in a])),f(sum(r['seconds'] for r in a)),sum(r['failed'] for r in a)])
    sup+=table(['Estimator','Additional fits','Median seconds','Summed seconds','Non-finite'],qcost,'Costs of the source-metric refinement experiment. Neural counts include the kinematic controls; per-fit times exclude common operator construction.')
    sup+=table(['Source','$m$','Estimator','Metric 24 minus 12','Metric 24 lower'],[[LABELS[r['case']],r['count'],r['method'],fs(r),str(r['a_better'])+'/5'] for r in pairs if r['kind']=='source_q24 minus q12'],r'Common source-metric refinement, all seven estimators and all five seeds. Elastic training order remains 6.')
    sup+=table(['Source','Perturbation','Perturbed minus correct','Perturbed lower'],[[LABELS[r['case']],vlabel(r['variant']),fs(r),str(r['a_better'])+'/5'] for r in pairs if r['kind']=='perturbed minus correct q24'],r'Kinematic controls with the common 24-by-24 source metric, ten mechanical scalars and Nye data.')
    construction=json.loads((HERE/'validation/operator_construction_cost.json').read_text());responsecost=json.loads((HERE/'response/operator_cost.json').read_text())
    env=json.loads((HERE/'validation/environment.json').read_text())
    sup+='The measured environment uses '+esc(env.get('processor_name',env['processor']))+', '+str(env['logical_cpus'])+' logical processors, one numerical thread per worker and four workers per training stage. Python '+env['python'].split()[0]+', NumPy '+env['numpy']+', SciPy '+env['scipy']+' and PyTorch '+env['torch']+' were used. '+esc(env['campaign_schedule'])+' Stored per-fit durations are wall-clock timings under the recorded schedule.\n'
    sup+=table(['Component','Order','Dimension','Seconds'],[[esc(r['component']),r['order'],r.get('dimension','--'),f(r['seconds'])] for r in construction]+[['refined stress operator',r['order'],'--',f(r['seconds'])] for r in responsecost],'Separately measured construction costs on the same CPU environment. Per-fit timings exclude these reusable operators.')
    exceptional=[r for r in rows if r['evaluation_order']>28]
    if exceptional:
        sup+='\n\\clearpage\n{\\footnotesize\n'+table(['Source','Seed','$m$','Estimator / variant','Order','Change'],[[LABELS[r['case']],r['seed'],r['count'],(r['design']+' member '+str(r['member']+1)) if r['kind']=='ensemble' else r['method']+'/'+vlabel(r['variant']),r['evaluation_order'],f"{r['response_change']:.6f}"] for r in exceptional],r'Every endpoint advanced above order 28. Ensemble groups advance together if any member exceeds the threshold.',long=True)+'}\n'
    sup+=r'\section{Reproduction and author completion}'+'\n'+r'The supplied command rebuilds the tables and figures from the saved numerical arrays, with a separate option for full retraining into a new directory. The output directory may contain its validation subdirectory before mathematical checks run. Each stage records completion; resumed training checks the corresponding output records. The package includes source-generation formulas, random seeds, observation coordinates, candidate scores, model states, raw predictions and response-refinement histories. The manifest provides SHA-256 hashes. The author has confirmed review of the content. The reproducibility repository is available at \url{https://github.com/fobbin255/Defect-Stress-Reconstruction-FromSparseNyeAndMechanicalObservations-AccuracyAndTargetIdentifiability}. The journal-specific graphical-abstract submission requirement remains unconfirmed; a script-generated graphical abstract is included.'+'\n\\end{document}\n'
    import re
    sup=re.sub(r'\\section\{(?!Fixed sources|Common metric)',lambda m:'\\clearpage\n'+m.group(0),sup)
    (P/'supplement.tex').write_text(sup,encoding='utf8')
    (OUT/'paper_numbers.json').write_text(json.dumps(dict(main_summary=mainstats,coverage=cov,sign_flip_worse_order6=15-sig6,sign_flip_worse_order10=15-sig10,response=refine),indent=2))

if __name__=='__main__':
    main()
    from render_baseline import main as render_baseline
    render_baseline()
