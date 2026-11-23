"""All tables and scientific figures are computed from saved outputs."""
from benchmark import *
import csv,itertools
from collections import defaultdict
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch

OUT=HERE/'analysis';FIG=HERE/'paper/figures'
METHODS=['PINN','SF32','TE32','TA32','SF128','TE128','TA128']
LABELS={'smooth':'Smooth','localized':'Localized','nonsmooth':'Reduced smoothness','nonsmooth_left':'Shift A','nonsmooth_right':'Shift B'}
def stat(x):
    x=np.asarray(x,float);assert len(x)==5 and np.isfinite(x).all(),x
    boot=np.median(x[np.array(list(itertools.product(range(5),repeat=5)))],axis=1)
    lo,hi=np.quantile(boot,[.025,.975]);return dict(median=float(np.median(x)),low=float(lo),high=float(hi),minimum=float(x.min()),maximum=float(x.max()),values=x.tolist(),n=5)
def writecsv(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def savefig(name):
    plt.savefig(FIG/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.savefig(FIG/(name+'.png'),dpi=170,bbox_inches='tight');plt.close()
def filterrows(rows,**criteria):return sorted([r for r in rows if all(r[k]==v for k,v in criteria.items())],key=lambda r:r.get('seed',0))
def est(rows,**criteria):return stat([r['stress_error'] for r in filterrows(rows,**criteria)])
def errbar(ax,x,ss,**kw):
    y=np.array([s['median'] for s in ss]);ax.errorbar(x,y,yerr=np.array([[s['median']-s['low'] for s in ss],[s['high']-s['median'] for s in ss]]),capsize=2,**kw)
def schematic():
    fig,ax=plt.subplots(figsize=(10.8,2.05));ax.set(xlim=(0,10.8),ylim=(0,2.05));ax.axis('off')
    boxes=[(.05,.62,2.05,1.0,'Sparse observations\nNye + stress / displacement'),(2.65,.62,2.,1.,'Neural potential $\\psi$\nAD: plastic strain and Nye'),(5.15,.62,2.,1.,'inc–Nye coupling\nDifferentiable elasticity'),(7.72,.62,2.95,1.,'Defect stress + ensemble spread\nPaired linear baselines / sensing')]
    for x,y,w,h,t in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.03',fc='#edf3f8',ec='#34495e'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
    for x1,x2 in [(2.14,2.59),(4.69,5.09),(7.19,7.66)]:ax.add_patch(FancyArrowPatch((x1,1.12),(x2,1.12),arrowstyle='->',mutation_scale=13))
    ax.text(5.4,.2,'Fixed 2D synthetic sources • shared observations • five paired seeds • saved numerical outputs',ha='center',fontsize=9)
    savefig('problem')
def graphical(mainrows):
    fig=plt.figure(figsize=(8,3.2));left=fig.add_axes([.025,.16,.51,.69]);left.axis('off');left.set(xlim=(0,1),ylim=(0,1))
    left.text(.5,1.08,'Sparse Nye + mechanical observations',ha='center',fontsize=10)
    for y,t in [(.78,'Neural plastic potential'),(.43,'AD + inc–Nye + elastic projections'),(.08,'Defect-stress reconstruction')]:
        left.add_patch(FancyBboxPatch((.04,y),.92,.18,boxstyle='round,pad=.01',fc='#edf3f8',ec='#34495e'));left.text(.5,y+.09,t,ha='center',va='center',fontsize=9)
    for a,b in [(.77,.63),(.42,.28)]:left.add_patch(FancyArrowPatch((.5,a),(.5,b),arrowstyle='->',mutation_scale=12))
    ax=fig.add_axes([.65,.23,.32,.60]);x=np.arange(3)
    for meth,dx,col in [('PINN',-.08,'#1c658c'),('SF128',.08,'#bc6037')]:
        ss=[est(mainrows,case=c,count=45,nye=True,order=6,method=meth,variant='full') for c in CASES];errbar(ax,x+dx,ss,fmt='o',color=col,label=meth)
    ax.set(xticks=x,xticklabels=['Smooth','Local','Cusp'],ylabel='Relative stress error',title='45 mechanics + 24 Nye',ylim=(0,None));ax.legend(fontsize=7)
    fig.text(.5,.045,'Fixed synthetic fields; five paired seeds; median and nominal 95% bootstrap interval',ha='center',fontsize=8)
    fig.savefig(HERE/'graphical_abstract.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(HERE/'graphical_abstract.png',dpi=300);plt.close(fig)
def main():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);plt.rcParams.update({'font.size':9,'font.family':'Arial','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    rows=json.loads((HERE/'response/endpoints.json').read_text());mainrows=[r for r in rows if r['folder'] in ['fits','quadrature_fits']];groups=defaultdict(list)
    for r in mainrows:groups[tuple(r[k] for k in ['case','count','nye','order','method','variant'])].append(r)
    summaries=[]
    for key,rs in groups.items():
        rs=sorted(rs,key=lambda r:r['seed']);assert [r['seed'] for r in rs]==SEEDS
        summaries.append(dict(zip(['case','count','nye','order','method','variant'],key),**stat([r['stress_error'] for r in rs]),eta_median=float(np.median([r['eta_error'] for r in rs]))))
    (OUT/'summaries.json').write_text(json.dumps(summaries,indent=2));writecsv('summaries.csv',summaries);writecsv('all_endpoints.csv',rows)
    paired=[]
    def pair(a,b,kind,**meta):
        assert [r['seed'] for r in a]==[r['seed'] for r in b]==SEEDS
        delta=np.array([r['stress_error'] for r in a])-np.array([r['stress_error'] for r in b]);paired.append(dict(kind=kind,**meta,**stat(delta),a_better=int((delta<0).sum()),ties=int((delta==0).sum())))
    for c in CASES:
      for m in COUNTS:
        for method in METHODS:
            kw=dict(case=c,count=m,order=6,method=method,variant='full');pair(filterrows(mainrows,**kw,nye=True),filterrows(mainrows,**kw,nye=False),'Nye minus no Nye',case=c,count=m,method=method)
        for ny in [False,True]:
          for meth in METHODS[1:]:
            kw=dict(case=c,count=m,nye=ny,order=6,variant='full');pair(filterrows(mainrows,**kw,method='PINN'),filterrows(mainrows,**kw,method=meth),'PINN minus baseline',case=c,count=m,nye=ny,baseline=meth)
      for m in [10,45]:
        for meth in METHODS:
            kw=dict(case=c,count=m,nye=True,method=meth,variant='full');pair(filterrows(mainrows,**kw,order=10),filterrows(mainrows,**kw,order=6),'order10 minus order6',case=c,count=m,method=meth)
      for order in [6,10]:
        for v in ['sign_flip','scale_half','scale_double']:
            kw=dict(case=c,count=10,nye=True,method='PINN',order=order);pair(filterrows(mainrows,**kw,variant=v),filterrows(mainrows,**kw,variant='full'),'perturbed minus correct',case=c,order=order,variant=v)
      for m in [10,45]:
        for meth in METHODS:
            kw=dict(case=c,count=m,nye=True,order=6,method=meth);pair(filterrows(mainrows,**kw,variant='quad24'),filterrows(mainrows,**kw,variant='full'),'source_q24 minus q12',case=c,count=m,method=meth)
      for v in ['sign_flip','scale_half','scale_double']:
        kw=dict(case=c,count=10,nye=True,order=6,method='PINN');pair(filterrows(mainrows,**kw,variant='quad24_'+v),filterrows(mainrows,**kw,variant='quad24'),'perturbed minus correct q24',case=c,variant=v)
    # Ensemble groups use all members at a common highest available response order.
    ensembles=[];eg=defaultdict(list)
    for r in rows:
        if r['kind']=='ensemble':eg[(r['case'],r['seed'],r['design'])].append(r)
    for (case,seed,design),rs in eg.items():
        assert len(rs)==5;rs=sorted(rs,key=lambda r:r['member']);arrays=[np.load(HERE/'response'/str(r['evaluation_order'])/(r['key']+'.npz')) for r in rs]
        values=np.stack([a['stress'] for a in arrays]);best=int(np.argmax([r['evaluation_order'] for r in rs]));truth=arrays[best]['truth'];mean=values.mean(0);sd=values.std(0,ddof=1)
        # Each member individually meets the reported response tolerance or is flagged.
        coverage={str(p):float(np.mean(abs(mean-truth)<=norm.ppf((1+p)/2)*sd)) for p in [.5,.8,.9,.95]}
        r=dict(case=case,seed=seed,design=design,stress_error=metric(mean,truth,[1,1,2]),coverage=coverage,width95=float(np.mean(2*norm.ppf(.975)*sd)),seconds=sum(r['seconds'] for r in rs),response_orders=[r['evaluation_order'] for r in rs],max_response_change=max(r['response_change'] for r in rs))
        ensembles.append(r);pi=OUT/'prediction_intervals';pi.mkdir(exist_ok=True);np.savez_compressed(pi/f'{case}_{seed}_{design}.npz',mean=mean,sd=sd,truth=truth,members=values)
    for c in ['localized','nonsmooth']:
      for other in ['linear32','linear128','random','initial']:
        pair(filterrows(ensembles,case=c,design='ensemble'),filterrows(ensembles,case=c,design=other),'ensemble design minus comparator',case=c,comparator=other)
    (OUT/'ensembles.json').write_text(json.dumps(ensembles,indent=2));writecsv('ensemble_summary.csv',ensembles);(OUT/'paired.json').write_text(json.dumps(paired,indent=2));writecsv('paired.csv',paired)
    costs=[]
    for order in [6,10]:
      for method in METHODS:
        rr=[r for r in mainrows if r['order']==order and r['method']==method and r['variant']=='full' and r['count']>=10 and r['case'] in CASES]
        costs.append(dict(order=order,method=method,n=len(rr),seconds_median=float(np.median([r['seconds'] for r in rr])),seconds_sum=sum(r['seconds'] for r in rr),nonfinite=sum(r['failed'] for r in rr),poor_fit=sum(r['poor_data_fit'] for r in rr),error_gt1=sum(r['stress_error']>1 for r in rr),grid_boundary=sum(r['selected_lambda'] in [1e-6,1e4] for r in rr)))
    writecsv('cost_failure.csv',costs);(OUT/'cost_failure.json').write_text(json.dumps(costs,indent=2))
    schematic();graphical(mainrows)
    fig,axes=plt.subplots(1,3,figsize=(10.7,3.3),sharex=True)
    for ax,c in zip(axes,CASES):
        for meth,col in [('PINN','#1c658c'),('SF128','#bc6037')]:
          for ny,ls in [(True,'-'),(False,'--')]:
            ss=[est(mainrows,case=c,count=m,nye=ny,order=6,method=meth,variant='full') for m in COUNTS];errbar(ax,np.array(COUNTS)+(0.22 if meth=='SF128' else -.22),ss,color=col,ls=ls,marker='o' if ny else 's',ms=3,label=meth+(' + Nye' if ny else ' mechanics'))
        ax.set(title=LABELS[c],xlabel='Mechanical scalars',xticks=COUNTS,ylim=(0,None));ax.grid(alpha=.2)
    axes[0].set_ylabel('Relative defect-stress error');axes[-1].legend(fontsize=7);fig.tight_layout();savefig('nye_increment')
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.3));vs=['full','no_CRE','no_coupling','wide','sine']
    for ax,c in zip(axes,CASES):
        ss=[est(mainrows,case=c,count=10,nye=True,order=6,method='PINN',variant=v) for v in vs];errbar(ax,range(5),ss,fmt='o');ax.set(xticks=range(5),xticklabels=['Full','No CRE','Nye off','Wide','Sine'],title=LABELS[c],ylim=(0,None));ax.tick_params(axis='x',rotation=30)
    axes[0].set_ylabel('Stress error');fig.tight_layout();savefig('ablations')
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.3));vs=['full','sign_flip','scale_half','scale_double']
    for ax,c in zip(axes,CASES):
      for o,dx in [(6,-.08),(10,.08)]:
        ss=[est(mainrows,case=c,count=10,nye=True,order=o,method='PINN',variant=v) for v in vs];errbar(ax,np.arange(4)+dx,ss,fmt='o-',label=f'Training order {o}')
      ax.set(xticks=range(4),xticklabels=['Correct','Sign flip','Scale 0.5','Scale 2'],title=LABELS[c],ylim=(0,None));ax.tick_params(axis='x',rotation=25)
    axes[0].set_ylabel('Stress error');axes[-1].legend(fontsize=7);fig.tight_layout();savefig('kinematics')
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.5))
    for c in ['localized','nonsmooth']:
      es=filterrows(ensembles,case=c,design='initial');ps=[.5,.8,.9,.95];ss=[stat([r['coverage'][str(p)] for r in es]) for p in ps];errbar(axes[0],ps,ss,marker='o',label=LABELS[c])
    axes[0].plot([.45,1],[.45,1],':',color='gray');axes[0].set(xlabel='Nominal coverage',ylabel='Observed component coverage',xlim=(.45,1),ylim=(0,1));axes[0].legend(fontsize=7)
    ds=['initial','ensemble','linear32','linear128','random']
    for ax,c in zip(axes[1:],['localized','nonsmooth']):
        ss=[stat([r['stress_error'] for r in filterrows(ensembles,case=c,design=d)]) for d in ds];errbar(ax,range(5),ss,fmt='o');ax.set(xticks=range(5),xticklabels=['Initial','Ensemble','Linear32','Linear128','Random'],title=LABELS[c],ylabel='Ensemble-mean stress error',ylim=(0,None));ax.tick_params(axis='x',rotation=35)
    fig.tight_layout();savefig('uncertainty_design')
    fig,axes=plt.subplots(2,3,figsize=(10.5,5.3));points=grid(17,.37);sl=np.arange(8*17,9*17)
    for i,c in enumerate(['localized','nonsmooth']):
        a=np.load(OUT/'prediction_intervals'/f'{c}_17_initial.npz')
        for j in range(3):
            ax=axes[i,j];mu=a['mean'][sl,j];sd=a['sd'][sl,j];x=points[sl,0]
            ax.fill_between(x,mu-norm.ppf(.975)*sd,mu+norm.ppf(.975)*sd,color='#8cbad2',alpha=.55,label='Nominal 95% spread');ax.plot(x,mu,color='#1c658c',label='Ensemble mean');ax.plot(x,a['truth'][sl,j],color='black',ls='--',label='Reference')
            ax.set(title=LABELS[c]+' '+[r'$\sigma_{xx}$',r'$\sigma_{yy}$',r'$\sigma_{xy}$'][j],xlabel='x',ylabel='Defect stress')
    axes[0,-1].legend(fontsize=7);fig.tight_layout();savefig('stress_intervals')
    nr=json.loads((HERE/'validation/nullspace.json').read_text());fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,dim in zip(axes,[32,128]):
      for target,col in [('eta','#bc6037'),('stress','#1c658c')]:
       for ny,ls in [(True,'-'),(False,'--')]:
        ss=[]
        for t in PROTOCOL['svd_cutoffs']:
            rr=[r for r in nr if r['dimension']==dim and r['count']==45 and r['nye']==ny and r['cutoff']==t];ss.append(stat([r[target+'_null_energy'] for r in rr]))
        errbar(ax,PROTOCOL['svd_cutoffs'],ss,color=col,ls=ls,marker='o',ms=3,label=target+(' + Nye' if ny else ' mechanics'))
      ax.set(xscale='log',xlabel='Relative SVD cutoff',ylabel='Target energy in numerical null space',title=f'{dim} source coordinates',ylim=(0,1))
    axes[-1].legend(fontsize=7);fig.tight_layout();savefig('nullspace')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(status='complete',fit_endpoints=len(mainrows),ensemble_groups=len(ensembles),paired_contrasts=len(paired))))
if __name__=='__main__':main()
