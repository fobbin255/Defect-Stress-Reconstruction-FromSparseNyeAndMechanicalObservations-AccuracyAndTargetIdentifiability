"""Saved-result diagnostics; case selection is illustrative and follows evaluation."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent.parent
FIG=P/'paper/figures'
LABEL={'smooth':'Smooth','localized':'Localized','nonsmooth':'Reduced smoothness'}
W=np.array([1.,1.,2.])
def norm(x):return np.sqrt(np.sum(x*x*W,axis=-1))
def load(r):return np.load(P/'response'/str(r['evaluation_order'])/(r['key']+'.npz'))
def save(name):
    pdf_dpi = 600 if name in ('reconstruction_cases_lower', 'reconstruction_cases_higher') else None
    plt.savefig(FIG/(name+'.pdf'), dpi=pdf_dpi, metadata={'CreationDate':None,'ModDate':None})
    plt.savefig(FIG/(name+'.png'), dpi=180)
    plt.close()
def main():
    FIG.mkdir(parents=True,exist_ok=True)
    endpoints=json.loads((P/'response/endpoints.json').read_text())
    rows=[r for r in endpoints if r['folder']=='fits' and r['method']=='PINN' and r['variant']=='full' and r['order']==6 and r['case'] in LABEL and r['count'] in [5,10,20,45]]
    assert len(rows)==120
    for r in rows:
        d=load(r);error=np.linalg.norm((d['stress']-d['truth'])*np.sqrt(W))/np.linalg.norm(d['truth']*np.sqrt(W))
        assert abs(error-r['stress_error'])<1e-12
        r['selection_validation_mse']=min(r['scores']) if r['scores'] else None
    rankings=[];chosen=[]
    for i,c in enumerate(LABEL,1):
        group=sorted([r for r in rows if r['case']==c and r['count']==45 and r['nye']],key=lambda r:(r['stress_error'],r['seed']))
        assert len(group)==5
        rankings.extend(dict(case=c,count=45,rank=j+1,seed=r['seed'],key=r['key'],stress_error=r['stress_error'],evaluation_order=r['evaluation_order']) for j,r in enumerate(group))
        chosen.extend([dict(group[0],case_label=f'L{i}',role='lower error'),dict(group[-1],case_label=f'H{i}',role='higher error')])
    group=sorted([r for r in rows if r['case']=='nonsmooth' and r['count']==5 and r['nye']],key=lambda r:(r['stress_error'],r['seed']))
    rankings.extend(dict(case='nonsmooth',count=5,rank=j+1,seed=r['seed'],key=r['key'],stress_error=r['stress_error'],evaluation_order=r['evaluation_order']) for j,r in enumerate(group))
    chosen.append(dict(group[-1],case_label='B5',role='higher error at m=5'))
    chosen=sorted(chosen,key=lambda r:({'L':0,'H':1,'B':2}[r['case_label'][0]],r['case_label']))
    a=(np.arange(17)+.37)/17;X,Y=np.meshgrid(a,a-.5)
    for output_name,subset in [('reconstruction_cases',chosen),('reconstruction_cases_lower',chosen[:3]),('reconstruction_cases_higher',chosen[3:])]:
        fig,axes=plt.subplots(len(subset),4,figsize=(8.7,1.65*len(subset)),layout='constrained')
        for i,r in enumerate(subset):
            d=load(r);old=np.load(P/'fits'/(r['key']+'.npz'));truth=norm(d['truth']).reshape(17,17);pred=norm(d['stress']).reshape(17,17)
            error=norm(d['stress']-d['truth']).reshape(17,17);eta=np.abs(old['eta']-old['truth_eta']).reshape(17,17)
            vmax=max(truth.max(),pred.max());panels=[(truth,'Reference stress\nmagnitude','viridis',vmax),(pred,'Predicted stress\nmagnitude','viridis',vmax),(error,'Stress tensor\nerror norm','magma',error.max()),(eta,'Absolute incompatibility\nerror','magma',eta.max())]
            for j,(z,title,cmap,mx) in enumerate(panels):
                ax=axes[i,j];im=ax.pcolormesh(X,Y,z,shading='auto',cmap=cmap,vmin=0,vmax=max(mx,1e-12));ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
                if i==0:ax.set_title(title,fontsize=9)
                if j==0:ax.set_ylabel(f"{r['case_label']} {LABEL[r['case']]}\nseed {r['seed']}, m={r['count']}\nrelative error {r['stress_error']:.3f}",fontsize=9)
                fig.colorbar(im,ax=ax,fraction=.046,pad=.02).ax.tick_params(labelsize=7)
        save(output_name)
    fig,axes=plt.subplots(2,2,figsize=(10.4,7.8),layout='constrained')
    colors={'smooth':'#2878a5','localized':'#bf5938','nonsmooth':'#428351'}
    for r in rows:
        for ax in [axes[0,0],axes[0,1] if r['count']==5 else axes[1,0]]:
            ax.scatter(max(r['train_loss'],1e-16),r['stress_error'],marker='o' if r['nye'] else '^',facecolors=colors[r['case']] if r['nye'] else 'none',edgecolors=colors[r['case']],s=29,alpha=.8)
        if r['selection_validation_mse'] is not None:
            axes[1,1].scatter(max(r['selection_validation_mse'],1e-16),r['stress_error'],marker='o' if r['nye'] else '^',facecolors=colors[r['case']] if r['nye'] else 'none',edgecolors=colors[r['case']],s=29,alpha=.8)
    r=next(r for r in chosen if r['case_label']=='B5')
    axes[0,0].annotate('B5',(r['train_loss'],r['stress_error']),xytext=(-24,16),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.6))
    titles=['All primary fits (120)','Fixed regularization: m=5 (30)','Spatial selection: m=10,20,45 (90)','Selected candidate validation score (90)']
    for i,ax in enumerate(axes.ravel()):
        ax.set_xscale('log');ax.set_ylabel('Refined relative field stress error');ax.set_title(titles[i],fontsize=10)
        ax.set_ylim(0,max(r['stress_error'] for r in rows)*1.08)
        ax.set_xlabel('All-acquired-data MSE after refit' if i<3 else 'Pre-refit held-out MSE of selected candidate')
        if i<3:ax.axvline(.1,color='.55',ls='--',lw=.8)
    handles=[Line2D([],[],color=v,marker='s',ls='',label=LABEL[c]) for c,v in colors.items()]+[Line2D([],[],color='black',marker='o',ls='',label='With Nye'),Line2D([],[],color='black',marker='^',markerfacecolor='none',ls='',label='Mechanics only')]
    fig.legend(handles=handles,fontsize=8,loc='outside upper center',ncol=5,frameon=False);save('fit_vs_field_error')
    fields=['case_label','role','case','seed','count','nye','key','evaluation_order','stress_error','eta_error','train_loss','selection','selected_lambda','selection_validation_mse']
    data=[{k:r.get(k) for k in fields} for r in chosen]
    (FIG/'reconstruction_cases_manifest.json').write_text(json.dumps(dict(selection_rule='Within each source at m=45 with Nye, choose minimum and maximum final refined stress error; also choose maximum at nonsmooth m=5. Ties use ascending seed. Selection is illustrative after evaluation and does not enter fitting or headline statistics.',cases=data,all_rankings=rankings),indent=2))
    with (P/'analysis/reconstruction_case_rankings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rankings[0]));w.writeheader();w.writerows(rankings)
    diagnostic=[{k:r.get(k) for k in ['case','seed','count','nye','key','evaluation_order','stress_error','train_loss','selection','selection_validation_mse']} for r in rows]
    (P/'analysis/fit_field_diagnostics.json').write_text(json.dumps(diagnostic,indent=2))
    (FIG/'fit_vs_field_error_manifest.json').write_text(json.dumps(dict(n_points=len(rows),fixed_count=30,heldout_count=90,stress_source='final response endpoints',poor_data_fit_count=sum(r['poor_data_fit'] for r in rows),note='Validation score belongs to selected pre-refit candidate, not the final all-data fit.'),indent=2))
    print(json.dumps(dict(cases=data,points=len(rows)),indent=2))
if __name__=='__main__':main()
