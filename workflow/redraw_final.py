"""Final redraws from the five paired endpoint records in each setting."""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "baseline"
CASES = ["smooth", "localized", "nonsmooth"]
LABELS = dict(smooth="Smooth", localized="Localized", nonsmooth="Reduced smoothness",
              nonsmooth_left="Shift A", nonsmooth_right="Shift B")
METHODS = ["PINN","SF32","TE32","TA32","SF128","TE128","TA128"]
RESAMPLES = np.array(list(itertools.product(range(5), repeat=5)))

def stats(rows, case, method, count, order):
    group = sorted((r for r in rows if r["case"]==case and r["count"]==count and r["order"]==order
                    and r["method"]==method and r["nye"] and r["variant"]=="full"),key=lambda r:r["seed"])
    assert [r["seed"] for r in group] == [17,29,43,59,71]
    x=np.array([r["stress_error"] for r in group])
    lo,hi=np.quantile(np.median(x[RESAMPLES],axis=1),[.025,.975])
    return dict(case=case,method=method,count=count,order=order,median=float(np.median(x)),
                low=float(lo),high=float(hi),values=x.tolist())

def errorbar(ax, x, records, **options):
    y=np.array([r["median"] for r in records])
    bar=np.array([[r["median"]-r["low"] for r in records],[r["high"]-r["median"] for r in records]])
    ax.errorbar(x,y,yerr=bar,capsize=2,**options)

def save(fig,name):
    fig.tight_layout()
    fig.savefig(ROOT/"paper/figures"/(name+".pdf"),bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

def main():
    rows=[r for r in json.loads((ROOT/"response/endpoints.json").read_bytes()) if r["folder"]=="fits"]
    plt.rcParams.update({"font.size":9,"font.family":"Arial","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.6))
    series=[]
    for case,color in zip(CASES,["#1c658c","#bc6037","#607344"]):
        for method,marker in [("PINN","o"),("SF128","s")]:
            for count,ax in zip([10,45],axes):
                values=[stats(rows,case,method,count,order) for order in [6,10]]
                series.extend(values)
                errorbar(ax,np.array([6,10])+(.06 if method=="SF128" else -.06),values,color=color,
                         marker=marker,ls="-" if method=="PINN" else "--",label=f"{LABELS[case]} {method}")
                ax.set(title=f"m={count}",xticks=[6,10],xlabel="Training order")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0,.55)
    for record in series:
        lo,hi=axes[int(record["count"]==45)].get_ylim()
        assert lo <= record["low"] <= record["median"] <= record["high"] <= hi
        record["ylim"]=[float(lo),float(hi)]
    axes[0].set_ylabel("Stress error")
    axes[-1].legend(fontsize=6)
    save(fig,"training_order")
    (ROOT/"analysis/figure7.json").write_text(json.dumps(series,indent=2),encoding="utf8")
    fig,axes=plt.subplots(3,2,figsize=(10,9))
    for i,case in enumerate(CASES):
        for j,count in enumerate([10,45]):
            ax=axes[i,j]
            values=[stats(rows,case,method,count,6) for method in METHODS]
            errorbar(ax,np.arange(7),values,fmt="o",color="#1c658c")
            ax.set(xticks=range(7),xticklabels=METHODS,title=f"{LABELS[case]}, m={count}",ylabel="Stress error",ylim=(0,None))
            ax.tick_params(axis="x",rotation=25)
    save(fig,"capacity")
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.5))
    for count,ax in zip([10,45],axes):
        for i,case in enumerate(["nonsmooth","nonsmooth_left","nonsmooth_right"]):
            values=[stats(rows,case,method,count,6) for method in METHODS]
            errorbar(ax,np.arange(7)+(i-1)*.13,values,fmt="o",label=LABELS[case])
        ax.set(xticks=range(7),xticklabels=METHODS,title=f"Reduced-smoothness locations, m={count}",ylabel="Stress error",ylim=(0,None))
        ax.tick_params(axis="x",rotation=25)
    axes[-1].legend(fontsize=7)
    save(fig,"shifted_sources")

if __name__=="__main__":
    main()

