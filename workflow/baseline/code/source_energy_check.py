"""Quadrature sensitivity of the shared discrete source regularizer."""
from benchmark import *
from response import load_rows
def main():
    rows=[];rules={n:quadrature(n) for n in [12,24,48]}
    for r in load_rows():
        if r['method']!='PINN':continue
        model=Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'));model.load_state_dict(torch.load(HERE/r['folder']/(r['key']+'.pt'),weights_only=True));energies={}
        for n,(pt,w) in rules.items():
            a=fields(model,pt)[1].detach().numpy();energies[n]=float(.5*np.sum(w*np.sum(a*a,axis=1)))
        diff=abs(energies[12]-energies[48])/energies[48] if energies[48]>1e-25 else 0.
        rq=r.get('reg_q',12);fitdiff=abs(energies[rq]-energies[48])/energies[48] if energies[48]>1e-25 else 0.
        rows.append(dict(key=r['key'],case=r['case'],seed=r['seed'],kind=r['kind'],variant=r['variant'],count=r['count'],nye=r['nye'],order=r['order'],reg_q=rq,energy=energies,relative_12_48=diff,relative_fitting_48=fitdiff))
    (HERE/'validation/source_energy_quadrature.json').write_text(json.dumps(dict(rows=rows,max_relative_change=max(r['relative_12_48'] for r in rows),above_one_percent=sum(r['relative_12_48']>.01 for r in rows)),indent=2));print('Source quadrature checked:',len(rows))
if __name__=='__main__':main()
