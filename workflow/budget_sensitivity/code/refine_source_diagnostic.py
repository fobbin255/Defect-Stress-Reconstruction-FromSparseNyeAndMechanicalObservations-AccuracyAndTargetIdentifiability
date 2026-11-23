"""Read-only source-integral checks for models sensitive to coarse quadrature."""
from training import *

def main():
    records=[]
    for path in sorted((ROOT/'results').rglob('source_quadrature.json')):
        q=json.loads(path.read_text());out=path.parent
        if q['budget']!='B3' or '__init' in out.name or q['relative_12_48']<=.1:continue
        target=out/'source_quadrature_refined.json'
        if target.exists():records.append(json.loads(target.read_text()));continue
        r=json.loads((out/'fit.json').read_text());model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'))
        model.load_state_dict(torch.load(out/'model.pt',weights_only=True));energies=q['energies'].copy()
        for n in [96,192]:
            pt,w=b.quadrature(n);alpha=b.fields(model,pt)[1].detach().numpy();energies[str(n)]=float(.5*np.sum(w*np.sum(alpha*alpha,axis=1)))
        result=dict(key=r['key'],budget=r['budget'],energies=energies,relative_96_192=abs(energies['96']-energies['192'])/energies['192'] if energies['192'] else None,source=str(target.relative_to(ROOT)),note='Diagnostic only; original fitting rule and response metric are unchanged.')
        target.write_text(json.dumps(result,indent=2),encoding='utf8');records.append(result);print(r['key'],energies,flush=True)
    (ROOT/'analysis/source_quadrature_refined.json').write_text(json.dumps(records,indent=2),encoding='utf8')

if __name__=='__main__':main()
