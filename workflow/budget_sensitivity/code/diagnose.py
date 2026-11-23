"""Spatial and local-linear identifiability diagnostics of saved hard cases."""
from training import *
from artifacts import primary_paths,effective_path

def jacobian_rows(outputs,params,chunk=24):
    outputs=outputs.ravel();result=[]
    for start in range(0,len(outputs),chunk):
        end=min(len(outputs),start+chunk)
        eye=torch.eye(end-start,dtype=outputs.dtype)
        grads=torch.autograd.grad(outputs[start:end],params,grad_outputs=eye,retain_graph=True,allow_unused=True,is_grads_batched=True)
        result.append(torch.cat([g.reshape(end-start,-1) if g is not None else torch.zeros((end-start,p.numel())) for p,g in zip(params,grads)],1).detach().numpy())
    return np.concatenate(result)

def local_null(out):
    dest=out/'local_identifiability.json'
    if dest.exists():return
    start=time.perf_counter();r=json.loads((out/'fit.json').read_text());model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'))
    model.load_state_dict(torch.load(out/'model.pt',weights_only=True));params=list(model.parameters())
    d=b.dataset(r['case'],r['seed']);s=b.build(r['order']);active=r['nye'] and r['variant']!='no_coupling'
    ids,y,tr,selection=b.observation(d,r['count'],active)
    p=r['coupling']*b.fields(model,s['sol'].qp,1).ravel();M=b.tensor(s['M'][ids]/d['scales'][ids,None])
    obs=torch.cat([b.fields(model,d['sp'])[1].ravel() if active else torch.empty(0),M@p])
    target=(b.tensor(s['sol'].stress(s['ev']))@p).reshape(-1,3)*b.tensor([1.,1.,2.]).sqrt()
    H=jacobian_rows(obs,params);T=jacobian_rows(target,params)
    _,sv,v=np.linalg.svd(H,full_matrices=True);records=[]
    for cutoff in [1e-4,1e-6,1e-8,1e-10,1e-12]:
        rank=int(np.sum(sv>sv[0]*cutoff));N=v[rank:].T
        energy=float(np.linalg.norm(T@N)**2/max(np.linalg.norm(T)**2,1e-300))
        records.append(dict(relative_cutoff=cutoff,rank=rank,nullity=H.shape[1]-rank,target_null_energy=energy))
    # A unit-coordinate null direction attaining largest target norm, with a
    # central finite-difference check against the nonlinear maps.
    rank=int(np.sum(sv>sv[0]*1e-10));N=v[rank:].T
    _,st,vt=np.linalg.svd(T@N,full_matrices=False);h=N@vt[0];eps=1e-5
    base=torch.nn.utils.parameters_to_vector(params).detach().clone();vals=[]
    for sign in [-1,1]:
        torch.nn.utils.vector_to_parameters(base+sign*eps*b.tensor(h),params)
        pv=r['coupling']*b.fields(model,s['sol'].qp,1).ravel()
        ob=torch.cat([b.fields(model,d['sp'])[1].ravel() if active else torch.empty(0),M@pv])
        tv=(b.tensor(s['sol'].stress(s['ev']))@pv).reshape(-1,3)*b.tensor([1.,1.,2.]).sqrt()
        vals.append((ob.detach().numpy(),tv.detach().numpy().ravel()))
    torch.nn.utils.vector_to_parameters(base,params)
    hd=(vals[1][0]-vals[0][0])/(2*eps);td=(vals[1][1]-vals[0][1])/(2*eps)
    result=dict(key=r['key'],budget=r['budget'],initialization_seed=r['initialization_seed'],observation_rows=H.shape[0],parameters=H.shape[1],target_rows=T.shape[0],singular_values=sv.tolist(),cutoffs=records,
        witness=dict(cutoff=1e-10,Hh_norm=float(np.linalg.norm(H@h)),Th_norm=float(np.linalg.norm(T@h)),finite_difference_epsilon=eps,finite_difference_Hh_norm=float(np.linalg.norm(hd)),finite_difference_Th_norm=float(np.linalg.norm(td)),H_fd_discrepancy=float(np.linalg.norm(hd-H@h)),T_fd_relative_discrepancy=float(np.linalg.norm(td-T@h)/max(np.linalg.norm(T@h),1e-300))),
        limitation='Local Jacobians in raw network-parameter Euclidean coordinates at the saved model; training-order target. Numerical cutoff evidence does not prove exact global non-identifiability or explain high observed-data residual.',seconds=time.perf_counter()-start)
    np.savez_compressed(out/'local_jacobians.npz',H=H,T=T,witness=h)
    dest.write_text(json.dumps(result,indent=2),encoding='utf8');print(r['key'],result['seconds'],flush=True)

def spatial(out):
    r=json.loads((out/'fit.json').read_text());a=np.load(out/'diagnostics.npz');centers=np.array([[.72,.22],[.27,-.18]])
    def rows(points,err):
        dist=np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=2).min(1);near=dist<=.2
        e=err**2 if err.ndim==1 else (err**2).sum(1)
        return dict(n=len(e),near_n=int(near.sum()),far_n=int((~near).sum()),near_mean_squared=float(e[near].mean()) if near.any() else None,far_mean_squared=float(e[~near].mean()) if (~near).any() else None,near_fraction_squared=float(e[near].sum()/e.sum()) if e.sum() else 0.,all_mean_squared=float(e.mean()),distance_to_nearest_source_center=dist.tolist())
    result=dict(key=r['key'],budget=r['budget'],initialization_seed=r['initialization_seed'],centers=centers.tolist(),near_radius=.2,mechanical=rows(a['mechanical_points'],a['mechanical_residual']),nye=rows(a['nye_points'],a['nye_residual']),nye_in_objective=bool(a['nye_active']),source='baseline/code/core.py:Truth(localized); center-distance descriptive diagnostic')
    (out/'spatial_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf8')

def source_quadrature(out):
    dest=out/'source_quadrature.json'
    if dest.exists():return
    r=json.loads((out/'fit.json').read_text());model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'))
    model.load_state_dict(torch.load(out/'model.pt',weights_only=True));energies={}
    for n in [12,24,48]:
        pt,w=b.quadrature(n);a=b.fields(model,pt)[1].detach().numpy();energies[str(n)]=float(.5*np.sum(w*np.sum(a*a,axis=1)))
    result=dict(key=r['key'],budget=r['budget'],initialization_seed=r['initialization_seed'],energies=energies,relative_12_48=abs(energies['12']-energies['48'])/energies['48'] if energies['48']>1e-25 else 0.,ratio_48_12=energies['48']/energies['12'] if energies['12']>1e-25 else None,interpretation='Read-only quadrature diagnostic copied from baseline/code/source_energy_check.py; the training penalty and data are unchanged.')
    dest.write_text(json.dumps(result,indent=2),encoding='utf8')

def dense_source(out):
    dest=out/'dense_source_summary.json'
    if dest.exists():return
    r=json.loads((out/'fit.json').read_text());model=b.Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'))
    model.load_state_dict(torch.load(out/'model.pt',weights_only=True));xy=b.grid(65);p,alpha=b.fields(model,xy);tp,ta=b.fields(b.Truth(r['case']),xy)
    a=alpha.detach().numpy();truth_a=ta.detach().numpy();density=.5*np.sum(a*a,axis=1);truth_density=.5*np.sum(truth_a*truth_a,axis=1)
    centers=np.array([[.72,.22],[.27,-.18]]);distance=np.linalg.norm(xy[:,None,:]-centers[None,:,:],axis=2).min(1);near=distance<=.2;peak=int(density.argmax())
    d=b.dataset(r['case'],r['seed']);q,w=b.quadrature(12)
    np.savez_compressed(out/'dense_source.npz',points=xy,alpha=a,truth_alpha=truth_a,plastic=p.detach().numpy(),truth_plastic=tp.detach().numpy(),source_energy_density=density,truth_energy_density=truth_density,training_quadrature_points=q,nye_points=d['sp'],source_centers=centers)
    result=dict(key=r['key'],budget=r['budget'],grid_size=65,predicted_midpoint_energy=float(density.mean()),truth_midpoint_energy=float(truth_density.mean()),near_source_radius=.2,predicted_near_source_energy_fraction=float(density[near].sum()/density.sum()) if density.sum() else None,truth_near_source_energy_fraction=float(truth_density[near].sum()/truth_density.sum()),peak_location=xy[peak].tolist(),peak_density=float(density[peak]),peak_distance_to_source_center=float(distance[peak]),peak_distance_to_training_quadrature=float(np.linalg.norm(q-xy[peak],axis=1).min()),peak_distance_to_nye_site=float(np.linalg.norm(d['sp']-xy[peak],axis=1).min()),alpha_relative_error=b.metric(a,truth_a),source=str((out/'dense_source.npz').relative_to(ROOT)),limitation='Diagnostic uniform grid, not a replacement of the baseline target metric or a continuous-integral convergence proof.')
    dest.write_text(json.dumps(result,indent=2),encoding='utf8')

def main():
    hard=set(CONFIG['poor_keys']+CONFIG['focus_keys'])
    paths=list(dict.fromkeys(primary_paths()+[effective_path(p) for p in primary_paths()]))
    for p in paths:
        source_quadrature(p.parent)
        if p.parent.name.split('__')[0] not in hard:continue
        spatial(p.parent)
        if '__init' not in p.parent.name:dense_source(p.parent)
        if p.parent.parent.name=='B3' and '__init' not in p.parent.name:local_null(p.parent)
    records=[]
    for p in sorted((ROOT/'results').rglob('spatial_diagnostics.json')):
        records.append(dict(json.loads(p.read_text()),source=str(p.relative_to(ROOT))))
    (ROOT/'analysis/spatial_diagnostics.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    records=[]
    for p in sorted((ROOT/'results').rglob('local_identifiability.json')):
        records.append(dict(json.loads(p.read_text()),source=str(p.relative_to(ROOT))))
    (ROOT/'analysis/local_identifiability.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    records=[dict(json.loads(p.read_text()),source=str(p.relative_to(ROOT))) for p in sorted((ROOT/'results').rglob('source_quadrature.json'))]
    (ROOT/'analysis/source_quadrature.json').write_text(json.dumps(records,indent=2),encoding='utf8')

if __name__=='__main__':main()
