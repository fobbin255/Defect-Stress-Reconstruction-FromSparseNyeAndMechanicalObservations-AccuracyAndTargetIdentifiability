"""Adaptive response-only refinement, independent of training-order controls."""
from benchmark import *
from scipy.linalg import svd
import gc

class StressSolver:
    def __init__(self,order,q):
        self.qp,w=quadrature(q);self.order=order;S,C=material_matrices(.3);A=stress_design(self.qp,order);L=np.linalg.cholesky(S).T
        dim=A.shape[-1];rows=(np.einsum('ab,nbk->nak',L,A)*np.sqrt(w)[:,None,None]).reshape(-1,dim);del A
        scale=np.linalg.norm(rows,axis=0)
        u,s,v=svd(rows/scale,full_matrices=False,check_finite=False,lapack_driver='gesdd');del rows;keep=s>s[0]*1e-12
        inv=((v[keep].T/s[keep])@u[:,keep].T)/scale[:,None]
        self.map=-np.einsum('knb,ba,n->kna',inv.reshape(dim,-1,3),L@C,np.sqrt(w)).reshape(dim,-1)
    def stress(self,x):return stress_design(x,self.order).reshape(-1,self.map.shape[0])@self.map

def source_transform(dim,reg_q=12):
    rp,rw=quadrature(reg_q);A=np.column_stack([fields(PolynomialPotential(j,3 if dim==32 else 7),rp)[1].detach().numpy().ravel() for j in range(dim)])
    w=np.repeat(rw/2,2);v,Q=eigh((A.T*w)@A);return Q@np.diag(1/np.sqrt(v))@Q.T

def load_rows():
    rr=[]
    for folder in ['fits','ensemble_fits','quadrature_fits']:
      for file in sorted((HERE/folder).glob('*.json')):
        if file.stem=='COMPLETE':continue
        r=json.loads(file.read_text());r.update(key=file.stem,folder=folder);rr.append(r)
    return rr

def operator(order,q):
    from types import SimpleNamespace
    cache=HERE/'operator_cache';cache.mkdir(exist_ok=True);file=cache/f'{order}.npz';info=cache/f'{order}.json'
    if file.exists() and info.exists():
        a=np.load(file);return SimpleNamespace(qp=a['qp']),a['M'],a['Ms'],json.loads(info.read_text())
    tic=time.perf_counter();sol=StressSolver(order,q);M=sol.stress(grid(17,.37));Ms=sol.stress(grid(3));cost=dict(order=order,q=q,seconds=time.perf_counter()-tic)
    np.savez_compressed(file,qp=sol.qp,M=M,Ms=Ms);info.write_text(json.dumps(cost,indent=2));return sol,M,Ms,cost

def main():
    assert (HERE/'fits/COMPLETE.json').exists() and (HERE/'designs/COMPLETE.json').exists() and (HERE/'quadrature_fits/COMPLETE.json').exists()
    out=HERE/'response';out.mkdir(exist_ok=True);ev=grid(17,.37);mp=grid(3);rows=load_rows();trans={(d,q):source_transform(d,q) for d in [32,128] for q in [12,24]};active=rows;records={};truth_history={};buildcost=[]
    for order,q in [(20,44),(28,64),(40,96),(56,128),(64,144)]:
        if not active:break
        od=out/str(order);od.mkdir(exist_ok=True);sol,M,Ms,cost=operator(order,q)
        buildcost.append(cost);print('operator',order,buildcost[-1]['seconds'],flush=True)
        truths={};mt={}
        for c in CASES+PROTOCOL['extra_sources']:
            p=fields(Truth(c),sol.qp,1).detach().numpy().ravel();truths[c]=(M@p).reshape(-1,3);mt[c]=(Ms@p).reshape(-1,3)
            ref=reference(c);r=dict(order=order,source=c,reference12_error=metric(ref['stress'],truths[c],[1,1,2]))
            if c in truth_history:r['successive_error']=metric(truth_history[c],truths[c],[1,1,2])
            truth_history[c]=truths[c];(od/(c+'_truth.json')).write_text(json.dumps(r,indent=2));np.savez_compressed(od/(c+'_truth.npz'),stress=truths[c],mechanics_stress=mt[c])
        ls={}
        for dim,rq in sorted({(int(r['method'][2:]),r.get('reg_q',12)) for r in active if r['method']!='PINN'}):
            P=np.column_stack([fields(PolynomialPotential(j,3 if dim==32 else 7),sol.qp,1).detach().numpy().ravel() for j in range(dim)])@trans[dim,rq]
            ls[dim,rq]=(M@P,Ms@P)
        pending=[]
        for r in active:
            k=r['key'];path=od/(k+'.npz');state=od/(k+'.json');base=HERE/r['folder']
            if path.exists() and state.exists():
                meta=json.loads(state.read_text());pred=np.load(path)['stress']
            else:
                if r['method']=='PINN':
                    model=Potential({'wide':'wide','sine':'sine'}.get(r['variant'],'tanh'));model.load_state_dict(torch.load(base/(k+'.pt'),weights_only=True));p=r['coupling']*fields(model,sol.qp,1).detach().numpy().ravel();pred=(M@p).reshape(-1,3);ps=(Ms@p).reshape(-1,3)
                else:
                    c=np.load(base/(k+'.npz'))['coefficients'];A,As=ls[int(r['method'][2:]),r.get('reg_q',12)];pred=(A@c).reshape(-1,3);ps=(As@c).reshape(-1,3)
                truth=truths[r['case']];meta=dict(**r,evaluation_order=order,stress_error=metric(pred,truth,[1,1,2]))
                if k in records:
                    old=records[k];oldpred=np.load(out/str(old['evaluation_order'])/(k+'.npz'))['stress']
                    # The denominator is the independently evaluated truth, including for the zero prediction.
                    meta['response_change']=float(np.linalg.norm((oldpred-pred)*np.sqrt([1,1,2]))/np.linalg.norm(truth*np.sqrt([1,1,2])))
                    meta['previous_order']=old['evaluation_order']
                d=dataset(r['case'],r['seed']);ids=np.array(r.get('ids',d['order'][:r['count']]),dtype=int);ids=ids[ids%5<3]
                obs=d['ym'][ids]/d['scales'][ids];fitted=ps[ids//5,ids%5]/d['scales'][ids]
                meta['high_order_stress_observation_rmse']=float(np.sqrt(np.mean((fitted-obs)**2))) if len(ids) else None
                saved=np.load(base/(k+'.npz'));b=build(r['order'])
                ptr=saved['p'] if r['method']=='PINN' else linear_space(r['order'],int(r['method'][2:]),r.get('reg_q',12))['P']@saved['coefficients']
                fitted_train=(b['M']@ptr)[ids]/d['scales'][ids]
                meta['training_order_stress_observation_rmse']=float(np.sqrt(np.mean((fitted_train-obs)**2))) if len(ids) else None
                meta['reference_stress_sensor_bias']=float(np.sqrt(np.mean(((mt[r['case']]-d['mech'].reshape(9,5)[:,:3])/SCALES[:3])**2)))
                np.savez_compressed(path,stress=pred,truth=truth);state.write_text(json.dumps(meta,indent=2))
            records[k]=meta
            if order==20 or meta['response_change']>=.01:pending.append(r)
        eg={(r['case'],r['seed'],r['design']) for r in pending if r['kind']=='ensemble'}
        keys={r['key'] for r in pending}
        pending += [r for r in active if r['kind']=='ensemble' and (r['case'],r['seed'],r['design']) in eg and r['key'] not in keys]
        print('evaluated',order,len(active),'next',len(pending),flush=True);active=pending
        del sol,M,Ms,ls;gc.collect()
    result=list(records.values());assert len(result)==len(rows)
    (out/'endpoints.json').write_text(json.dumps(result,indent=2));(out/'operator_cost.json').write_text(json.dumps(buildcost,indent=2))
    (out/'COMPLETE.json').write_text(json.dumps(dict(status='complete',endpoints=len(result),sensitive_endpoints=sum(r['response_change']>=.01 for r in result),max_change=max(r['response_change'] for r in result)),indent=2))
if __name__=='__main__':main()
