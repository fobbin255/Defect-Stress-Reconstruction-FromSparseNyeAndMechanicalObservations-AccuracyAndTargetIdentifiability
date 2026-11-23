"""Common-metric benchmark for paired mechanical and Nye observations."""
from core import *
from functools import lru_cache
PROTOCOL=json.loads((HERE/'protocol.json').read_text())
SCALES=np.array(PROTOCOL['mechanical_scales'])
def quadrature(n):
    a,w=np.polynomial.legendre.leggauss(n);x,y=np.meshgrid((a+1)/2,a/2)
    return np.c_[x.ravel(),y.ravel()],np.outer(w/2,w/2).ravel()
class PolynomialPotential(torch.nn.Module):
    def __init__(self,j,degree):super().__init__();self.j=j;self.degree=degree
    def forward(self,x):
        def leg(z,n):
            a=1+z*0;b=z
            if n==0:return a
            for k in range(1,n):a,b=b,((2*k+1)*z*b-k*a)/(k+1)
            return b
        c=self.j%2;i=(self.j//2)//(self.degree+1);j=(self.j//2)%(self.degree+1)
        v=bubble(x)[:,0]*leg(2*x[:,0]-1,i)*leg(2*x[:,1],j)
        return torch.stack([v if c==0 else v*0,v if c==1 else v*0],1)
@lru_cache(maxsize=2)
def build(order=6):
    sol=Solver(order,PROTOCOL['quadratures'][str(order)]);ev=grid(17,.37);mp=grid(3);sp=grid(7);rp,rw=quadrature(12)
    M=np.concatenate([sol.stress(mp).reshape(9,3,-1),sol.disp(mp).reshape(9,2,-1)],axis=1).reshape(45,-1)
    return dict(sol=sol,ev=ev,mp=mp,sp=sp,M=M,rp=rp,rw=rw,scales=SCALES)
@lru_cache(maxsize=4)
def linear_space(order,dim,reg_q=12):
    b=build(order);deg=3 if dim==32 else 7;models=[PolynomialPotential(j,deg) for j in range(dim)]
    rp,rw=quadrature(reg_q)
    A=np.column_stack([fields(m,rp)[1].detach().numpy().ravel() for m in models]);w=np.repeat(rw/2,2)
    val,Q=eigh((A.T*w)@A);assert val.min()>1e-14
    R=Q@np.diag(1/np.sqrt(val))@Q.T
    P=np.column_stack([fields(m,b['sol'].qp,1).detach().numpy().ravel() for m in models])@R
    AS=np.column_stack([fields(m,b['sp'])[1].detach().numpy().ravel() for m in models])@R
    E=np.column_stack([fields(m,b['ev'],3)[2].detach().numpy() for m in models])@R
    S=b['sol'].stress(b['ev'])@P;G=(S.T*np.tile([1,1,2],len(b['ev'])))@S/len(b['ev']);G/=np.trace(G)/dim
    F=b['sol'].gap@P/SCALES[0]
    return dict(P=P,A=AS,E=E,S=S,R=R,F=F,F2=F.T@F,priors={'SF':np.eye(dim),'TE':G+.001*np.eye(dim),'TA':np.linalg.inv(G+.01*np.eye(dim))},metric_error=float(np.max(np.abs((R.T@A.T*w)@A@R-np.eye(dim)))))
@lru_cache(maxsize=5)
def reference(case):
    b=build();s=Solver(12,28);m=Truth(case);p=fields(m,s.qp,1).detach().numpy().ravel()
    return dict(stress=(s.stress(b['ev'])@p).reshape(-1,3),mech=np.concatenate([(s.stress(b['mp'])@p).reshape(9,3),(s.disp(b['mp'])@p).reshape(9,2)],axis=1).ravel(),eta=fields(m,b['ev'],3)[2].detach().numpy())
def dataset(case,seed):
    b=build();rng=np.random.default_rng(seed);sites=rng.choice(49,12,replace=False);sp=b['sp'][sites];ref=reference(case)
    ya=fields(Truth(case),sp)[1].detach().numpy().ravel()+rng.normal(size=24)*.01
    scales=np.tile(SCALES,9);ym=ref['mech']+rng.normal(size=45)*.01*scales
    order=np.arange(9);rng.shuffle(order);order=(order[:,None]*5+np.arange(5)).ravel()
    return dict(case=case,seed=seed,sites=sites,sp=sp,ya=ya,ym=ym,order=order,scales=scales,**ref)
def observation(d,m,nye,ids=None):
    b=build();ids=np.array(d['order'][:m] if ids is None else ids,dtype=int)
    y=np.r_[d['ya'] if nye else [],d['ym'][ids]/d['scales'][ids]]
    # Fallback is shared by the two Nye branches at low mechanical counts.
    fixed=m<10
    if fixed:return ids,y,np.ones(len(y),bool),'fixed_0.01'
    sites=list(dict.fromkeys((ids//5).tolist()));assert len(sites)>=2
    held=sites[0];mt=(ids//5)!=held;at=np.arange(12)%3!=0
    for i,point in enumerate(d['sp']):
        for site in sites:
            if np.allclose(point,b['mp'][site],rtol=0,atol=1e-12):at[i]=site!=held
    tr=np.r_[np.repeat(at,2) if nye else np.array([],bool),mt]
    assert tr.any() and (~tr).any()
    return ids,y,tr,'spatial_holdout'
def metric(p,t,w=1):return float(np.linalg.norm((p-t)*np.sqrt(w))/np.linalg.norm(t*np.sqrt(w)))
def linear(d,m,nye,method,dim,order=6,ids=None,reg_q=12):
    b=build(order);g=linear_space(order,dim,reg_q);ids,y,tr,selection=observation(d,m,nye,ids);ar=(d['sites'][:,None]*2+np.arange(2)).ravel()
    H=np.r_[g['A'][ar] if nye else np.empty((0,dim)),(b['M']@g['P'])[ids]/d['scales'][ids,None]]
    tic=time.perf_counter();lams=[.01] if selection=='fixed_0.01' else LAM
    def solve(lam,mask):
        if not mask.any():return np.zeros(dim)
        h=H[mask];return np.linalg.solve(h.T@h/len(h)+lam*g['priors'][method]+.01*g['F2'],h.T@y[mask]/len(h))
    scores=[float(np.mean((H[~tr]@solve(lam,tr)-y[~tr])**2)) for lam in lams] if selection=='spatial_holdout' else []
    chosen=lams[int(np.argmin(scores))] if scores else .01;c=solve(chosen,np.ones(len(y),bool));stress=(g['S']@c).reshape(-1,3)
    return dict(coefficients=c,stress=stress,eta=g['E']@c,seconds=time.perf_counter()-tic,selected_lambda=chosen,scores=scores,selection=selection,train_count=int(tr.sum()),validation_count=int((~tr).sum()),train_loss=float(np.mean((H@c-y)**2)) if len(y) else 0.,failed=False,closure_calls=0,metric_error=g['metric_error'])
def neural(d,m,nye,seed,order=6,variant='full',coupling=1.,ids=None,steps=300,reg_q=12):
    b=build(order);active_nye=nye and variant!='no_coupling';ids,y,tr,selection=observation(d,m,active_nye,ids)
    rp,rweights=quadrature(reg_q);M=tensor(b['M'][ids]/d['scales'][ids,None]);G=tensor(b['sol'].gap);q=b['sol'].qp;rw=tensor(rweights);target=tensor(y);calls=0;tic=time.perf_counter()
    arch={'wide':'wide','sine':'sine'}.get(variant,'tanh')
    def fit(lam,mask,nsteps):
        nonlocal calls
        torch.manual_seed(seed);model=Potential(arch);opt=torch.optim.Adam(model.parameters(),lr=.006);mask=torch.as_tensor(mask);history=[]
        def loss():
            nonlocal calls
            calls+=1
            if order==6 and reg_q==12:p,a=fields(model,q);reg=.5*(a.square().sum(1)*rw).sum()
            else:p=fields(model,q,1);a=fields(model,rp)[1];reg=.5*(a.square().sum(1)*rw).sum()
            p=coupling*p.ravel();alpha=fields(model,d['sp'])[1].ravel() if active_nye else torch.empty(0)
            pred=torch.cat([alpha,M@p]);data=(pred[mask]-target[mask]).square().mean() if mask.any() else p.sum()*0
            phys=(G@p).square().sum()/SCALES[0]**2 if variant!='no_CRE' else p.sum()*0
            return data+lam*reg+.01*phys,data
        if not len(y):
            for t in model.parameters():t.data.zero_()
            return model,[],0.
        for i in range(nsteps):
            opt.zero_grad();v,dt=loss()
            if not torch.isfinite(v):return model,history,float('nan')
            v.backward();opt.step()
            if i%50==0:history.append(float(v.detach()))
        opt=torch.optim.LBFGS(model.parameters(),max_iter=25,line_search_fn='strong_wolfe')
        def closure():opt.zero_grad();v,_=loss();v.backward();return v
        opt.step(closure);return model,history,float(loss()[1].detach())
    lams=[.01] if selection=='fixed_0.01' else LAM;scores=[]
    if selection=='spatial_holdout':
        for lam in lams:
            model,_,_=fit(lam,tr,steps//2);p=coupling*fields(model,q,1).ravel();pred=torch.cat([fields(model,d['sp'])[1].ravel() if active_nye else torch.empty(0),M@p]);scores.append(float((pred[~tr]-target[~tr]).square().mean().detach()))
    chosen=lams[int(np.nanargmin(scores))] if scores and np.isfinite(scores).any() else .01
    model,history,loss=fit(chosen,np.ones(len(y),bool),steps);p=coupling*fields(model,q,1).detach().numpy().ravel();_,_,eta=fields(model,b['ev'],3)
    return dict(model=model,stress=(b['sol'].stress(b['ev'])@p).reshape(-1,3),eta=eta.detach().numpy(),p=p,seconds=time.perf_counter()-tic,selected_lambda=chosen,scores=scores,selection=selection,train_count=int(tr.sum()),validation_count=int((~tr).sum()),train_loss=loss,failed=not np.isfinite(loss),closure_calls=calls,history=history)
def key(job):return '_'.join(str(job[x]) for x in ['case','seed','count','nye','order','method','variant'])
def save(out,k,r,d,meta):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    array_keys=['stress','eta','coefficients','p'];arrays={x:r[x] for x in array_keys if x in r}
    np.savez_compressed(out/(k+'.npz'),**arrays,truth_stress=d['stress'],truth_eta=d['eta'])
    if 'model' in r:torch.save(r['model'].state_dict(),out/(k+'.pt'))
    row={**meta,**{x:v for x,v in r.items() if x not in array_keys+['model']},'stress_error_train_operator':metric(r['stress'],d['stress'],[1,1,2]),'eta_error':metric(r['eta'],d['eta']),'poor_data_fit':not np.isfinite(r['train_loss']) or r['train_loss']>.1}
    (out/(k+'.json')).write_text(json.dumps(row,indent=2),encoding='utf8');return row
