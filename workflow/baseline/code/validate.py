"""Mathematical checks and regression checks for the corrected protocol."""
from benchmark import *
def main():
    out=HERE/'validation';out.mkdir(exist_ok=True);b=build();splits=[]
    for s in SEEDS:
        d=dataset('smooth',s)
        for m in COUNTS:
            for nye in [False,True]:
                _,y,tr,rule=observation(d,m,nye)
                assert (rule=='fixed_0.01')==(m<10)
                if rule=='spatial_holdout':assert tr.any() and (~tr).any()
                splits.append(dict(seed=s,count=m,nye=nye,rule=rule,training=int(tr.sum()),validation=int((~tr).sum())))
    metrics=[dict(order=o,dimension=n,error=linear_space(o,n)['metric_error']) for o in [6,10] for n in [32,128]]
    assert max(r['error'] for r in metrics)<1e-10
    pt=grid(8,.31);x=tensor(pt).requires_grad_(True);torch.manual_seed(412);model=Potential();psi=model(x);g=[derivative(psi[:,i],x) for i in range(2)];p=torch.stack([g[0][:,1],-g[1][:,0],-g[0][:,0]+g[1][:,1]],1)
    inc=derivative(derivative(p[:,0],x)[:,1],x)[:,1]+derivative(derivative(p[:,1],x)[:,0],x)[:,0]-derivative(derivative(p[:,2],x)[:,0],x)[:,1]
    eta=fields(model,pt,3)[2];gap=float((inc+eta).abs().max().detach());assert gap<1e-12
    class Manufactured(torch.nn.Module):
        def forward(self,z):
            a,c=z.T;gg=a*a*(1-a)**2*(.25-c*c)**2;dg=derivative(gg,z);return torch.stack([dg[:,1],-dg[:,0]],1)
    xx=tensor(pt).requires_grad_(True);a,c=xx.T;gg=a*a*(1-a)**2*(.25-c*c)**2;dg=derivative(gg,xx);A=torch.stack([derivative(dg[:,1],xx)[:,1],derivative(dg[:,0],xx)[:,0],-derivative(dg[:,0],xx)[:,1]],1);truth=-A.detach().numpy()/(1-.3**2);mms=[]
    for order,q in [(6,12),(10,22),(12,28)]:
        sol=Solver(order,q);pr=fields(Manufactured(),sol.qp,1).detach().numpy().ravel();error=metric((sol.stress(pt)@pr).reshape(-1,3),truth,[1,1,2]);assert error<1e-8;mms.append(dict(order=order,error=error))
    loss=lambda:(tensor(b['sol'].stress(pt))@fields(model,b['sol'].qp,1).ravel()).square().sum()
    model.zero_grad();loss().backward();weight=model.c.weight;ad=float(weight.grad[0,0]);v=float(weight[0,0].detach());h=1e-6
    with torch.no_grad():weight[0,0]=v+h
    plus=float(loss().detach())
    with torch.no_grad():weight[0,0]=v-h
    minus=float(loss().detach());grad=abs(ad-(plus-minus)/(2*h));assert grad<1e-8
    interventions=[]
    for k in [-1.,.5,1.,2.]:
        residual=float(torch.linalg.vector_norm(k*inc+eta).detach()/torch.linalg.vector_norm(eta).detach())
        assert abs(residual-abs(1-k))<1e-12
        interventions.append(dict(coupling=k,normalized_inc_nye_residual=residual))
    record=dict(status='pass',splits=splits,common_metric=metrics,equation3_residual=gap,manufactured=mms,gradient_absolute_error=grad,kinematic_interventions=interventions)
    (out/'mathematical_checks.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
if __name__=='__main__':main()
