from benchmark import *
from response import operator
class Manufactured(torch.nn.Module):
    def forward(self,z):
        a,c=z.T;gg=a*a*(1-a)**2*(.25-c*c)**2;dg=derivative(gg,z);return torch.stack([dg[:,1],-dg[:,0]],1)
def main():
    pt=grid(17,.37);xx=tensor(pt).requires_grad_(True);a,c=xx.T;gg=a*a*(1-a)**2*(.25-c*c)**2;dg=derivative(gg,xx)
    A=torch.stack([derivative(dg[:,1],xx)[:,1],derivative(dg[:,0],xx)[:,0],-derivative(dg[:,0],xx)[:,1]],1);truth=-A.detach().numpy()/(1-.3**2);rr=[]
    used=json.loads((HERE/'response/operator_cost.json').read_text())
    for r in used:
        sol,M,Ms,cost=operator(r['order'],r['q']);p=fields(Manufactured(),sol.qp,1).detach().numpy().ravel();error=metric((M@p).reshape(-1,3),truth,[1,1,2]);assert error<1e-8
        rr.append(dict(order=r['order'],manufactured_error=error));del sol,M,Ms
    (HERE/'validation/refined_operator_checks.json').write_text(json.dumps(dict(status='pass',rows=rr),indent=2));print(json.dumps(rr,indent=2))
if __name__=='__main__':main()
