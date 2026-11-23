"""Reduced-space benchmark for defect-stress reconstruction. No truth enters fit()."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import argparse, json, time, hashlib, platform, sys
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from basis import material_matrices, strain_design, stress_design, columns
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
HERE=Path(__file__).resolve().parent.parent
SEEDS=[17,29,43,59,71]; COUNTS=[0,5,10,20,45]; CASES=['smooth','localized','nonsmooth']
LAM=[1e-6,1e-4,1e-2,1.,1e2,1e4]
def tensor(x): return torch.as_tensor(x,dtype=torch.float64)
def derivative(v,x): return torch.autograd.grad(v.sum(),x,create_graph=True,retain_graph=True)[0]
def fields(model,points,level=2):
    x=tensor(points).detach().requires_grad_(True); psi=model(x)
    g=[derivative(psi[:,i],x) for i in range(2)]
    p=torch.stack([g[0][:,1],-g[1][:,0],-g[0][:,0]+g[1][:,1]],1)
    if level==1:return p
    alpha=torch.stack([derivative(g[i][:,0],x)[:,0]+derivative(g[i][:,1],x)[:,1] for i in range(2)],1)
    if level==2:return p,alpha
    eta=derivative(alpha[:,1],x)[:,0]-derivative(alpha[:,0],x)[:,1]
    return p,alpha,eta
def bubble(x):return (x[:,0]*(1-x[:,0])*(.25-x[:,1]**2))[:,None]
class Potential(torch.nn.Module):
    def __init__(self,arch='tanh'):
        super().__init__(); self.arch=arch; width=12 if arch!='wide' else 24
        self.a=torch.nn.Linear(2,width);self.b=torch.nn.Linear(width,width);self.c=torch.nn.Linear(width,2)
        torch.nn.init.normal_(self.c.weight,std=.03);torch.nn.init.zeros_(self.c.bias)
    def forward(self,x):
        z=2*x-tensor([1.,0.]);act=torch.sin if self.arch=='sine' else torch.tanh
        return bubble(x)*self.c(act(self.b(act(self.a(z)))))
class Truth(torch.nn.Module):
    def __init__(self,case):super().__init__();self.case=case
    def forward(self,x):
        a,b=x[:,0],x[:,1]
        if self.case=='smooth':z=torch.stack([.12*torch.sin(2*np.pi*a)*torch.cos(np.pi*b),.08*torch.cos(np.pi*a)*torch.sin(2*np.pi*b)],1)
        elif self.case=='localized':
            z=torch.stack([.4*torch.exp(-18*((a-.72)**2+(b-.22)**2)), -.3*torch.exp(-14*((a-.27)**2+(b+.18)**2))],1)
        else:
            cx,cy={'nonsmooth':(.43,-.11),'nonsmooth_left':(.31,-.21),'nonsmooth_right':(.61,.09)}[self.case]
            z=torch.stack([.8*torch.abs(a-cx)**3-.06,.6*torch.abs(b-cy)**3-.04],1)
        return bubble(x)*z
class BasisPotential(torch.nn.Module):
    def __init__(self,index,degree=3):super().__init__();self.index=index;self.degree=degree
    def forward(self,x):
        c=self.index%2;i=(self.index//2)//(self.degree+1);j=(self.index//2)%(self.degree+1)
        v=bubble(x)[:,0]*(2*x[:,0]-1)**i*(2*x[:,1])**j
        return torch.stack([v if c==0 else 0*v,v if c==1 else 0*v],1)
def grid(n,offset=.5):
    a=(np.arange(n)+offset)/n;b=a-.5;x,y=np.meshgrid(a,b);return np.c_[x.ravel(),y.ravel()]
def udesign(points,order):
    x,y=points.T;v=np.einsum('ni,nj->nij',columns(x,order),columns(y,order,horizontal=False)).reshape(len(x),-1)
    d=(order+1)**2;out=np.zeros((len(x),2,2*d-1));out[:,0,:d]=x[:,None]*v
    gauge=np.zeros(d);gauge[::order+1]=(-1.)**np.arange(order+1);out[:,1,d:]=v[:,1:]-gauge[None,1:];return out
class Solver:
    def __init__(self,order=6,q=12):
        n,w=np.polynomial.legendre.leggauss(q);x,y=np.meshgrid((n+1)/2,n/2);self.qp=np.c_[x.ravel(),y.ravel()];self.w=np.outer(w/2,w/2).ravel();self.order=order
        S,C=material_matrices(.3);self.S=S;self.C=C
        A=stress_design(self.qp,order);B=strain_design(self.qp,order)
        def project(D,M):
            L=np.linalg.cholesky(M).T;rows=(np.einsum('ab,nbk->nak',L,D)*np.sqrt(self.w)[:,None,None]).reshape(-1,D.shape[-1]);inv=np.linalg.pinv(rows,rcond=1e-12)
            return np.einsum('knb,ba,n->kna',inv.reshape(D.shape[-1],-1,3),L,np.sqrt(self.w)).reshape(D.shape[-1],-1)
        self.amap=-np.einsum('knb,ba->kna',project(A,S).reshape(A.shape[-1],-1,3),C).reshape(A.shape[-1],-1)
        self.umap=project(B,C)
        # Independent statically and kinematically admissible fields: CRE is a genuine finite-space physics residual.
        self.gap=np.einsum('nak,km->nam',A,self.amap)-np.einsum('ab,nbk,km->nam',C,B,self.umap)
        self.gap+=np.kron(np.eye(len(self.qp)),C).reshape(len(self.qp),3,-1)
        self.gap=(np.einsum('ab,nbk->nak',np.linalg.cholesky(S).T,self.gap)*np.sqrt(self.w)[:,None,None]).reshape(-1,len(self.qp)*3)
    def stress(self,x):return stress_design(x,self.order).reshape(-1,self.amap.shape[0])@self.amap
    def disp(self,x):return udesign(x,self.order).reshape(-1,self.umap.shape[0])@self.umap
