from benchmark import *
def main():
    b=build();rows=[]
    for dim in [32,128]:
      g=linear_space(6,dim)
      for seed in SEEDS:
        d=dataset('smooth',seed);ar=(d['sites'][:,None]*2+np.arange(2)).ravel()
        for m in COUNTS:
          for nye in [False,True]:
            ids=d['order'][:m];H=np.r_[g['A'][ar] if nye else np.empty((0,dim)),(b['M']@g['P'])[ids]/d['scales'][ids,None]]
            _,s,v=np.linalg.svd(H,full_matrices=True)
            for tol in PROTOCOL['svd_cutoffs']:
                rank=int(np.sum(s>tol*s[0])) if len(s) else 0;N=v[rank:].T
                r=dict(seed=seed,count=m,nye=nye,dimension=dim,cutoff=tol,rank=rank,singular_values=s.tolist())
                for name,T in [('source',g['A']),('eta',g['E']),('stress',g['S']*np.tile(np.sqrt([1,1,2]),len(b['ev']))[:,None])]:r[name+'_null_energy']=float(np.linalg.norm(T@N)**2/np.linalg.norm(T)**2)
                rows.append(r)
    (HERE/'validation/nullspace.json').write_text(json.dumps(rows,indent=2));print(len(rows),'rows')
if __name__=='__main__':main()
