"""Parallel, immutable candidate cache for the existing strict continuation queue.

Only a completed, independently checked candidate_result.json is offered to the
existing queue. Numerical artifacts stay in a separate cache directory. If the
queue has already started that candidate, publication is skipped. In the narrow
check/mkdir race, the queue computes its own candidate and replaces only its own
metadata; the cache's traces/model remain untouched and are accounted as unused.
"""
import argparse,json,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import budget_continuation as bc
from validate_stability import objective,prefix_check,trace_check

st=bc.st;ROOT=st.ROOT;CACHE=ROOT/'results/budget_candidate_cache/B3'


def task(spec):
    original=st.Path(spec['original']);index=spec['index'];slot=bc.DEST/original.name/f'candidate_{index:02d}'
    cache=CACHE/original.name/f'candidate_{index:02d}'
    if (slot.parent/'fit.json').exists() or slot.exists():
        return dict(key=original.name,index=index,status='primary_candidate_already_started')
    cache.mkdir(parents=True,exist_ok=True);lock=cache/'owner.json'
    try:
        with lock.open('x',encoding='utf8') as f:json.dump(dict(pid=os.getpid(),started_unix=time.time()),f)
    except FileExistsError:return dict(key=original.name,index=index,status='cache_owned')
    try:
        saved=cache/'candidate_result.json';r0=json.loads((original/'fit.json').read_text())
        if saved.exists():record=json.loads(saved.read_text())
        else:
            job={k:r0[k] for k in ['case','seed','count','nye','order','method','variant','kind','coupling','key','scope_reasons']}
            lam=st.b.LAM[index];d=st.b.dataset(job['case'],job['seed']);active=job['nye'] and job['variant']!='no_coupling'
            ids,y,tr,selection=st.b.observation(d,job['count'],active)
            assert selection=='spatial_holdout' and not st.qualifies(r0['optimization'][index])
            started=time.perf_counter();rr,summary=st.fit_single(job,cache,'candidate',lam,tr,1500,init_seed=r0['initialization_seed'])
            training_seconds=time.perf_counter()-started
            sol=st.b.build(job['order']);M=st.b.tensor(sol['M'][ids]/d['scales'][ids,None]);p=job['coupling']*st.b.fields(rr['model'],sol['sol'].qp,1).ravel()
            pred=st.torch.cat([st.b.fields(rr['model'],d['sp'])[1].ravel() if active else st.torch.empty(0),M@p])
            score=float((pred[~tr]-st.b.tensor(y)[~tr]).square().mean().detach())
            computed=objective(rr['model'],job,lam,tr);traced=trace_check(cache,summary);prefix=prefix_check(original,r0['optimization'][index],cache,summary)
            loss_match=all(st.np.isclose(computed[k],summary['final'][k],rtol=1e-10,atol=1e-13) for k in ['total','data','regularization_weighted','physics_weighted'])
            score_match=bool(st.np.isclose(computed['validation_score'],score,rtol=1e-10,atol=1e-13))
            validation=dict(passed=bool(loss_match and score_match and traced['passed'] and prefix['passed']),loss_match=bool(loss_match),score_match=score_match,computed=computed,trace=traced,prefix=prefix)
            (cache/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf8')
            assert validation['passed'],str(cache/'validation.json')
            summary['precomputed_candidate']=True
            summary['artifact_directory']=str(cache.relative_to(ROOT)).replace('\\','/')
            record=dict(lam=lam,original_score=r0['scores'][index],original_source=str(original.relative_to(ROOT))+f'/fit.json#optimization[{index}]',reused=False,score=score,optimization=summary,
                source=str(saved.relative_to(ROOT)).replace('\\','/'),precomputed_candidate=True,precompute_training_wall_seconds=training_seconds,precompute_total_wall_seconds=time.perf_counter()-started)
            saved.write_text(json.dumps(record,indent=2),encoding='utf8')
        status='primary_fit_completed_before_publication'
        if not (slot.parent/'fit.json').exists():
            slot.parent.mkdir(parents=True,exist_ok=True)
            try:slot.mkdir()
            except FileExistsError:status='primary_candidate_started_before_publication'
            else:
                # Atomic new-file publication; never truncate a primary record.
                payload=cache/'publication_payload.json';payload.write_text(json.dumps(record,indent=2),encoding='utf8')
                try:os.rename(payload,slot/'candidate_result.json');status='published'
                except FileExistsError:status='primary_candidate_completed_before_publication'
        receipt=dict(key=original.name,index=index,status=status,artifact=str(cache.relative_to(ROOT)),training_seconds=record['precompute_training_wall_seconds'],total_seconds=record['precompute_total_wall_seconds'],time_unix=time.time())
        (cache/'publication.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
        return receipt
    finally:lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8);parser.add_argument('--before-unix',type=float,default=1794207241.032988);parser.add_argument('--key');parser.add_argument('--index',type=int);args=parser.parse_args()
    bykey={j['key']:j for j in st.CONFIG['jobs']};jobs=[]
    for p in sorted((ROOT/'results/B3').glob('*/fit.json')):
        if p.stat().st_mtime>args.before_unix or (bc.DEST/p.parent.name/'fit.json').exists():continue
        if args.key and p.parent.name!=args.key:continue
        row=json.loads(p.read_text());scope=bykey[row['key']]['scope_reasons']
        priority=9 if '__init' in p.parent.name else 0 if 'focus' in scope else 1 if 'main45' in scope else 2 if 'poor_data_fit' in scope else 3
        for index in [4,5,3,2,1,0]:
            if args.index is not None and args.index!=index:continue
            if not row['scores'] or st.qualifies(row['optimization'][index]):continue
            if (bc.DEST/p.parent.name/f'candidate_{index:02d}').exists():continue
            jobs.append(dict(original=str(p.parent),index=index,priority=priority,key=p.parent.name))
    jobs.sort(key=lambda j:(j['priority'],[4,5,3,2,1,0].index(j['index']),j['key']))
    start=time.time();log_path=ROOT/'logs'/f'candidate_precompute_{int(start)}.jsonl'
    plan=dict(protocol='Identical candidate training and preserved optimizer state; immutable separate cache plus completed-metadata publication.',workers=args.workers,before_unix=args.before_unix,jobs=jobs,started_unix=start,log=str(log_path.relative_to(ROOT)),numerical_protocol='audit/budget_continuation_plan.json',collision_rule='Never write primary numerical artifacts. Skip existing candidate directories. If a primary worker passed its saved-record check just before publication, its independently computed metadata supersedes the offer; the immutable cache remains for cost accounting.')
    (ROOT/'audit'/f'candidate_precompute_plan_{int(start)}.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    with log_path.open('w',encoding='utf8') as log:
        log.write(json.dumps(dict(event='start',time_unix=start,workers=args.workers,planned=len(jobs)))+'\n');log.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(task,j) for j in jobs]):
                result=future.result();record=dict(result,event='candidate_done',time_unix=time.time());log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
        record=dict(event='finished',time_unix=time.time(),wall_seconds=time.time()-start);log.write(json.dumps(record)+'\n');print(json.dumps(record),flush=True)


if __name__=='__main__':main()
