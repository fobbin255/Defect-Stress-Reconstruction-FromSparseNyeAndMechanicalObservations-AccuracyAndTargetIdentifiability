from benchmark import *
import platform
def main():
    rows=[]
    for order in [6,10]:
        tic=time.perf_counter();build(order);rows.append(dict(component='shared_training_solver',order=order,seconds=time.perf_counter()-tic))
        for dim in [32,128]:
            tic=time.perf_counter();linear_space(order,dim);rows.append(dict(component='linear_basis_and_three_priors',order=order,dimension=dim,seconds=time.perf_counter()-tic))
    env=dict(platform=platform.platform(),processor=platform.processor(),python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,torch=torch.__version__,matplotlib=__import__('matplotlib').__version__,logical_cpus=os.cpu_count(),numerical_threads=1,training_stage_workers=4,campaign_schedule='Sequential four-worker training stages in the full reproduction entry point.')
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:env['processor_name']=winreg.QueryValueEx(k,'ProcessorNameString')[0]
    (HERE/'validation/operator_construction_cost.json').write_text(json.dumps(rows,indent=2));(HERE/'validation/environment.json').write_text(json.dumps(env,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
