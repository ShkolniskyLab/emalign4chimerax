"""Fixed 100→200 V3 benchmark, identical fit and CPU affinity in both arms."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now, process_time

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get('V3_RUN', HERE / 'runs' / 'local')).resolve()
import mrcfile
import numpy as np
from cases import Case, CASE_IDS
from solver import v3
from render import render, GPU

def save(path, row):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(row, indent=2, allow_nan=False))
    temp.replace(path)

class Monitor:
    def __init__(self):
        import pynvml as nv
        nv.nvmlInit()
        self.api, self.device = nv, nv.nvmlDeviceGetHandleByIndex(0)
        self.peak = 0
        self.device_peak = 0
        self.stop = threading.Event()
        self.error = None
        self.poll()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def poll(self):
        nv, d = self.api, self.device
        processes = nv.nvmlDeviceGetComputeRunningProcesses(d)
        for proc in processes:
            if proc.pid == os.getpid():
                assert isinstance(proc.usedGpuMemory, int) and 0 <= proc.usedGpuMemory <= nv.nvmlDeviceGetMemoryInfo(d).total
                self.peak = max(self.peak, proc.usedGpuMemory)
        self.device_peak = max(self.device_peak, nv.nvmlDeviceGetMemoryInfo(d).used)

    def run(self):
        try:
            while not self.stop.wait(.04):
                self.poll()
        except Exception as e:
            self.error = e

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.poll()
        if self.error:
            raise self.error
        return self.snapshot()

    def snapshot(self):
        status=Path('/proc/self/status').read_text().splitlines()
        hwm_kib=int(next(line.split()[1] for line in status if line.startswith('VmHWM:')))
        return dict(vram_gib=self.peak/2**30, device_peak_gib=self.device_peak/2**30,
                    rusage_ram_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                    ram_gib=hwm_kib/1024**2)

def grid(case, n, half, pool):
    return v3.working_grid(case.native_grid(half), n, pool)

def fit(case, pre_path, levels):
    with mrcfile.mmap(pre_path, mode='r') as aligned:
        return v3.fit_on_grid(case.native_grid('ref'), aligned.data, levels, session=None)

def verify_output(case, path, pose):
    indices=np.random.default_rng(2991).integers(0,800,(16000,3))
    _, origin, step=case.native_grid('ref')
    expected=case.sample('query', (indices*step+origin-pose[:3,3]) @ pose[:3,:3])
    with mrcfile.mmap(path, mode='r') as volume:
        observed=volume.data[tuple(indices.T[::-1])]
        np.testing.assert_allclose(observed, expected, atol=2e-6, rtol=2e-6)
        return float(np.max(abs(observed-expected)))

def estimate_pose(case, pool, stages):
    return v3.coarse_pose(case.native_grid('ref'), case.native_grid('query'), pool, stages)

def worker(cid, backend, repeat):
    assert len(os.sched_getaffinity(0))==10
    monitor=Monitor()
    with Case(cid) as case, ThreadPoolExecutor(10) as pool, tempfile.TemporaryDirectory(dir=RUN) as tmp:
        start=now(); cpu_start=process_time()
        stages={}
        pre, diagnostics=estimate_pose(case, pool, stages)
        t=now()
        gpu=GPU(case.native_grid('query')[0].T,40) if backend=='gpu' else None
        stages['setup_upload_s']=now()-t
        if gpu: monitor.poll()
        pre_path=Path(tmp)/'pre.mrc'
        before=render(case,pre,pre_path,pool,gpu)
        stages['pre_render_s']=before['wall_s']
        pre_elapsed=now()-start
        pre_resources=monitor.snapshot()
        t=now()
        levels=json.loads((HERE/'contours.json').read_text())[cid]
        correction, info=fit(case,pre_path,levels)
        stages['fit_s']=now()-t
        fit_resources=monitor.snapshot()
        post=correction@pre
        final_path=Path(tmp)/'final.mrc'
        after=render(case,post,final_path,pool,gpu)
        stages['final_render_s']=after['wall_s']
        total=now()-start; cpu_time=process_time()-cpu_start
        resources=monitor.finish()
        if backend=='gpu': assert resources['vram_gib']>1, resources
        scores=[case.score(p) for p in (pre,post)]
        check=[verify_output(case,path,p) for path,p in [(pre_path,pre),(final_path,post)]]
        return dict(case=cid,backend=backend,repeat=repeat,stages=stages,pre_s=pre_elapsed,total_s=total,
                    cpu_s=cpu_time, pre=scores[0],post=scores[1],fit=info,pre_pose=pre.tolist(),post_pose=post.tolist(),
                    gpu=gpu.name if gpu else None,upload_s=gpu.upload_s if gpu else 0,
                    render=[before,after],pre_resources=pre_resources,fit_resources=fit_resources,warnings=diagnostics,output_max_error=check,**resources)

def preflight():
    from scipy.spatial.transform import Rotation
    with Case('EMD-37679-small') as case, ThreadPoolExecutor(10) as pool, tempfile.TemporaryDirectory(dir=RUN) as tmp:
        q,origin,step=case.native_grid('query')
        rot=Rotation.from_euler('xyz',[3,-2,5],degrees=True).as_matrix()
        center=origin+399.5*step
        pose=np.eye(4);pose[:3,:3]=rot;pose[:3,3]=center-rot@center+[2.3,-1.1,5.2]
        gpu=GPU(q.T,40)
        paths=[Path(tmp)/f'{name}.mrc' for name in ('cpu','gpu')]
        for path,device in zip(paths,[None,gpu]):
            render(case,pose,path,pool,device)
            verify_output(case,path,pose)
        with mrcfile.mmap(paths[0],mode='r') as a,mrcfile.mmap(paths[1],mode='r') as b:
            diff=power=maximum=scale=0.
            for lo in range(0,800,4):
                arr=a.data[lo:lo+4]
                d=arr-b.data[lo:lo+4]
                maximum=max(maximum,float(np.max(abs(d))))
                scale=max(scale,float(np.max(abs(arr))))
                diff+=np.einsum('ijk,ijk->',d,d,dtype=float)
                power+=np.einsum('ijk,ijk->',arr,arr,dtype=float)
            rel=float(np.sqrt(diff/power))
            assert rel<1e-6 and maximum<1e-5*scale,(rel,maximum,scale)
        return dict(device=gpu.name,cpu_affinity=sorted(os.sched_getaffinity(0)),max_abs=maximum,
                    relative_rms=rel,n_voxels=800**3)

if __name__=='__main__':
    (RUN/'raw').mkdir(parents=True, exist_ok=True)
    if sys.argv[1]=='worker':
        cid,backend,rep=sys.argv[2:]
        result=worker(cid,backend,int(rep))
        save(RUN/'raw'/f'{cid}-{backend}-{rep}.json',result)
        print(cid,backend,rep,round(result['total_s'],2),flush=True)
    elif sys.argv[1]=='preflight':
        result=preflight()
        save(RUN/'preflight.json',result)
        print('Preflight:',result,flush=True)
    elif sys.argv[1]=='study':
        if not (RUN/'preflight.json').exists():
            subprocess.run([sys.executable,'-Bu',__file__,'preflight'],check=True)
        cases=CASE_IDS
        for rep in range(1,4):
            for cid in (cases if rep!=2 else reversed(cases)):
                cpu_first=(cases.index(cid)+rep)%2
                for backend in (('cpu','gpu') if cpu_first else ('gpu','cpu')):
                    base=RUN/'raw'/f'{cid}-{backend}-{rep}'
                    if base.with_suffix('.json').exists():
                        continue
                    print('Starting',base.name,flush=True)
                    with base.with_suffix('.log').open('w') as log:
                        subprocess.run([sys.executable,'-Bu',__file__,'worker',cid,backend,str(rep)],
                                       stdout=log,stderr=subprocess.STDOUT,check=True)
                    print('Finished',base.name,flush=True)
