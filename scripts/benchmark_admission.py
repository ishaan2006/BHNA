#!/usr/bin/env python3
"""Measure Phase 1-shaped steady-state training throughput and resource deltas."""
from __future__ import annotations
import argparse, json, os, platform, resource, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bhna.admission import AdmissionQueue

def worker(device: str, threads: int, steps: int, warmup: int, job_id: str, queue_path: str):
    import torch
    import torch.nn.functional as F
    from bhna.substrate import BHNASubstrate
    from bhna.data import make_dataloaders
    import yaml
    torch.set_num_threads(threads)
    os.environ['OMP_NUM_THREADS']=str(threads)
    cfg=yaml.safe_load((ROOT/'configs/bhna_v1.yaml').read_text())
    loaders=make_dataloaders(0,cfg)
    model=BHNASubstrate(cfg).to(device)
    mask=model.get_general_mask(device=device,dtype=torch.float32); model.set_trainable_mask(mask)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=0.)
    batches=iter(loaders['train_mixed'])
    for _ in range(warmup):
        x,y=next(batches); pred=model(x.to(device),mask=mask); F.mse_loss(pred,y.to(device)).backward(); opt.step(); opt.zero_grad()
    if device=='mps': torch.mps.synchronize()
    t0=time.perf_counter()
    for _ in range(steps):
        try: x,y=next(batches)
        except StopIteration: batches=iter(loaders['train_mixed']); x,y=next(batches)
        pred=model(x.to(device),mask=mask); F.mse_loss(pred,y.to(device)).backward(); opt.step(); opt.zero_grad()
    if device=='mps': torch.mps.synchronize()
    elapsed=time.perf_counter()-t0
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    peak_mb=peak/(1024*1024) if platform.system()=='Darwin' else peak/1024
    Path(queue_path,'jobs',job_id,'metrics.json').write_text(json.dumps({'steps':steps,'elapsed_s':elapsed,'steps_per_s':steps/elapsed,'peak_rss_mb':peak_mb}))

def swap_snapshot():
    usage=subprocess.run(['sysctl','vm.swapusage'],capture_output=True,text=True).stdout.strip()
    vm=subprocess.run(['vm_stat'],capture_output=True,text=True).stdout.strip()
    parsed={}
    for line in vm.splitlines():
        if ':' in line:
            k,v=line.split(':',1); parsed[k.strip()]=v.strip().rstrip('.')
    return {'vm_swapusage':usage,'vm_stat':parsed}

def page_count(snapshot,key):
    raw=snapshot['vm_stat'].get(key,'0').replace(',','').split()[0]
    return int(raw)

def swap_used_mb(snapshot):
    import re
    m=re.search(r'used = ([0-9.]+)M',snapshot['vm_swapusage'])
    return float(m.group(1)) if m else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='results/admission_benchmark.json'); p.add_argument('--steps',type=int,default=200); p.add_argument('--warmup',type=int,default=10); p.add_argument('--queue',default='campaign/queue'); args=p.parse_args()
    # Run each shape sequentially; concurrency conditions launch synchronized subprocesses.
    configs=[('cpu',1,1),('mps',1,1)]+[('cpu',n,max(1,10//n)) for n in (1,2,4,8)]
    results=[]
    for device,n,threads in configs:
        q=AdmissionQueue(args.queue,max_jobs=n,threads_per_job=threads)
        before=swap_snapshot(); ids=[]; procs=[]; start=time.time()
        for i in range(n):
            jid=q.acquire(owner='benchmark',job_id=f'{device}-{n}-{i}-{int(start)}')
            ids.append(jid); log=q.log_path(jid).open('w')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',device,str(threads),str(args.steps),str(args.warmup),jid,str(Path(args.queue).resolve())]
            procs.append((subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log))
        for proc,log in procs: proc.wait(); log.close()
        elapsed=time.time()-start; after=swap_snapshot()
        metrics=[json.loads((Path(args.queue)/'jobs'/jid/'metrics.json').read_text()) for jid in ids]
        for jid,(proc,_) in zip(ids,procs): q.finish(jid,'succeeded' if proc.returncode==0 else 'failed')
        swapins=page_count(after,'Swapins')-page_count(before,'Swapins'); swapouts=page_count(after,'Swapouts')-page_count(before,'Swapouts')
        swap_delta=swap_used_mb(after)-swap_used_mb(before)
        results.append({'device':device,'concurrency':n,'threads_per_job':threads,'steps_each':args.steps,'warmup_steps_each':args.warmup,'elapsed_s':elapsed,'jobs_per_hour_measured':n*3600/elapsed,'peak_rss_mb_per_job':[m['peak_rss_mb'] for m in metrics],'steps_per_s_each':[m['steps_per_s'] for m in metrics],'swapins_delta_pages':swapins,'swapouts_delta_pages':swapouts,'swap_used_delta_mb':swap_delta,'swap_before':before,'swap_after':after,'process_exit_codes':[p.returncode for p,_ in procs]})
    eligible=[r for r in results if r['device']=='cpu' and r['swapouts_delta_pages']==0 and r['swap_used_delta_mb'] <= 0]
    selected=max(eligible,key=lambda r:r['jobs_per_hour_measured']) if eligible else None
    out={'shape':{'d_model':64,'layers':2,'train_samples':60000,'batch_size':256,'epochs':40,'optimizer':'AdamW','steps_per_epoch':235,'steps_per_run':9400},'method':f'{args.warmup} warmup steps then {args.steps} measured steps/job; throughput is measured short-window rate, full-run projection is separately calculated as 9400/measured steps rate and explicitly not a measurement','conditions':results,'selected_cpu_no_swap':selected,'projected_full_job_hours':({r['concurrency']:9400* r['concurrency'] / sum(r['steps_per_s_each']) / 3600 for r in eligible} if eligible else {}),'selection_rule':'Fastest CPU concurrency with zero swapouts and no increase in sysctl vm.swapusage used MB; small swapin counts can be background reclaim activity.'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker': worker(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],sys.argv[7])
    else: main()
