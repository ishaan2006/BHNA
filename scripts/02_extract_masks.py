"""Collect E1 atomic validation profiles and evaluate frozen masks."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from bhna.data import _sample_params, apply_op, encode_sample, compute_r2
from bhna.extract import partition_masks
from bhna.io import load_legacy_phase1_checkpoint, sha256_file
from bhna.substrate import BHNASubstrate

def sample(n, seed):
 g=torch.Generator().manual_seed(seed)
 x=torch.randn((n,4),generator=g)
 p=_sample_params(n,4,0.25,g)
 return x,p

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint-dir',default='checkpoints'); ap.add_argument('--results-dir',default='results/e1')
 ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4])
 ap.add_argument('--methods',nargs='+',default=['activation','whitened','random'])
 ap.add_argument('--write-selection',default=None)
 ap.add_argument('--selected-method',default='activation')
 args=ap.parse_args()
 ckdir=Path(args.checkpoint_dir); out=Path(args.results_dir); out.mkdir(parents=True,exist_ok=True)
 records=[]
 for seed in args.seeds:
  cp=ckdir/f'phase1_general_seed{seed}.pt'; payload=load_legacy_phase1_checkpoint(cp,seed=seed,map_location='cpu'); model=BHNASubstrate(payload['config']); model.load_state_dict(payload['model_state_dict']); model.eval()
  profiles=torch.zeros((160,6)); scores={}; refs={}
  fitx,fitp=sample(256,21000+seed); testx,testp=sample(64,22000+seed)
  with torch.no_grad():
   for op in range(6):
    enc=encode_sample(fitx,op,fitp,6,torch.zeros_like(fitp)); _,acts=model(enc,mask=model.get_slice_mask(0,160),return_acts=True); profiles[:,op]=torch.stack([a[:,:160].abs().mean(0) for a in acts]).mean(0)
    encs=encode_sample(testx,op,testp,6,torch.zeros_like(testp)); truth=apply_op(op,testx,testp); predref=model(encs,mask=model.get_slice_mask(0,160))
    refs[op]=compute_r2(truth,predref)
  for method in args.methods:
   masks=partition_masks(profiles,method,seed); results={}
   for op in range(6):
    chosen=masks['U'] | (masks['G1'] if op<3 else masks['G2']); full=torch.zeros(model.d_substrate); full[:160]=chosen.float()
    with torch.no_grad():
     enc=encode_sample(testx,op,testp,6,torch.zeros_like(testp)); truth=apply_op(op,testx,testp); pred=model(enc,mask=full)
    results[str(op)]={'r2':compute_r2(truth,pred),'full_general_r2':refs[op]}
   mp=out/f'mask_seed{seed}_{method}.pt'
   if mp.exists(): raise FileExistsError(mp)
   torch.save({k:v.cpu() for k,v in masks.items()},mp)
   rec={'seed':seed,'method':method,'checkpoint':str(cp),'checkpoint_sha256':sha256_file(cp),'mask_path':str(mp),'mask_sha256':sha256_file(mp),'op_scores':results,'retention':sum(v['r2'] for v in results.values())/6}
   (out/f'seed{seed}_{method}.json').write_text(json.dumps(rec,indent=2)+'\n'); records.append(rec)
 (out/'records.json').write_text(json.dumps(records,indent=2)+'\n')
 if args.write_selection:
  sel_path=Path(args.write_selection); sel_path.parent.mkdir(parents=True,exist_ok=True)
  sel_masks=[{'seed':r['seed'],'mask_path':str(Path(r['mask_path']).resolve()),'mask_sha256':r['mask_sha256']} for r in records if r['method']==args.selected_method]
  sel_path.write_text(json.dumps({'selected_arm':args.selected_method,'selected_masks_by_seed':sel_masks},indent=2)+'\n')
 print('completed',len(records),'E1 cells')
if __name__=='__main__': main()
