"""Trainable comparison architectures and integer budget matching utilities.

These modules define models only; they contain no pretrained or claimed results.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


class DenseFFN(nn.Module):
    def __init__(self, input_dim: int, hidden: int, output_dim: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(input_dim, hidden), nn.Linear(hidden, output_dim)
    def forward(self, x): return self.fc2(F.gelu(self.fc1(x)))
    def active_flops(self, batch_size=1): return batch_size * 2 * (self.fc1.in_features*self.fc1.out_features+self.fc2.in_features*self.fc2.out_features)
    def active_macs(self, batch_size=1): return self.active_flops(batch_size)//2
    @property
    def trainable_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    @property
    def stored_params(self): return sum(p.numel() for p in self.parameters())


class ConventionalMoE(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, experts=4, top_k=1):
        super().__init__()
        if experts < 2: raise ValueError('experts must be >= 2')
        if not 1 <= top_k <= experts: raise ValueError('top_k must be between 1 and experts')
        self.top_k=top_k
        self.router=nn.Linear(input_dim,experts); self.experts=nn.ModuleList([DenseFFN(input_dim,hidden,output_dim) for _ in range(experts)])
    def forward(self,x):
        logits=self.router(x); vals,idx=logits.topk(self.top_k,-1); weights=vals.softmax(-1)
        out=x.new_zeros(*x.shape[:-1],self.experts[0].fc2.out_features)
        # Dispatch only selected token/expert routes; no inactive expert forward is run.
        flat_x=x.reshape(-1,x.shape[-1]); flat_out=out.reshape(-1,out.shape[-1]); fi=idx.reshape(-1,self.top_k); fw=weights.reshape(-1,self.top_k)
        for expert_id,expert in enumerate(self.experts):
            token,slot=(fi==expert_id).nonzero(as_tuple=True)
            if token.numel(): flat_out.index_add_(0,token,expert(flat_x[token])*fw[token,slot,None])
        return out
    def active_flops(self,batch_size=1):
        e=self.experts[0]
        return batch_size*(2*self.router.in_features*self.router.out_features+self.top_k*e.active_flops())
    def active_macs(self,batch_size=1): return self.active_flops(batch_size)//2
    @property
    def trainable_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    @property
    def stored_params(self): return sum(p.numel() for p in self.parameters())


class DropUpcyclingMoE(ConventionalMoE):
    """MoE initialized by copying a dense expert into every expert slot."""
    @classmethod
    def from_dense(cls, dense: DenseFFN, experts=4, top_k=1, seed=0, reinit_fraction=.1):
        if not 0 < reinit_fraction <= 1: raise ValueError('reinit_fraction must be in (0, 1]')
        model=cls(dense.fc1.in_features,dense.fc1.out_features,dense.fc2.out_features,experts,top_k)
        for i,e in enumerate(model.experts):
            e.load_state_dict(dense.state_dict())
            if i:
                gen=torch.Generator(device=e.fc1.weight.device).manual_seed(seed+i)
                n=max(1,int(e.fc1.weight.shape[0]*reinit_fraction)); rows=torch.arange(n,device=e.fc1.weight.device)
                with torch.no_grad():
                    w=torch.empty_like(e.fc1.weight[rows]); nn.init.kaiming_uniform_(w,a=5**.5); e.fc1.weight[rows]=w; e.fc1.bias[rows]=0
                    w2=torch.empty_like(e.fc2.weight[:,rows]); nn.init.kaiming_uniform_(w2,a=5**.5); e.fc2.weight[:,rows]=w2
        return model


class AdapterFusion(nn.Module):
    def __init__(self,input_dim,hidden,output_dim,adapters=4):
        super().__init__(); self.adapters=nn.ModuleList([nn.Sequential(nn.Linear(input_dim,hidden),nn.GELU(),nn.Linear(hidden,output_dim)) for _ in range(adapters)]); self.fusion=nn.Linear(input_dim,adapters)
    @classmethod
    def from_pretrained(cls, dense: DenseFFN, adapters=4):
        model=cls(dense.fc1.in_features,dense.fc1.out_features,dense.fc2.out_features,adapters)
        for adapter in model.adapters:
            adapter[0].load_state_dict(dense.fc1.state_dict()); adapter[2].load_state_dict(dense.fc2.state_dict())
            for p in adapter.parameters(): p.requires_grad_(False)
        return model
    def forward(self,x):
        weights=self.fusion(x).softmax(-1); return sum(a(x)*weights[...,i,None] for i,a in enumerate(self.adapters))
    def active_macs(self,batch_size=1):
        # Linear MACs include fusion router and every adapter (all are executed).
        a=self.adapters[0]; h=a[0].out_features; o=a[2].out_features; i=a[0].in_features
        return batch_size*(i*len(self.adapters)+len(self.adapters)*(i*h+h*o))
    def active_flops(self,batch_size=1): return 2*self.active_macs(batch_size)
    @property
    def trainable_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    @property
    def stored_params(self): return sum(p.numel() for p in self.parameters())


class FrozenSubstrateExpansion(nn.Module):
    """Frozen base FFN plus a trainable residual expansion."""
    def __init__(self,base: DenseFFN,hidden:int):
        super().__init__(); self.base=base
        for p in base.parameters(): p.requires_grad_(False)
        self.expansion=DenseFFN(base.fc1.in_features,hidden,base.fc2.out_features)
    def forward(self,x): return self.base(x)+self.expansion(x)
    def active_macs(self,batch_size=1): return self.base.active_macs(batch_size)+self.expansion.active_macs(batch_size)
    def active_flops(self,batch_size=1): return 2*self.active_macs(batch_size)
    @property
    def trainable_params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    @property
    def stored_params(self): return sum(p.numel() for p in self.parameters())


class TopDownControl(DenseFFN):
    """E3 control: fixed pre-specialization tags condition the same-width parent."""
    def __init__(self,interface_dim, tag_dim, hidden, output_dim, *, seed=0, tag_values=None):
        super().__init__(interface_dim+tag_dim,hidden,output_dim)
        if tag_values is None:
            g=torch.Generator().manual_seed(seed); tag_values=torch.randn(tag_dim,generator=g)
        self.register_buffer('fixed_tags',torch.as_tensor(tag_values,dtype=torch.float32).clone())
        if self.fixed_tags.shape != (tag_dim,): raise ValueError('tag_values must have shape (tag_dim,)')
    def forward(self,interfaces,tags=None):
        fixed=self.fixed_tags.to(device=interfaces.device,dtype=interfaces.dtype).expand(*interfaces.shape[:-1],-1)
        return super().forward(torch.cat((interfaces,fixed),-1))

class FrozenDecoder(nn.Module):
    """Frozen linear interface-to-observation decoder, supplied from training-only fit."""
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__(); self.linear=nn.Linear(weight.shape[1],weight.shape[0],bias=bias is not None)
        with torch.no_grad():
            self.linear.weight.copy_(weight)
            if bias is not None: self.linear.bias.copy_(bias)
        self.requires_grad_(False)
    def forward(self, interface): return self.linear(interface)
    def active_macs(self,batch_size=1): return batch_size*self.linear.in_features*self.linear.out_features
    def active_flops(self,batch_size=1): return 2*self.active_macs(batch_size)
    @property
    def trainable_params(self): return 0
    @property
    def stored_params(self): return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class BudgetTarget:
    active_flops: int
    trainable_params: int
    steps: int

@dataclass(frozen=True)
class Match:
    architecture: str
    widths: tuple[int,...]
    active_flops: int
    trainable_params: int
    steps: int
    flop_deviation: float
    param_deviation: float
    feasible: bool

def build_candidate(architecture: str, input_dim: int, output_dim: int, widths: tuple[int,...], *, observed_steps: int, experts=4, top_k=1, batch_size=1):
    """Instantiate one architecture and return measured counts plus supplied update count.

    MAC convention: count each executed dense linear weight multiply once; report
    two FLOPs per MAC. Bias adds, activations, softmax, and tensor weighting are
    excluded, matching bhna.substrate.count_active_flops. Router/fusion linear
    projections and every actually executed expert/adapter are included.
    """
    if observed_steps < 0: raise ValueError('observed_steps must be nonnegative')
    if architecture == 'dense': model=DenseFFN(input_dim,widths[0],output_dim)
    elif architecture == 'moe': model=ConventionalMoE(input_dim,widths[0],output_dim,experts,top_k)
    elif architecture == 'drop_upcycling': model=DropUpcyclingMoE.from_dense(DenseFFN(input_dim,widths[0],output_dim),experts,top_k)
    elif architecture == 'adapter_fusion': model=AdapterFusion(input_dim,widths[0],output_dim,experts)
    elif architecture == 'frozen_expansion': model=FrozenSubstrateExpansion(DenseFFN(input_dim,widths[0],output_dim),widths[-1])
    elif architecture == 'top_down': model=TopDownControl(input_dim,widths[-1],widths[0],output_dim)
    else: raise ValueError(f'unknown architecture {architecture!r}')
    if not hasattr(model,'active_macs'): raise ValueError(f'{architecture} does not implement active MAC accounting')
    return model, int(model.active_flops(batch_size)), int(model.trainable_params), int(observed_steps)

def integer_budget_search(architecture: str, candidates: Iterable[tuple[int,...]], target: BudgetTarget, *, input_dim: int, output_dim: int, observed_steps: Iterable[int], experts=4, top_k=1, batch_size=1, tolerance=.01) -> Match:
    """Search instantiated integer-width models; candidate steps are independent evidence."""
    rows=[]
    steps_iter=iter(observed_steps)
    for widths in candidates:
        if isinstance(widths,int): widths=(widths,)
        steps=next(steps_iter)
        model,flops,params,steps=build_candidate(architecture,input_dim,output_dim,tuple(widths),observed_steps=steps,experts=experts,top_k=top_k,batch_size=batch_size)
        fd=abs(flops-target.active_flops)/max(1,target.active_flops); pd=abs(params-target.trainable_params)/max(1,target.trainable_params)
        feasible=steps==target.steps and fd<=tolerance and pd<=tolerance
        rows.append(Match(architecture,tuple(widths),flops,params,steps,fd,pd,feasible))
    if not rows: raise ValueError('candidate set is empty')
    try: next(steps_iter)
    except StopIteration: pass
    else: raise ValueError('more observed step counts than candidates')
    return min(rows,key=lambda m:(not m.feasible,max(m.flop_deviation,m.param_deviation),m.flop_deviation+m.param_deviation,m.widths))

def matching_diagnostics(matches: Iterable[Match]):
    return [m.__dict__ for m in matches]
