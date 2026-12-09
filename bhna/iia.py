"""Interchange intervention accuracy utilities for ordered composition pairs."""
from __future__ import annotations
import json
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping
import torch
from .data import apply_op


def calibrate_pair(errors: torch.Tensor, percentiles=(50, 75, 90, 95, 99)) -> dict:
    e = torch.as_tensor(errors, dtype=torch.float64).reshape(-1)
    if not len(e) or not torch.isfinite(e).all(): raise ValueError("calibration errors must be nonempty and finite")
    return {str(p): float(torch.quantile(e, p / 100).item()) for p in percentiles}


def score_interventions(prediction: torch.Tensor, target_donor: torch.Tensor, target_base: torch.Tensor, tau: float) -> dict:
    d_donor=torch.linalg.vector_norm(prediction-target_donor,dim=-1)
    d_base=torch.linalg.vector_norm(prediction-target_base,dim=-1)
    return {"success":(d_donor<=tau)&(d_donor<d_base),"donor_distance":d_donor,"base_distance":d_base}


def oracle_composition(x, op_a, p_a, op_b, p_b):
    return apply_op(op_b, apply_op(op_a,x,p_a),p_b)


def run_iia(pairs: Iterable[tuple[int,int]], calibration: Mapping, examples: Mapping,
            producer: Callable, consumer: Callable, *, percentiles=(50,75,90,95,99), seed=None,
            control=None) -> dict:
    """Adapters: producer(op, x, p_a)->interface; consumer(pair, interface, x, p_a, p_b)->prediction.

    Each pair's calibration entry supplies independent x1, p_a, p_b and unintervened predictions;
    examples supplies paired x1/x2 and fixed p_a/p_b. Oracle targets are computed here.
    """
    pairs=list(pairs)
    if len(set(pairs)) != len(pairs): raise ValueError("duplicate ordered pairs")
    if not pairs: raise ValueError("pairs must be nonempty")
    cal_ids={v.get("stream_id") for v in calibration.values()}
    eval_ids={v.get("stream_id") for v in examples.values()}
    if len(cal_ids)!=1 or len(eval_ids)!=1 or None in cal_ids or None in eval_ids or "" in cal_ids or "" in eval_ids:
        raise ValueError("calibration and evaluation require distinct nonempty stream ids")
    if cal_ids == eval_ids: raise ValueError("calibration and evaluation streams must differ")
    rows=[]
    for a,b in pairs:
        key=f"{a},{b}"; c=calibration[key]; ex=examples[key]
        if key not in examples: raise ValueError(f"missing evaluation examples for pair {key}")
        cal_target=oracle_composition(c["x1"],a,c["p_a"],b,c["p_b"])
        cal_iface=producer(a,c["x1"],c["p_a"])
        cal_prediction=consumer((a,b),cal_iface,c["x1"],c["p_a"],c["p_b"])
        cal_errors=torch.linalg.vector_norm(cal_prediction-cal_target,dim=-1)
        taus=calibrate_pair(cal_errors,percentiles)
        x1,x2,pa,pb=ex["x1"],ex["x2"],ex["p_a"],ex["p_b"]
        base_iface=producer(a,x1,pa); donor_iface=producer(a,x2,pa)
        base_pred=consumer((a,b),base_iface,x1,pa,pb)
        swapped_pred=(control((a,b),base_pred,donor_iface,x1,pa,pb) if control else consumer((a,b),donor_iface,x1,pa,pb))
        target_base=oracle_composition(x1,a,pa,b,pb); target_donor=oracle_composition(x2,a,pa,b,pb)
        scores={str(p):score_interventions(swapped_pred,target_donor,target_base,taus[str(p)]) for p in percentiles}
        rows.append({"pair":[a,b],"calibration":taus,"success_by_percentile":{p:float(s["success"].double().mean()) for p,s in scores.items()},
                     "donor_distance":scores["95"]["donor_distance"].tolist(),"base_distance":scores["95"]["base_distance"].tolist()})
    macro=sum(r["success_by_percentile"]["95"] for r in rows)/len(rows) if rows else float("nan")
    return {"pairs":rows,"mean_iia":macro,"macro_pair_iia":macro,"seed":seed,
            "stream_ids":{"calibration":next(iter(calibration.values())).get("stream_id"),"evaluation":next(iter(examples.values())).get("stream_id")}}


def run_controls(positive_runner, bypass_runner, *args, **kwargs):
    """Exercise both controls through identical runner/data paths; bypass keeps base output."""
    positive=positive_runner(*args,**kwargs)
    negative=bypass_runner(*args,**kwargs)
    if positive["mean_iia"] != 1.0 or negative["mean_iia"] != 0.0:
        raise AssertionError("IIA causal controls failed")
    return {"positive":positive,"negative_bypass":negative}


def write_heatmap(result: dict, results_dir: str | Path, *, name="iia") -> tuple[Path,Path]:
    out=Path(results_dir); out.mkdir(parents=True,exist_ok=True); jp=out/f"{name}.json"
    jp.write_text(json.dumps(result,indent=2)+"\n")
    rows=result["pairs"]; n=max((max(r["pair"]) for r in rows),default=-1)+1
    matrix=[[None]*n for _ in range(n)]
    for r in rows: matrix[r["pair"][0]][r["pair"][1]]=r["success_by_percentile"]["95"]
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(); im=ax.imshow([[float("nan") if v is None else v for v in row] for row in matrix],vmin=0,vmax=1)
    fig.colorbar(im,ax=ax,label="IIA @ 95th percentile"); ax.set_xlabel("consumer op"); ax.set_ylabel("producer op")
    pp=out/f"{name}.png"; fig.savefig(pp); plt.close(fig); return jp,pp


def aggregate_iia(seed_results: Iterable[dict]) -> dict:
    """Require seeds 0..4 and all 24 distinct ordered held-out pairs per seed."""
    results=list(seed_results)
    if sorted(r.get("seed") for r in results) != list(range(5)):
        raise ValueError("exactly one result for each seed 0..4 is required")
    expected={(a,b) for a in range(6) for b in range(6) if a!=b and (b-a)%6 in (2,3,4,5)}
    by_seed={}
    for result in results:
        pairs=[tuple(row["pair"]) for row in result.get("pairs",[])]
        if len(pairs)!=24 or len(set(pairs))!=24 or set(pairs)!=expected:
            raise ValueError(f"seed {result['seed']} must contain the complete 24 held-out pairs")
        by_seed[result["seed"]]=sum(row["success_by_percentile"]["95"] for row in result["pairs"])/24
    return {"seed_macro_iia":by_seed,"mean_iia":sum(by_seed.values())/5,"pair_count":24,"seeds":list(range(5))}
