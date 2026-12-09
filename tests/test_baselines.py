import torch
from bhna.baselines import (DenseFFN, ConventionalMoE, DropUpcyclingMoE, AdapterFusion,
    FrozenSubstrateExpansion, TopDownControl, BudgetTarget, integer_budget_search)

def test_baselines_are_trainable_and_shapes():
    x=torch.randn(3,5)
    models=[DenseFFN(5,7,2),ConventionalMoE(5,7,2,3),AdapterFusion(5,7,2),FrozenSubstrateExpansion(DenseFFN(5,7,2),4)]
    models += [DropUpcyclingMoE.from_dense(DenseFFN(5,7,2),3)]
    for model in models:
        y=model(x); assert y.shape==(3,2); y.sum().backward()
        assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(not p.requires_grad for p in models[3].base.parameters())

def test_top_down_and_budget_search():
    assert TopDownControl(8,3,6,2)(torch.randn(4,8),torch.randn(4,3)).shape==(4,2)
    m=integer_budget_search('dense',[(4,),(8,)],BudgetTarget(200,100,40),input_dim=5,output_dim=2,observed_steps=[39,40])
    assert not m.feasible and m.widths==(8,) and m.steps==40
    bad=integer_budget_search('dense',[(8,)],BudgetTarget(200,100,40),input_dim=5,output_dim=2,observed_steps=[39])
    assert not bad.feasible and bad.steps==39

def test_candidate_counts_come_from_models():
    m=integer_budget_search('moe',[(7,)],BudgetTarget(1000,1000,5),input_dim=5,output_dim=2,observed_steps=[5],experts=4,top_k=1)
    assert m.active_flops==2*(5*4 + 5*7 + 7*2)

def test_sparse_routing_and_drop_upcycling_break_symmetry():
    moe=ConventionalMoE(5,7,2,experts=4,top_k=1)
    seen=[]
    for e in moe.experts: e.register_forward_hook(lambda *args: seen.append(1))
    assert moe(torch.randn(6,5)).shape==(6,2)
    assert len(seen)<=6 and len(seen)<24
    dense=DenseFFN(5,10,2)
    up=DropUpcyclingMoE.from_dense(dense,experts=3,seed=33,reinit_fraction=.2)
    assert torch.equal(up.experts[0].fc1.weight,dense.fc1.weight)
    assert torch.equal(up.experts[1].fc1.weight[2:],dense.fc1.weight[2:])
    assert not torch.equal(up.experts[1].fc1.weight[:2],dense.fc1.weight[:2])

def test_frozen_pretrained_adapters_and_fixed_topdown_tags():
    dense=DenseFFN(5,7,2); fusion=AdapterFusion.from_pretrained(dense,3)
    assert all(not p.requires_grad for a in fusion.adapters for p in a.parameters())
    assert torch.equal(fusion.adapters[0][0].weight,dense.fc1.weight)
    model=TopDownControl(8,3,6,2,seed=7)
    before=model.fixed_tags.clone(); model(torch.randn(4,8),torch.ones(4,3))
    assert torch.equal(before,model.fixed_tags)
