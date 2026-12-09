import torch
from bhna.iia import calibrate_pair, run_iia
from bhna.data import apply_op


def adapters():
    def producer(op,x,p): return apply_op(op,x,p)
    def consumer(pair,iface,x,pa,pb): return apply_op(pair[1],iface,pb)
    def bypass(pair,base,donor,x,pa,pb): return base
    return producer,consumer,bypass


def fixture():
    pairs=[(0,1)]; x1=torch.tensor([[.2,.3,.4,.5]]); x2=torch.tensor([[.8,.5,.2,.1]])
    pa=torch.tensor([[.1,.2,.3,.4]]); pb=torch.tensor([[.2,.1,.3,.2]])
    prod,cons,_=adapters(); pred=cons((0,1),prod(0,x1,pa),x1,pa,pb)
    ex={'0,1':{'x1':x1,'x2':x2,'p_a':pa,'p_b':pb,'stream_id':'eval-7'}}
    cal={'0,1':{'x1':x1.repeat(3,1),'p_a':pa.repeat(3,1),'p_b':pb.repeat(3,1),'stream_id':'cal-9'}}
    return pairs,cal,ex


def test_runner_positive_and_inert_bypass_controls():
    pairs,cal,ex=fixture(); prod,cons,bypass=adapters()
    positive=run_iia(pairs,cal,ex,prod,cons,seed=4)
    negative=run_iia(pairs,cal,ex,prod,cons,seed=4,control=bypass)
    assert positive['mean_iia']==1.0
    assert negative['mean_iia']==0.0
    assert positive['stream_ids']=={'calibration':'cal-9','evaluation':'eval-7'}


def test_pair_calibration_is_quantile():
    assert calibrate_pair(torch.tensor([0.,1.,2.,3.]))['95'] > 2.8


def test_runner_rejects_duplicate_and_shared_streams():
    import pytest
    pairs,cal,ex=fixture(); prod,cons,_=adapters()
    with pytest.raises(ValueError,match='duplicate'):
        run_iia(pairs+pairs,cal,ex,prod,cons)
    ex['0,1']['stream_id']='cal-9'
    with pytest.raises(ValueError,match='streams'):
        run_iia(pairs,cal,ex,prod,cons)


def test_aggregate_requires_all_seed_pair_cells():
    import pytest
    from bhna.iia import aggregate_iia
    expected=[(a,b) for a in range(6) for b in range(6) if a!=b and (b-a)%6 in (2,3,4,5)]
    runs=[{'seed':s,'pairs':[{'pair':list(pair),'success_by_percentile':{'95':1.0}} for pair in expected]} for s in range(5)]
    assert aggregate_iia(runs)['mean_iia']==1.0
    with pytest.raises(ValueError): aggregate_iia(runs[:4])
    runs[0]['pairs'].pop()
    with pytest.raises(ValueError): aggregate_iia(runs)
