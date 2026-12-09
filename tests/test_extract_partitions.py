import torch
from bhna.extract import partition_masks


def test_partitions_cover_with_expected_sizes_and_repeat_by_seed():
    profiles = torch.randn(160, 6, generator=torch.Generator().manual_seed(12))
    for method in ("activation", "whitened", "random"):
        a = partition_masks(profiles, method, 7)
        b = partition_masks(profiles, method, 7)
        assert {k: int(v.sum()) for k, v in a.items()} == {"U": 64, "G1": 48, "G2": 48}
        assert torch.stack(list(a.values())).sum(0).eq(1).all()
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_whitened_accepts_full_rank_correlated_profiles():
    generator = torch.Generator().manual_seed(202)
    base = torch.randn((160, 6), generator=generator, dtype=torch.float64)
    mixing = torch.tensor([[1., .8, .2, 0., 0., 0.], [.2, 1., .5, .1, 0., 0.], [0., .4, 1., .6, .1, 0.], [0., 0., .3, 1., .7, .1], [.1, 0., 0., .4, 1., .5], [.2, .1, 0., 0., .3, 1.]], dtype=torch.float64)
    profiles = base @ mixing
    covariance = torch.cov(profiles.T)
    assert torch.linalg.matrix_rank(covariance) == 6
    masks = partition_masks(profiles, "whitened", 19)
    assert {k: int(v.sum()) for k, v in masks.items()} == {"U": 64, "G1": 48, "G2": 48}
    assert torch.stack(list(masks.values())).sum(0).eq(1).all()
