import pytest
import torch
from torch import nn

from bhna.freeze import assert_parent_state, capture_parent_state


def test_whole_parameter_and_partial_row_protection():
    model = nn.Linear(3, 2, bias=False)
    parent = capture_parent_state(model)
    allowed = torch.zeros_like(model.weight, dtype=torch.bool)
    allowed[1] = True
    with torch.no_grad():
        model.weight[1].add_(1)
    assert_parent_state(model, parent, masks={"weight": allowed})
    with torch.no_grad():
        model.weight[0, 0].add_(1)
    with pytest.raises(AssertionError, match="weight"):
        assert_parent_state(model, parent, masks={"weight": allowed})


def test_detects_signed_zero_bit_difference():
    model = nn.Linear(1, 1, bias=False)
    parent = capture_parent_state(model)
    with torch.no_grad():
        model.weight.fill_(0.0)
        parent["weight"].fill_(-0.0)
    with pytest.raises(AssertionError, match="weight"):
        assert_parent_state(model, parent)


@pytest.mark.parametrize("optimizer", [torch.optim.SGD, torch.optim.AdamW])
def test_detects_optimizer_drift(optimizer):
    model = nn.Linear(2, 2, bias=False)
    opt = optimizer(model.parameters(), lr=0.1, weight_decay=0.1)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    opt.step()
    with pytest.raises(AssertionError):
        assert_parent_state(model, capture_parent_state(nn.Linear(2, 2, bias=False)))
