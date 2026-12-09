import torch
from bhna.anchor import CanonicalInterfaceAnchor, RelativeRepresentations


def test_canonical_anchor_properties_and_state_roundtrip():
    a = CanonicalInterfaceAnchor(seed=17)
    b = CanonicalInterfaceAnchor(seed=17)
    assert torch.allclose(a.Q.T @ a.Q, torch.eye(64), atol=1e-6)
    assert torch.equal(a.Q, b.Q)
    assert not any(p.requires_grad for p in a.parameters())
    x = torch.randn(5, 64, requires_grad=True)
    y = a(x); y.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    restored = CanonicalInterfaceAnchor(seed=99)
    restored.load_state_dict(a.state_dict())
    assert torch.equal(a(x.detach()), restored(x.detach()))


def test_relative_representation_rotated_reference_invariance():
    encoder = RelativeRepresentations.from_seed(seed=3)
    x = torch.randn(8, 64)
    q, _ = torch.linalg.qr(torch.randn(64, 64))
    rotated = RelativeRepresentations(encoder.references @ q)
    assert torch.allclose(encoder(x), rotated(x @ q), atol=1e-5)
    x.requires_grad_(); encoder(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    clone = RelativeRepresentations.from_seed(seed=3)
    assert torch.equal(encoder.references, clone.references)
    clone.load_state_dict(encoder.state_dict())
    assert torch.equal(encoder(x.detach()), clone(x.detach()))
