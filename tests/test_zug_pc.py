"""CPU checks of local errors, residual precision and gradient controls."""

import pytest
import torch

from dauerfeuer import zug_pc as pc


@pytest.fixture
def batch():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(2)
            model = pc.Braille().double()
            ids = torch.randint(26, (2, 20))
            ids[:, 0] = torch.tensor([90, 91])
            y = ids.clone()
            y[0, 1:] += 26
            y[:, 0] = -100
            yield model, ids, y
    finally:
        torch.set_num_threads(threads)


def test_gain_and_residual_scales():
    x = torch.ones(2, 2, 3, dtype=torch.double)
    gains = torch.tensor([2., 3.], dtype=x.dtype).view(2, 1, 1)
    torch.testing.assert_close(pc._gain(lambda z: gains * z, x), gains)
    assert pc._precisions([1., 2., 3., 2., 1., 1.]) == [784., 196., 16., 4., 4., 1.]


@pytest.mark.parametrize("balanced", [False, True])
def test_local_gradients_equal_explicit_energy_at_frozen_state(batch, balanced):
    model, ids, target = batch
    free = pc._free(model, ids)
    torch.testing.assert_close(free[-1], model(ids), rtol=0., atol=0.)
    pi = pc._equilibrate(model, ids, free)[0] if balanced else None
    beta = .05
    assert list(pc._relax(model, ids, target, free, beta, (6,), pi)) == [6]
    actual = pc._gradients(model)
    model.zero_grad(set_to_none=True)
    if pi is None:
        pi = [1.] * len(free)

    def energy(states):
        a0 = model.blocks[0].attend(model.embed(ids))
        pred = pc._predict(model, a0, states)
        return sum(.5 * (p * (x - y).square()).sum() for x, y, p in zip(states, pred, pi))

    v = [torch.zeros_like(x) for x in free]
    x = [a.clone().requires_grad_() for a in free]
    for _ in range(6):
        grad = torch.autograd.grad(energy(x) + beta * len(x[0]) * pc._cost(model, x[-1], target), x)
        with torch.no_grad():
            for a, g, p, velocity in zip(x, grad, pi, v):
                if balanced:
                    velocity.mul_(pc.MOMENTUM).sub_(pc.STEP * g / p)
                    a.add_(velocity)
                else:
                    a.sub_(.0175 * g)
    (energy([a.detach() for a in x]) / (beta * len(ids))).backward()
    torch.testing.assert_close(actual, pc._gradients(model), atol=1e-10, rtol=1e-9)


def test_initial_cosine_and_unreached_input(batch):
    model, ids, target = batch
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    row = pc.probe(model, ids, target, epoch=0)
    assert set(row["cosine"]) == set(pc.ARMS) - {"bp"}
    assert row["cosine"]["balanced"]["all"] > .99
    assert row["cosine"]["full3"]["input"] is None
    assert row["cosine"]["small6"]["input"] is not None
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name])


def test_resume_and_parallel_claim(tmp_path, monkeypatch):
    import fcntl

    path = tmp_path / "small6_2.tmp"
    calls = []

    def fake_train(seed, arm, sequences, epochs):
        calls.append(seed)
        return dict(seed=seed, arm=arm, sequences=sequences, epochs=epochs)

    monkeypatch.setattr(pc, "train", fake_train)
    with path.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        pc.run(tmp_path, 2, "small6", 512, 5)
        assert not calls
    path.write_text("failed partial run")
    pc.run(tmp_path, 2, "small6", 512, 5)
    assert not path.exists()
    pc.run(tmp_path, 2, "small6", 512, 5)
    assert calls == [2]
    with pytest.raises(ValueError, match="Different run"):
        pc.run(tmp_path, 2, "small6", 8000, 8)
