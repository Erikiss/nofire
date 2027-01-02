import pytest
import torch
from torch.nn import functional as F

from dauerfeuer.zug_braille import (
    ARMS, B, BITS, CELL, K, LETTERS, PAIRS, R, WIDTH, Braille, data, geometry,
    intervention_split, metrics,
)


def test_braille_alphabet_and_heldout_pairs():
    assert len(ARMS) == 11
    assert LETTERS.unique().numel() == 26
    assert LETTERS[[0, 22, 25]].tolist() == [1, 58, 53]  # a w z
    assert len(PAIRS) == 72
    corpus = data(0)
    assert corpus.x.shape == (8000, 20)
    assert len(corpus.heldout) == 18
    assert not ({tuple(w) for w in corpus.x[:, 1:].tolist()}
                & {tuple(w) for w in corpus.test_x[:, 1:].tolist()})
    reserved = set(map(tuple, corpus.heldout.tolist()))
    for x, y in [(corpus.x, corpus.y), (corpus.test_x, corpus.test_y)]:
        assert (y[:, 0] == -100).all()
        b, k = x[:, 0] == B, x[:, 0] == K
        assert torch.equal(y[k, 1:], x[k, 1:])
        assert torch.equal(y[b, 1:], LETTERS[x[b, 1:]] + CELL)
        seen = set()
        for dot in range(6):
            keep = x[:, 0] == R + dot
            source = x[keep, 1:]
            target = y[keep, 1:]
            assert torch.equal(target - CELL, LETTERS[source] + (1 << dot))
            seen.update((int(letter), dot) for letter in source.unique())
        assert seen.isdisjoint(reserved)
        assert seen | reserved == set(map(tuple, PAIRS.tolist()))
    letters = corpus.probe_x[torch.arange(len(corpus.probe_pos)), corpus.probe_pos]
    dots = corpus.probe_x[:, 0] - R
    pairs, counts = torch.stack([letters, dots], dim=1).unique(dim=0, return_counts=True)
    assert set(map(tuple, pairs.tolist())) == reserved and (counts == 64).all()
    assert torch.equal(corpus.probe_y - CELL, LETTERS[letters] + (1 << dots))


def test_hard_readout_and_pull():
    model = Braille("hard")
    h = torch.randn(3, WIDTH)
    logits = model.readout(h)
    expected = model.norm(h) @ model.u.T
    assert torch.allclose(logits[:, CELL:B], expected[:, :1] + expected[:, 1:] @ BITS.T.float(),
                          atol=1e-6)
    x = torch.randint(26, (2, 20))
    y = torch.full_like(x, -100)
    y[0, 1] = CELL + 5
    y[1, 2] = 3
    h = model(x)
    ce = F.cross_entropy(model.readout(h).flatten(0, 1), y.flatten())
    pull = F.mse_loss(h[0, 1], model.u[0] + model.u[1] + model.u[3], reduction="sum")
    assert torch.allclose(model.loss(x, y, 10), ce + 10 * pull)
    model.loss(x, y, 0).backward()
    assert model.u.grad.norm() > 0
    assert model.output.weight.grad[CELL:B].count_nonzero() == 0


def test_fixed_sham_code_and_known_additivity():
    shuffled = Braille("sham").code
    code = Braille().code
    assert torch.equal(shuffled, Braille("sham").code)
    assert not torch.equal(code, shuffled)
    assert torch.equal(shuffled.unique(dim=0), code.unique(dim=0))
    labels = torch.arange(64).repeat_interleave(4)
    directions = torch.randn(7, WIDTH, dtype=torch.double)
    for matrix, additive in [(code, True), (shuffled, False)]:
        _, r2, lookup = geometry(matrix[labels].double() @ directions, labels, 14)
        assert lookup == pytest.approx(1.)
        if additive:
            assert r2 == pytest.approx(1.)
        else:
            assert r2 < .5


def test_pc_metrics_in_double():
    corpus = data(17, pc=True)
    assert set(corpus.x[:, 0].tolist()) == {B, K}
    assert len(corpus.heldout) == 0
    result = metrics(Braille().double(), corpus, 17)
    assert len(result["pull"]) == 21 and result["observed_cells"] == 26
    assert "R" not in result and "kaleidoscope" not in result


def test_masked_mode_attention_matches_two_key_softmax():
    model = Braille(aligned=True).double()
    block = model.blocks[0]
    h = torch.randn(2, 20, WIDTH, dtype=torch.double, requires_grad=True)
    q, k, v = block.qkv(block.ln1(h)).view(2, 20, 3, 8, 8).permute(2, 0, 3, 1, 4)
    mask = torch.eye(20, dtype=torch.bool)
    mask[:, 0] = True
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = h + block.out(ref.transpose(1, 2).reshape_as(h))
    actual = block.attend(h)
    torch.testing.assert_close(actual, ref)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, h, upstream)[0],
                               torch.autograd.grad(ref, h, upstream)[0])


@pytest.mark.parametrize("seed", range(5))
def test_intervention_split(seed):
    d = data(seed)
    fit, test = intervention_split(d.heldout, seed)
    assert len(fit) == len(test) == 36
    assert len(torch.cat([fit, test]).unique(dim=0)) == 72
    assert fit[:, 1].unique().numel() == test[:, 1].unique().numel() == 6
    assert set(map(tuple, d.heldout.tolist())) <= set(map(tuple, test.tolist()))
    for letter, dot in fit:
        target = CELL + (LETTERS[letter] | (1 << dot))
        assert (d.test_y == target).any()


@pytest.mark.parametrize("empty", (True, False))
def test_fixed_shape_pull_matches_cpu_values_and_gradients(empty):
    from dauerfeuer.zug_braille import _masked_pull

    labels = torch.tensor([[-100, 4, CELL, B - 1, B], [K, CELL + 5, CELL + 5, 0, -100]])
    if empty:
        labels.fill_(0)
    h = torch.randn(*labels.shape, WIDTH, dtype=torch.double, requires_grad=True)
    prototypes = torch.randn(64, WIDTH, dtype=torch.double, requires_grad=True)
    values = _masked_pull(h, labels, prototypes)
    cells = (labels >= CELL) & (labels < B)
    expected = (h[cells] - prototypes[labels[cells] - CELL]).square().sum() / max(1, int(cells.sum()))
    torch.testing.assert_close(values, expected)
    for actual, reference in zip(torch.autograd.grad(values, (h, prototypes)),
                                 torch.autograd.grad(expected, (h, prototypes))):
        torch.testing.assert_close(actual, reference)


def test_cuda_requested_but_unavailable(monkeypatch, tmp_path):
    from dauerfeuer import zug_braille

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["zug_braille", "--device", "cuda", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        zug_braille.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_short_training_keeps_evaluation_on_cpu(monkeypatch, device):
    from dauerfeuer import zug_braille

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    corpus = data(0)
    corpus.x, corpus.y = corpus.x[:32], corpus.y[:32]
    monkeypatch.setattr(zug_braille, "data", lambda seed: corpus)

    def check_metrics(model, sample, seed):
        assert model.u.device.type == sample.test_x.device.type == "cpu"
        return {"finite": torch.isfinite(model(sample.x)).all().item()}

    monkeypatch.setattr(zug_braille, "metrics", check_metrics)
    result = zug_braille.fit("hard", 10, 0, device)
    assert result["finite"] and result.get("device", "cpu") == device
