"""Independent invariants for the new CPU measurements and gates."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dauerfeuer import nullpunkt_laesion_measure as lm
from dauerfeuer import nullpunkt_laesion_stats as ls
from dauerfeuer import nullpunkt_tasks as tasks
from dauerfeuer.entropie_stats import draws
from dauerfeuer.measure import kl_from_logits, pattern_kl64


def test_v5_is_ratio_of_signed_totals_and_excludes_undefined_draws():
    delta = np.array([[[2., -1., 1.]], [[-1., 4., 3.]]])
    weights = draws(2, 100, 0)
    result = ls.sink_summary(delta, ["content"], weights)["all"]
    assert result["share"]["value"] == .25
    assert result["share"]["hi"] == 2.
    assert result["share"]["lo"] == pytest.approx(-1 / 3)
    delta[0] = [1., -2., -1.]
    result = ls.sink_summary(delta, ["content"], weights)["all"]
    assert 0 < result["share"]["n_boot"] < 100
    delta[1] = [0., 0., 0.]
    assert ls.sink_summary(delta, ["content"], weights)["all"]["share"] is None
    delta[1, 0, 2] += .01
    with pytest.raises(ValueError, match="decomposition"):
        ls.sink_summary(delta, ["content"], weights)


def test_partition_handles_causal_mask_and_underflow():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, 3, 4, 4, generator=rng)
    p, q = [v.masked_fill(torch.ones(4, 4).triu(1).bool(), -torch.inf) for v in (x, -x)]
    q[:, :, -1, 0] = -10000
    part = lm.partition(p, q)
    assert torch.isfinite(part).all()
    torch.testing.assert_close(part[..., 2], pattern_kl64(p, q).mean(-1))
    assert (part[..., 0] > part[..., 1]).all()


def test_common_dose_both_directions_and_no_sparse_activity():
    d = torch.tensor([[3., 4.], [1., 0.], [7., 1.], [0., 0.]])
    s = torch.tensor([[0., -1.], [0., 2.], [0., 0.], [2., 3.]])
    a, b, want, common = lm.matched_steps(d, s)
    assert common.flatten().tolist() == [1., 1., 0., 0.]
    assert want[0] == 5
    torch.testing.assert_close(a, torch.tensor([[.6, .8], [1., 0.], [0., 0.], [0., 0.]]))
    torch.testing.assert_close(b, torch.tensor([[0., -1.], [0., 1.], [0., 0.], [0., 0.]]))


def test_sweeps_and_both_dose_pairs_on_real_folded_side():
    from dauerfeuer.neurons import FoldedQK, FoldedSide

    side = FoldedSide(W=torch.eye(2)[None], b=torch.zeros(1, 2), dec=torch.eye(2)[None])
    a2 = FoldedQK(side, side)
    x = torch.tensor([[[1., 2.], [3., 0.]]])
    grid = SimpleNamespace(a2=a2, masks=dict.fromkeys(lm.SIDES, torch.tensor([[True, False]])),
                           means=dict.fromkeys(lm.SIDES, torch.tensor([[4., 0.]])))
    audit = {}
    stages = dict(lm.interventions(grid, a2, x, audit, torch.ones(1, 2, dtype=torch.bool)))
    for i in range(2):
        assert torch.equal(stages["A2"][i], stages["alpha_1"][i])
        assert stages["0"][i][0, 0, 0].tolist() == [0., 2.]
        assert stages["1"][i][0, 0, 0].tolist() == [4., 2.]
        assert stages["alpha_2"][i][0, 0, 0].tolist() == [2., 2.]
        assert stages["0.5"][i][0, 0, 0].tolist() == [2., 2.]
        for k in lm.MATCH:
            steps = [(stages["A2"][i] - stages[p + k][i]).norm(dim=-1) for p in ("dense_", "sparse_")]
            torch.testing.assert_close(*steps)
    result = lm.audit_result(audit)
    assert result["0_q"]["fraction"] == .1
    assert result["1_k"]["unavailable"] == 1
    assert result["1_k"]["reduced"] == 2


def test_score_uses_only_answer_queries_and_first_subtoken():
    rows = [([1, 2], [3, 4], []), ([3], [2], [])]
    block, mask, targets, part = next(tasks.batches(rows, 2, "cpu"))
    assert block.tolist() == [[1, 2, 3], [3, 0, 0]]
    assert mask.tolist() == [[False, True, True], [True, False, False]]
    logits = torch.zeros(2, 3, 5)
    logits.scatter_(-1, targets[:, :, None], 1.)
    logits[0, 2, 0] = 2
    logits[~mask] = 100.
    logits[1, -1, -1] = 999.
    ref = torch.zeros_like(logits)
    out = lm.score_answers(ref, logits, mask, targets, part)
    assert out["exact"].tolist() == [0., 1.]
    kn = kl_from_logits(ref, logits).numpy()
    assert out["kn"] == pytest.approx([kn[0, 1:].mean(), kn[1, 0]])
    assert out["first_kn"] == pytest.approx([kn[0, 1], kn[1, 0]])
    torch.testing.assert_close(lm.next_nll(logits, block), -logits[:, :-1].double().log_softmax(-1)
                               .gather(-1, block[:, 1:, None]).squeeze(-1))


@pytest.mark.parametrize("text,label", [
    ("Ich mag das", "de"), ("We like the", "en"), ("Ich like the ", "mixed"),
    ("I lik", "unknown"), ("Ich Ich ", "unknown"), ("日本語", "unknown")])
def test_unforced_language_abstains(text, label):
    assert tasks.classify(text) == label


def test_no_gold_or_post_eos_leakage_in_free_generation():
    class Tokenizer:
        eos_token_id = 7

        def decode(self, ids, **kwargs):
            assert ids == [3, 4]
            return "Ich mag das "

    seen = []

    def forward(block):
        seen.append(block[0].tolist())
        y = torch.zeros(*block.shape, 10)
        y[..., [3, 4, 7, 2, 2, 2, 2, 2][len(seen) - 1]] = 1
        return y

    labels = tasks.generate([([5], [9], [6])], Tokenizer(), forward, "cpu", 2)
    assert seen[:3] == [[5], [5, 3], [5, 3, 4]]
    assert labels.tolist() == ["de"]


def test_screen_never_reads_second_split_and_weak_seed_excludes():
    def forward(input_ids, use_cache):
        assert (input_ids == 1).all()
        return SimpleNamespace(logits=torch.tensor([[[0., 1.]]]).expand(len(input_ids), 1, -1))

    rows = [([1], [1], [])] * tasks.N + [([99], [0], [])] * tasks.N
    item = tasks.screen({"copy": rows}, forward, "cpu", 8,
                        lambda x: [("A2_0", torch.zeros(len(x), 1, 2))])["copy"]
    assert item == {"n": 30, "keep": False, "hits": {"native": 30, "A2_0": 0}}
    assert tasks.gate({"a": [1] * 8 + [0] * 22})["keep"]
    assert not tasks.gate({"a": [1] * 7 + [0] * 23})["keep"]


def test_probe_contents_and_minimal_pair():
    for i in range(2 * tasks.N):
        left, right = [tasks.probe(k, i) for k in tasks.LANGUAGE_TASKS]
        assert left.prompt.rsplit("\n", 1)[0] == right.prompt.rsplit("\n", 1)[0]
        assert (left.target, left.other) == (right.other, right.target)
        assert tasks.probe("copy", i).target.upper() == tasks.probe("upper", i).target
    for task in tasks.TASKS:
        assert len({tasks.probe(task, i).prompt for i in range(60)}) == 60
    assert tasks.probe("braille", 0).target == " ⠁⠏⠏⠇⠑"
    assert tasks.probe("fon_hex", 0).target == " " + "tɔn".encode().hex()


def test_switching_pairs_are_within_seed_and_condition_on_intact_success():
    yes = np.array([1., 1., 0., 0.])
    other = np.array([1., 0., 1., 0.])
    tasks_kn = {"A2": dict(first_kn=np.ones(4)), "0": dict(first_kn=np.array([5., 3., 8., 2.]))}
    row = dict(tasks={"stay": tasks_kn}, free={"stay": {
        "A2": dict(en=yes, de=1 - yes), "0": dict(en=1 - other, de=other)}})
    events = ls.switching_events(row)["stay"]["0"]
    assert events["new"].tolist() == [1., 0., 0., 0.]
    assert events["still"].tolist() == [0., 1., 0., 0.]
    weights = np.array([[.25] * 4, [0., 1., 0., 0.]])
    gap = (ls._conditional(events["new_kn"], events["new"], weights)
           - ls._conditional(events["still_kn"], events["still"], weights))
    assert gap[0] == 2 and np.isnan(gap[1])
