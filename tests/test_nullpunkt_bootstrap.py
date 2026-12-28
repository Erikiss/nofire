"""Document bootstrap order statistics against explicit token replication."""

import numpy as np
import pytest

from dauerfeuer.nullpunkt_bootstrap import median_tail


@pytest.mark.parametrize("shape", [(1, 1), (3, 33), (4, 64), (7, 53), (23, 1025)])
def test_order_statistics_with_repeated_and_omitted_documents(shape):
    rng = np.random.default_rng(123)
    docs, _ = shape
    counts = np.vstack([np.ones(docs, dtype=int), docs * np.eye(docs, dtype=int),
                        rng.multinomial(docs, np.full(docs, 1 / docs), size=50)])
    # Include ties, signed values, negative upper tails and distinct real-valued ranks.
    for values in (rng.integers(-9, 0, size=shape), rng.normal(size=shape)):
        median, tail = median_tail(values, counts)
        expected = []
        for row in counts:
            tokens = np.repeat(values, row, axis=0).ravel()
            k = int(np.ceil(tokens.size * 0.01))
            expected.append((np.median(tokens), np.sort(tokens)[-k:].sum() / tokens.size))
        np.testing.assert_allclose(np.column_stack([median, tail]), expected, atol=1e-14)


def test_cutoffs_can_split_a_tie_or_span_an_omitted_block():
    values = np.repeat([[5.], [2.], [-1.], [-3.]], 128, axis=1)
    median, tail = median_tail(values, [[1, 0, 0, 3], [2, 0, 0, 2]])
    np.testing.assert_array_equal(median, [-3., 1.])
    np.testing.assert_array_equal(tail, [30 / 512, 30 / 512])


@pytest.mark.parametrize("counts", [[[2, 1]], [[-1, 3]], [[0.5, 1.5]], [[2]], [1, 1]])
def test_reject_invalid_document_counts(counts):
    with pytest.raises(ValueError, match="multiplicities"):
        median_tail(np.zeros((2, 8)), counts)


def test_reject_nonfinite_token():
    with pytest.raises(ValueError, match="finite"):
        median_tail([[np.nan]], [[1]])
