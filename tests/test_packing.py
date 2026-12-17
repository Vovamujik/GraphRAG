import numpy as np
import pytest
import tiktoken

from packing import Packer, fact_hits


@pytest.fixture
def sample():
    docs = [
        {"source": "Daily", "published_at": "2023-10-25T10:00:00", "body": "Full A"},
        {"source": "News", "published_at": "2023-10-26T11:00:00", "body": "Full B"},
    ]
    texts = ["Earlier sentence.", "Main claim.", "“Second source.”", "<|endoftext|>"]
    return Packer(docs, texts, np.array([0, 0, 1, 1])), np.array(
        [[1, 0, -1], [2, 3, -1]]
    )


def test_order_metadata_padding_and_provenance(sample):
    p, selected = sample
    assert p.pack(np.array([1, 0]), selected, depth=4) == (
        "[d1 News 2023-10-26]\n“Second source.”\n<|endoftext|>\n"
        "[d0 Daily 2023-10-25]\nEarlier sentence.\nMain claim.\n"
    )
    assert p.full([1]) == "[d1 News 2023-10-26]\nFull B\n"
    assert p.pack([], selected) == p.pack([1], selected, budget=0) == ""
    selected[1, 0] = 0
    with pytest.raises(ValueError, match="does not belong"):
        p.pack([1], selected)


def test_round_robin_and_exact_budget(sample):
    p, selected = sample
    first_round = p.pack([0, 1], selected)
    assert p.pack([0, 1], selected, 2, p.tokens(first_round)) == first_round
    enc = tiktoken.get_encoding("cl100k_base")
    for budget in range(90):
        context = p.pack([0, 1], selected, 2, budget)
        assert p.tokens(context) == len(enc.encode_ordinary(context)) <= budget
        assert all(
            line.startswith("[d") or line in p.texts for line in context.splitlines()
        )


def test_literal_fact_hits():
    assert fact_hits(
        "Here is\nEvidence.", ["Here is Evidence.", "evidence.", "is\tEvidence"]
    ) == [True, False, False]
