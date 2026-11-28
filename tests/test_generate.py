from hybrid_rag.generate import ABSTAIN, build_prompt, is_abstention, parse_citations


def test_parse_citations_keeps_first_use_order_and_dedupes():
    valid, invalid = parse_citations("Yes [D2]. Also [D1][D2]. Wrong [D9].", n_passages=3)
    assert valid == [2, 1]
    assert invalid == ["[D9]"]


def test_parse_citations_ignores_other_brackets():
    assert parse_citations("See [1] and [d2] and D3.", 3) == ([], [])


def test_abstention_matches_with_or_without_full_stop():
    assert is_abstention(ABSTAIN)
    assert is_abstention("  I don't know based on the provided documents  ")
    assert not is_abstention("I don't know, but probably yes [D1].")


def test_prompt_labels_passages_in_order_and_truncates():
    msgs = build_prompt("q?", [("10", "first"), ("20", "x" * 5000)])
    user = msgs[1]["content"]
    assert user.index("[D1]\nfirst") < user.index("[D2]\n")
    assert "x" * 1501 not in user
    assert user.endswith("Question: q?")
