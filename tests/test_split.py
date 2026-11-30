from distill_lab.data import build_split


def test_split_is_deterministic_and_disjoint() -> None:
    prompts = [f"prompt-{i}" for i in range(20)]
    first = build_split(prompts, 8, 4, 4, seed=0)
    second = build_split(list(reversed(prompts)), 8, 4, 4, seed=0)
    assert first == second
    assert len(first["train"]) == 8
    assert len(first["dev"]) == 4
    assert len(first["test"]) == 4
    assert not set(first["train"]) & set(first["dev"])
    assert not set(first["train"]) & set(first["test"])
    assert not set(first["dev"]) & set(first["test"])


def test_split_rejects_oversized_request() -> None:
    try:
        build_split(["a", "b"], 2, 1, 0)
    except ValueError as error:
        assert "requested" in str(error)
    else:
        raise AssertionError("expected ValueError")
