import pytest

from marl_agent_lab.splits import TEST_SCENARIOS, split_scenarios, load_splits


def test_splits_are_deterministic_and_exhaustive():
    pool = list(TEST_SCENARIOS) + [f"extra_{i}" for i in range(71)]
    splits = split_scenarios(pool)
    assert splits == split_scenarios(list(reversed(pool)))
    assert {k: len(v) for k, v in splits.items()} == {"train": 61, "validation": 10, "test": 20}
    assert set(splits["test"]) == set(TEST_SCENARIOS)
    assert set().union(*map(set, splits.values())) == set(pool)
    assert sum(map(len, splits.values())) == len(pool)


def test_split_rejects_duplicates_and_missing_test_scenarios():
    with pytest.raises(ValueError, match="unique"):
        split_scenarios(list(TEST_SCENARIOS) + [TEST_SCENARIOS[0]])
    with pytest.raises(ValueError, match="missing"):
        split_scenarios(list(TEST_SCENARIOS)[1:])


def test_split_rejects_too_few_validation_candidates():
    with pytest.raises(ValueError, match="not enough"):
        split_scenarios(TEST_SCENARIOS)


def test_stored_splits_match_deterministic_selection():
    from pathlib import Path
    from scripts.run_baseline import select_scenarios
    _, candidates = select_scenarios(68)
    data_dir = Path(__file__).resolve().parents[1] / "data"
    assert load_splits(data_dir, candidates) == split_scenarios(candidates)


def test_loading_rejects_overlap(tmp_path):
    import json
    for name, values in {"train": ["a"], "validation": ["a"], "test": ["b"]}.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "scenarios.json").write_text(json.dumps(values))
    with pytest.raises(ValueError, match="duplicate"):
        load_splits(tmp_path, ["a", "b"])
