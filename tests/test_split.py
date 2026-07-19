from src.stage2_preprocessing.split_dataset import stratified_split


def test_stratified_split_ratios():
    stems = [f"img_{i}" for i in range(100)]
    labels = [i % 5 for i in range(100)]
    splits = stratified_split(stems, labels, (0.7, 0.2, 0.1), seed=42)
    total = sum(len(v) for v in splits.values())
    assert total == 100
    assert 65 <= len(splits["train"]) <= 75
    assert 15 <= len(splits["val"]) <= 25
    assert 5 <= len(splits["test"]) <= 15
    # no overlap
    all_stems = splits["train"] + splits["val"] + splits["test"]
    assert len(all_stems) == len(set(all_stems))
