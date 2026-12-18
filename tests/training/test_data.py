"""SAT training must exclude evaluation records even when IDs or formatting differ."""
from embedded_programs.training.text_pools import disjoint_sat_train, sat_pool_overlap


def record(id, conditions):
    return {"id": id, "raw": {"conditions": conditions}}


def test_overlap_detects_ids_and_normalized_condition_sets_without_labels():
    evaluation = [record("eval-1", ["1. The light is on.", "2. The door is shut."])]
    training = [record("copy", ["2) THE DOOR IS SHUT.", "1) The  light is on."]),
                record("eval-1", ["Unrelated sentence."]),
                record("safe", ["The light is off."])]
    kept, audit = disjoint_sat_train(training, evaluation)
    assert [row["id"] for row in kept] == ["safe"]
    assert audit["removed_train_rows"] == 2
    assert audit["shared_ids"] == ["eval-1"]
    assert audit["shared_condition_sets"] == 1
    clean = sat_pool_overlap(kept, evaluation)
    assert clean["shared_ids"] == []
    assert clean["shared_condition_sets"] == 0


def test_dev_split_removes_repeated_conditions_from_training():
    from embedded_programs.training.text_pools import split_sat_train_dev

    rows = [record(str(i), [f"1. Condition {i // 2}."]) for i in range(12)]
    train, dev, audit = split_sat_train_dev(rows, validation_size=3, seed=0)
    assert len(dev) == 3
    assert sat_pool_overlap(train, dev)["shared_condition_sets"] == 0
    assert audit["removed_train_rows"] > 0
    again = split_sat_train_dev(rows, validation_size=3, seed=0)
    assert (train, dev) == again[:2]
