"""Input-only overlap checks for the text-RL comparison pools."""
import re
import random


def condition_key(row) -> tuple[str, ...]:
    """Normalize case, whitespace, numbering and order, keeping the condition wording."""
    return tuple(sorted(" ".join(re.sub(r"^\s*\d+[.)]\s*", "", text).lower().split())
                        for text in row["raw"]["conditions"]))


def sat_pool_overlap(train, evaluation) -> dict:
    """Compare record IDs and whole condition sets; no answer/structure fields are read."""
    ids = {row["id"] for row in train} & {row["id"] for row in evaluation}
    conditions = {condition_key(row) for row in train} & {condition_key(row) for row in evaluation}
    return {"train_rows": len(train), "eval_rows": len(evaluation),
            "shared_ids": sorted(ids), "shared_condition_sets": len(conditions)}


def disjoint_sat_train(train, evaluation):
    """Remove training overlaps, preserving the full evaluation pool unchanged."""
    audit = sat_pool_overlap(train, evaluation)
    ids = {row["id"] for row in evaluation}
    conditions = {condition_key(row) for row in evaluation}
    kept = [row for row in train if row["id"] not in ids and condition_key(row) not in conditions]
    audit.update(removed_train_rows=len(train) - len(kept), kept_train_rows=len(kept))
    return kept, audit


def split_sat_train_dev(rows, *, validation_size=256, seed=0):
    """Hold out rows, then remove their repeated condition sets from training."""
    order = list(rows)
    random.Random(seed).shuffle(order)
    dev = order[:validation_size]
    train, audit = disjoint_sat_train(order[validation_size:], dev)
    return train, dev, audit
