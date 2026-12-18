"""The attention figure must read the same E4B rows and reader as Table 1."""

import json

import pytest
import torch

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.cub.reader import AttributeReadHead
from scripts.eval.cub_attention.attention_sources import build_reader, load_feature_rows


def test_feature_rows_reject_reordered_image_ids(tmp_path):
    root = tmp_path / "cub"
    root.mkdir()
    (root / "images.txt").write_text("1 first.jpg\n2 second.jpg\n")
    (root / "image_class_labels.txt").write_text("1 1\n2 2\n")
    (root / "train_test_split.txt").write_text("1 0\n2 0\n")
    inputs = tmp_path / "test.inputs.jsonl"
    inputs.write_text("".join(json.dumps({"input": {"image_id": i}}) + "\n" for i in (1, 2)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"splits": {"test": {"inputs": {"path": str(inputs)}}}}))
    cache = tmp_path / "test.features.pt"
    torch.save({"hidden": torch.zeros(2, 4, 5), "mask": torch.ones(2, 4, dtype=torch.bool),
                "image_ids": torch.tensor([1, 2])}, cache)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"manifest_sha256": file_digest(manifest),
                                   "features": {"test": {"path": str(cache),
                                                         "sha256": file_digest(cache)}}}))
    config = {"database_root": str(root), "manifest": str(manifest),
              "feature_summary": str(summary)}

    rows, ids, paths = load_feature_rows(config)
    assert rows["hidden"].shape == (2, 4, 5)
    assert ids == [1, 2]
    assert [p.name for p in paths] == ["first.jpg", "second.jpg"]

    reordered = tmp_path / "test_reordered.features.pt"
    torch.save({"hidden": torch.zeros(2, 4, 5), "mask": torch.ones(2, 4, dtype=torch.bool),
                "image_ids": torch.tensor([2, 1])}, reordered)
    summary.write_text(json.dumps({"manifest_sha256": file_digest(manifest),
                                   "features": {"test": {"path": str(reordered),
                                                         "sha256": file_digest(reordered)}}}))
    with pytest.raises(ValueError, match="order"):
        load_feature_rows(config)


def test_reader_uses_reference_architecture_and_exact_weights(tmp_path):
    mask = torch.ones(2, 3)
    torch.manual_seed(0)
    trained = AttributeReadHead(n_cats=2, n_values=3, value_mask=mask,
                                hidden=5, dim=8, n_layers=1)
    with torch.no_grad():
        trained.query.fill_(1.0)
    checkpoint = tmp_path / "epoch_040.pt"
    torch.save({"head": trained.state_dict(),
                "args": {"dim": 8, "layers": 1, "seed": 0, "rule": "loglik"}}, checkpoint)
    source = {"path": str(checkpoint), "sha256": file_digest(checkpoint)}

    exact = build_reader(source, source, mask, hidden_width=5, device="cpu",
                         expected_rule="loglik")
    untrained = build_reader(source, None, mask, hidden_width=5, device="cpu")
    assert torch.equal(exact.query, trained.query)
    assert not torch.equal(untrained.query, trained.query)
    attention = exact.attention(torch.randn(1, 4, 5), torch.ones(1, 4))
    assert attention.shape == (1, 2, 4)
    torch.testing.assert_close(attention.sum(-1), torch.ones(1, 2))

    with pytest.raises(ValueError, match="SHA256"):
        build_reader({"path": str(checkpoint), "sha256": "bad"}, source, mask,
                     hidden_width=5, device="cpu")
    with pytest.raises(ValueError, match="rule"):
        build_reader(source, source, mask, hidden_width=5, device="cpu",
                     expected_rule="tool")
