import json

import torch

from embedded_programs.data import nli as nli_data


class FakeTokenizer:
    def __init__(self):
        self.vocab = {"<pad>": 0, "<eos>": 1}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        tokens = text.split(" ")
        output = []
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
            output.append(self.vocab[token])
        return output


def test_proofwriter_record_normalizes_depth_and_label():
    row = {
        "id": "pw-1",
        "theory": "Alice is cold. If someone is cold then they are blue.",
        "question": "Alice is blue.",
        "answer": "True",
        "QDep": 1,
        "config": "depth-1",
        "maxD": 1,
        "NFact": 1,
        "NRule": 1,
        "QLen": 1.0,
        "allProofs": "proof",
    }

    record = nli_data._proofwriter_record(row, "train")

    assert record["dataset"] == "proofwriter"
    assert record["split"] == "train"
    assert record["answer"] == "True"
    assert record["depth"] == 1
    assert record["metadata"]["config"] == "depth-1"


def test_folio_uncertain_maps_to_unknown():
    row = {
        "story_id": 1,
        "example_id": 9,
        "premises": "P. Q.",
        "premises-FOL": "fol premises",
        "conclusion": "R.",
        "conclusion-FOL": "fol conclusion",
        "label": "Uncertain",
    }

    record = nli_data._folio_record(row, "validation")

    assert record["answer"] == "Unknown"
    assert record["depth"] is None


def test_clutrr_record_uses_relation_answer_and_depth():
    row = {
        "id": "abc",
        "query": "('Ashley', 'Nicholas')",
        "target": 15,
        "target_text": "son",
        "story": "story",
        "clean_story": "clean story",
        "task_name": "task_1.2",
        "proof_state": "proof",
        "edge_types": "['daughter', 'brother']",
        "story_edges": "[(0, 1), (1, 2)]",
        "task_split": "train",
    }

    record = nli_data._clutrr_record(row, "train", "gen_train234_test2to10")

    assert record["task_type"] == "relation_classification"
    assert record["question"] == "What is the relation between Ashley and Nicholas?"
    assert record["answer"] == "son"
    assert record["depth"] == 2


def test_prontoqa_record_keeps_true_label_and_depth():
    payload = {
        "in_context_example0": {
            "question": "A.",
            "query": "Prove: B.",
            "chain_of_thought": ["B."],
        },
        "test_example": {
            "question": "Polly is an impus. Every impus is muffled.",
            "query": "Prove: Polly is muffled.",
            "chain_of_thought": ["Polly is an impus.", "Every impus is muffled.", "Polly is muffled."],
        },
    }

    record = nli_data._prontoqa_record("2hop_ProofsOnly_random_noadj.json", "example7", payload)

    assert record["answer"] == "True"
    assert record["depth"] == 2
    assert record["question"] == "Polly is muffled."
    assert record["metadata"]["config"] == "2hop_ProofsOnly_random_noadj"


def test_nli_encoder_marks_answer_prediction_tokens():
    tokenizer = FakeTokenizer()
    encoder = nli_data.NLIDataEncoder(tokenizer, max_seq_len=32)
    record = {
        "id": "r1",
        "dataset": "proofwriter",
        "task_type": "nli",
        "answer_space": "ternary",
        "context": "Alice is cold. Bob is blue.",
        "question": "Alice is blue.",
        "answer": "Unknown",
        "depth": 2,
    }

    sample = encoder.build_sample(record)

    assert sample["num_answer_tokens"] == len(sample["answer_token_ids"])
    assert sample["num_answer_tokens"] > 0
    assert len(sample["input_ids"]) == 32
    assert len(sample["program_mask"]) == 32
    assert sum(sample["program_mask"]) == sample["num_answer_tokens"]
    assert sample["depth"] == 2


def test_iter_nli_records_reads_normalized_jsonl(tmp_path):
    root = tmp_path / "nli"
    dataset_dir = root / "proofwriter"
    dataset_dir.mkdir(parents=True)
    path = dataset_dir / "train.jsonl"
    rows = [
        {"id": "a", "dataset": "proofwriter", "split": "train"},
        {"id": "b", "dataset": "proofwriter", "split": "train"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    loaded = list(nli_data.iter_nli_records(split="train", datasets=["proofwriter"], root=root))

    assert [row["id"] for row in loaded] == ["a", "b"]


def test_nli_batch_generator_mix_mode():
    tokenizer = FakeTokenizer()
    records = [
        {
            "id": "r1",
            "dataset": "proofwriter",
            "task_type": "nli",
            "answer_space": "ternary",
            "context": "Alice is cold.",
            "question": "Alice is blue.",
            "answer": "False",
            "depth": 1,
        }
    ]
    language_chunks = torch.tensor([[2] * 256, [3] * 256], dtype=torch.long)
    generator = nli_data.NLIBatchGenerator(
        tokenizer=tokenizer,
        records=records,
        seed=7,
        language_chunks=language_chunks,
        target_fraction=0.5,
    )

    batch = generator.next_batch(batch_size=4)

    assert batch["input_ids"].shape == (4, 256)
    assert batch["attention_mask"].shape == (4, 256)
    assert batch["is_nli"].shape == (4,)
