import json

import torch

from embedded_programs.data import word_problems as wp


class FakeTokenizer:
    def __init__(self):
        self.vocab = {"<pad>": 0, "<eos>": 1}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        tokens = text.replace("\n", " \n ").split()
        output = []
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
            output.append(self.vocab[token])
        return output


def test_parse_scalar_answer_supports_boxed_scientific_notation():
    value, text = wp.parse_scalar_answer([["\\boxed{3.75 \\times 10^{4}}"]])

    assert text
    assert value == 37500
    assert isinstance(value, int)


def test_parse_scalar_answer_supports_boxed_power_of_ten():
    value, text = wp.parse_scalar_answer([["\\boxed{10^{27}}"]])

    assert text
    assert value == 10**27
    assert isinstance(value, int)


def test_parse_scalar_answer_keeps_non_integer_float():
    value, text = wp.parse_scalar_answer("202.65 J")

    assert text
    assert value == 202.65
    assert isinstance(value, float)


def test_normalize_asdiv_record_keeps_formula_and_arguments():
    row = {
        "body": "Seven red apples and two green apples are in the basket.",
        "question": "How many apples are in the basket?",
        "solution_type": "Addition",
        "answer": "9 (apples)",
        "formula": "7+2=9",
    }

    record, reason = wp._normalize_asdiv_record(row, "validation")

    assert reason is None
    assert record is not None
    assert record["dataset"] == "asdiv"
    assert record["program_family"] == "arithmetic"
    assert record["program_template"] == "add"
    assert record["question"].startswith("7 red apples and 2 green apples")
    assert [arg["value"] for arg in record["arguments"]] == [7.0, 2.0]


def test_canonical_text_strips_simple_latex_markup():
    text = (
        "An elderly person can see within $100\\mathrm{cm}$ to $300\\mathrm{cm}$. "
        "Assume 1 mol occupies $23 \\, \\mathrm{L}$ in a room of $50 \\, \\mathrm{m}^3$."
    )

    normalized = wp._canonical_text(text)

    assert "$" not in normalized
    assert "\\mathrm" not in normalized
    assert "100 cm" in normalized
    assert "300 cm" in normalized
    assert "23 L" in normalized
    assert "50 m^3" in normalized


def test_normalize_svamp_record_uses_equation_annotations():
    row = {
        "ID": "chal-777",
        "Body": "There are 87 oranges and 290 bananas in Philip's collection.",
        "Question": "How big is each group of bananas?",
        "Equation": "( 290.0 / 2.0 )",
        "Answer": "145",
        "Type": "Common-Division",
        "question_concat": "There are 87 oranges and 290 bananas in Philip's collection. How big is each group of bananas?",
    }

    record, reason = wp._normalize_svamp_record(row, "train")

    assert reason is None
    assert record is not None
    assert record["dataset"] == "svamp"
    assert record["program_template"] == "div"
    assert record["answer_value"] == 145.0


def test_physics_record_rejects_non_english_rows():
    row = {
        "id": 6,
        "question": "汽化过程。压强为 1.013 x 10^5 Pa 时，1 mol 的水在 100°C 变成水蒸气，内能增加多少？",
        "solution": "解答",
        "answer": [["\\boxed{3.75 \\times 10^{4}}"]],
        "answer_type": ["Numerical"],
        "language": "zh",
        "domain": "Thermodynamics",
        "difficulty": "Undergraduate",
        "translate": False,
    }

    record, reason = wp._physics_record(row, "test")

    assert record is None
    assert reason == "non_english"


def test_physics_record_keeps_english_numerical_rows():
    row = {
        "id": 6,
        "question": "At a pressure of 1.013 x 10^5 Pa, how much does the internal energy of 1 mol of water increase when it turns into steam at 100 C if the latent heat is 4.06 x 10^4 J/mol?",
        "solution": "Use Q = mL and subtract boundary work.",
        "answer": [["\\boxed{3.75 \\times 10^{4}}"]],
        "answer_type": ["Numerical"],
        "language": "en",
        "domain": "Thermodynamics",
        "difficulty": "High School and Below",
        "translate": True,
    }

    record, reason = wp._physics_record(row, "test")

    assert reason is None
    assert record is not None
    assert record["program_family"] == "thermal"
    assert record["program_template"] == "Q=mL"


def test_physics_record_rejects_undergraduate_rows():
    row = {
        "id": 7,
        "question": "At a pressure of 1.013 x 10^5 Pa, how much does the internal energy of 1 mol of water increase when it turns into steam at 100 C if the latent heat is 4.06 x 10^4 J/mol?",
        "solution": "Use Q = mL and subtract boundary work.",
        "answer": [["\\boxed{3.75 \\times 10^{4}}"]],
        "answer_type": ["Numerical"],
        "language": "en",
        "domain": "Thermodynamics",
        "difficulty": "Undergraduate",
        "translate": True,
    }

    record, reason = wp._physics_record(row, "test")

    assert record is None
    assert reason == "not_high_school"



def test_word_problem_encoder_marks_answer_prediction_tokens():
    tokenizer = FakeTokenizer()
    encoder = wp.WordProblemDataEncoder(tokenizer, max_seq_len=48)
    record = {
        "id": "wp-1",
        "dataset": "asdiv",
        "domain": "math",
        "question": "Seven red apples and two green apples are in the basket. How many apples are in the basket?",
        "answer_text": "9 (apples)",
        "answer_value": 9.0,
        "program_family": "arithmetic",
        "program_template": "add",
        "arguments": [{"name": "x1", "value": 7.0}, {"name": "x2", "value": 2.0}],
    }

    sample = encoder.build_sample(record)

    assert sample["num_answer_tokens"] > 0
    assert sum(sample["program_mask"]) == sample["num_answer_tokens"]
    assert sample["program_family_id"] == wp.PROGRAM_FAMILY_TO_ID["arithmetic"]


def test_iter_word_problem_records_reads_jsonl(tmp_path):
    root = tmp_path / "word_problems"
    dataset_dir = root / "asdiv"
    dataset_dir.mkdir(parents=True)
    path = dataset_dir / "train.jsonl"
    rows = [
        {"id": "a", "dataset": "asdiv", "split": "train", "domain": "math"},
        {"id": "b", "dataset": "asdiv", "split": "train", "domain": "math"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    loaded = list(wp.iter_word_problem_records(split="train", datasets=["asdiv"], root=root))

    assert [row["id"] for row in loaded] == ["a", "b"]


def test_word_problem_batch_generator_mix_mode():
    tokenizer = FakeTokenizer()
    records = [
        {
            "id": "wp-1",
            "dataset": "svamp",
            "domain": "math",
            "question": "Each pack of dvds costs 76 dollars. If there is a discount of 25 dollars on each pack, how much do you pay?",
            "answer_text": "51",
            "answer_value": 51.0,
            "program_family": "arithmetic",
            "program_template": "sub",
            "arguments": [{"name": "x1", "value": 76.0}, {"name": "x2", "value": 25.0}],
        }
    ]
    language_chunks = torch.tensor([[2] * 256, [3] * 256], dtype=torch.long)
    generator = wp.WordProblemBatchGenerator(
        tokenizer=tokenizer,
        records=records,
        seed=7,
        language_chunks=language_chunks,
        target_fraction=0.5,
    )

    batch = generator.next_batch(batch_size=4)

    assert batch["input_ids"].shape == (4, 256)
    assert batch["argument_values"].shape == (4, wp.MAX_ARGUMENTS)
    assert batch["is_word_problem"].shape == (4,)
