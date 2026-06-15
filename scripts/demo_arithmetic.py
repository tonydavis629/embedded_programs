"""Demo: run the arithmetic hybrid model on arithmetic and natural language prompts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import GPT2TokenizerFast

from embedded_programs.constants import SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    InferenceContextParser, OUT_WIDTH, MAX_OPERANDS, MAX_DIGITS_PER_OPERAND,
    MAX_OPS, OP_NOP,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

CHECKPOINT = Path("/home/data/models/embedded_programs/arithmetic/phase2_best.pt")
print("Loading model...")
model = ArithmeticHybridGPT2(early_layer=4, late_layer=10).to(device)
model.load_checkpoint(CHECKPOINT)
model.set_digit_token_ids(
    [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
)
model.eval()
print(f"Model loaded on {device}\n")

parser = InferenceContextParser(tokenizer)

EMPTY_CTX = {
    "input_positions": [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
    "input_abacus": [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
    "expression_ops": [[OP_NOP, -1, -1, -1]] * MAX_OPS,
    "num_operands": 0,
    "num_ops": 0,
    "prediction_positions": [-1] * OUT_WIDTH,
    "is_general_arithmetic": 0,
    "operator_positions": [-1] * MAX_OPS,
    "operator_types": [-1] * MAX_OPS,
    "result_abacus": [0] * OUT_WIDTH,
}


def build_batch(token_ids, prompt_length):
    """Build a single-sample inference batch from token IDs."""
    ctx = parser.parse(token_ids, prompt_length=prompt_length)
    if ctx is None:
        ctx = dict(EMPTY_CTX)
    else:
        ctx.setdefault("operator_positions", [-1] * MAX_OPS)
        ctx.setdefault("operator_types", [-1] * MAX_OPS)
        ctx.setdefault("result_abacus", [0] * OUT_WIDTH)

    pad = SEQ_LEN - len(token_ids)
    return {
        "input_ids": torch.tensor([token_ids + [tokenizer.pad_token_id] * pad], dtype=torch.long),
        "attention_mask": torch.tensor([[1] * len(token_ids) + [0] * pad], dtype=torch.long),
        "labels": torch.tensor([[-100] * SEQ_LEN], dtype=torch.long),
        "program_mask": torch.tensor([[0] * SEQ_LEN], dtype=torch.long),
        "is_general_arithmetic": torch.tensor([ctx["is_general_arithmetic"]], dtype=torch.bool),
        "input_positions": torch.tensor([ctx["input_positions"]], dtype=torch.long),
        "input_abacus": torch.tensor([ctx["input_abacus"]], dtype=torch.long),
        "prediction_positions": torch.tensor([ctx["prediction_positions"]], dtype=torch.long),
        "expression_ops": torch.tensor([ctx["expression_ops"]], dtype=torch.long),
        "num_operands": torch.tensor([ctx["num_operands"]], dtype=torch.long),
        "num_ops": torch.tensor([ctx["num_ops"]], dtype=torch.long),
        "operator_positions": torch.tensor([ctx["operator_positions"]], dtype=torch.long),
        "operator_types": torch.tensor([ctx["operator_types"]], dtype=torch.long),
        "result_abacus": torch.tensor([ctx["result_abacus"]], dtype=torch.long),
    }


def generate(prompt: str, n_tokens: int, is_arithmetic: bool = False) -> str:
    """Generate n_tokens from a prompt.

    If is_arithmetic, the prompt is normalized through the arithmetic
    preprocessor so natural number formats (e.g. "12 + 34") work.
    """
    if is_arithmetic:
        token_ids = parser.normalize_and_tokenize(prompt)
    else:
        token_ids = tokenizer.encode(prompt, add_special_tokens=False)

    prompt_length = len(token_ids)
    generated = []

    for _ in range(n_tokens):
        batch = build_batch(list(token_ids), prompt_length)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            old_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            logits = model(batch).logits.detach().float().cpu()
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        length = int(batch["attention_mask"].sum(dim=1).cpu()[0].item())
        next_token = int(torch.argmax(logits[0, length - 1]).item())
        token_ids = list(token_ids) + [next_token]
        generated.append(next_token)

    return tokenizer.decode(generated)


# ── Arithmetic questions (natural number format) ─────────────────────
print("=" * 70)
print("ARITHMETIC (natural format -> embedded program)")
print("=" * 70)

arithmetic_sections = [
    ("EASY (single op, small numbers)", [
        ("Calculate 2 + 3 . The answer is", 5),
        ("What is 9 - 4 ? Answer :", 5),
        ("Evaluate 6 * 2 =", 12),
        ("Compute 8 / 4 . Result :", 2),
        ("Calculate 0 + 0 . The answer is", 0),
        ("What is 10 + 5 ? Answer :", 15),
    ]),
    ("MEDIUM (two-digit operands, mixed ops)", [
        ("Calculate 47 + 38 . The answer is", 85),
        ("What is 91 - 56 ? Answer :", 35),
        ("Evaluate 12 * 7 =", 84),
        ("Compute 96 / 8 . Result :", 12),
        ("Calculate 99 + 1 . The answer is", 100),
        ("What is 50 - 50 ? Answer :", 0),
    ]),
    ("HARD (multi-op, precedence, big numbers)", [
        ("Calculate 6 * 6 + 4 * 4 . The answer is", 52),
        ("Evaluate 100 - 3 * 25 =", 25),
        ("What is 99 + 99 + 99 ? Answer :", 297),
        ("Compute 72 / 8 + 36 / 6 . Result :", 15),
        ("Calculate 50 + 25 - 10 + 35 . The answer is", 100),
        ("Evaluate 7 * 8 - 6 * 9 =", 2),
        ("What is 10 + 20 + 30 + 40 + 50 ? Answer :", 150),
        ("Calculate 99 * 9 . The answer is", 891),
    ]),
    ("STRESS (many operands)", [
        ("Calculate 5 + 5 + 5 + 5 + 5 + 5 + 5 + 5 + 5 + 5 . The answer is", 50),
        ("Evaluate 10 + 9 + 8 + 7 + 6 + 5 + 4 + 3 + 2 + 1 =", 55),
        ("What is 3 + 6 + 9 + 12 + 15 + 18 ? Answer :", 63),
        ("Calculate 99 - 10 - 10 - 10 - 10 - 10 . The answer is", 49),
    ]),
    ("NOVEL TEMPLATES (unseen phrasings)", [
        ("A calculator shows 88 + 12 . What number is displayed ?", 100),
        ("What does 45 * 2 equal ? The result is", 90),
        ("Determine the value : 99 - 57 . Answer :", 42),
        ("Work out 7 * 7 + 1 . The solution is", 50),
    ]),
]

total_correct = 0
total_count = 0
for section_name, prompts in arithmetic_sections:
    print(f"\n  -- {section_name} --")
    section_correct = 0
    for prompt, expected in prompts:
        result = generate(prompt, OUT_WIDTH, is_arithmetic=True)
        digits = [int(c) for c in result if c.isdigit()]
        value = int("".join(str(d) for d in digits).lstrip("0") or "0") if digits else 0
        ok = value == expected
        section_correct += int(ok)
        status = "OK" if ok else "WRONG"
        print(f"  [{status:5s}] {prompt} -> {value}  (expected {expected})")
    print(f"  {section_correct}/{len(prompts)}")
    total_correct += section_correct
    total_count += len(prompts)

print(f"\nArithmetic total: {total_correct}/{total_count}\n")

# ── Natural language (no arithmetic, plain GPT-2 generation) ─────────
print("=" * 70)
print("NATURAL LANGUAGE (plain GPT-2 continuation)")
print("=" * 70)

language_prompts = [
    "The capital of France is",
    "Once upon a time, there was a",
    "In the year 2025, scientists discovered",
    "The quick brown fox jumped over the",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
]

for prompt in language_prompts:
    continuation = generate(prompt, 20, is_arithmetic=False)
    print(f"  {prompt}\033[1m{continuation}\033[0m")

print()
