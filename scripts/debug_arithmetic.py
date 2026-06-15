"""Debug script: compare ground-truth vs inference-parsed eval."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
import torch
from transformers import GPT2TokenizerFast

from embedded_programs.constants import SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder, InferenceContextParser,
    ARITH_TRAIN_TEMPLATES, OUT_WIDTH, MAX_OPERANDS, MAX_DIGITS_PER_OPERAND, MAX_OPS, OP_NOP,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

CHECKPOINT = Path("/home/data/models/embedded_programs/arithmetic/phase2_best.pt")
model = ArithmeticHybridGPT2(early_layer=4, late_layer=10).to(device)
model.load_checkpoint(CHECKPOINT)
model.set_digit_token_ids(
    [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
)
model.eval()

encoder = GeneralArithmeticEncoder(tokenizer)
parser = InferenceContextParser(tokenizer)

# Generate a sample and inspect
rng = random.Random(42)
sample = encoder.build_sample(rng, templates=ARITH_TRAIN_TEMPLATES, training=False)

# Show the full token sequence
ids = [t for t in sample["input_ids"] if t != tokenizer.eos_token_id and t != tokenizer.pad_token_id]
text = tokenizer.decode(ids)
print(f"Full text: {text}")
print(f"Total tokens: {len(ids)}")
print(f"Result positions: {sample['result_positions']}")
print(f"Prediction positions: {sample['prediction_positions']}")
print(f"Output digits: {sample['output_digits']}")
print(f"Output val: {sample['output_val']}")

# Find first result position
first_result = next((p for p in sample["result_positions"] if p >= 0), len(ids))
prompt_tokens = list(sample["input_ids"][:first_result])
print(f"\nPrompt (truncated at first_result={first_result}): '{tokenizer.decode(prompt_tokens)}'")
print(f"Prompt length: {len(prompt_tokens)}")

# Parse with InferenceContextParser
parsed = parser.parse(prompt_tokens, prompt_length=len(prompt_tokens))
if parsed:
    print(f"\nParsed prediction_positions: {parsed['prediction_positions']}")
    print(f"Ground truth pred_positions: {sample['prediction_positions']}")
    print(f"Match: {parsed['prediction_positions'] == sample['prediction_positions']}")
    print(f"\nParsed input_positions (first 12): {parsed['input_positions'][:12]}")
    print(f"GT input_positions (first 12): {sample['input_positions'][:12]}")
    print(f"\nParsed expression_ops (first 3): {parsed['expression_ops'][:3]}")
    print(f"GT expression_ops (first 3): {sample['expression_ops'][:3]}")
    print(f"\nParsed num_operands: {parsed['num_operands']}, GT: {sample['num_operands']}")
else:
    print("\nParser returned None!")

# Now run inference using the EXACT same approach as _eval_batch
def _build_inference_batch(sequences, prompt_lengths):
    max_len = SEQ_LEN
    bs = len(sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    parsed_contexts = []
    for i, seq in enumerate(sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        mask_rows.append([0] * max_len)
        pl = prompt_lengths[i] if prompt_lengths is not None else None
        ctx = parser.parse(seq, prompt_length=pl)
        if ctx is None:
            ctx = {
                "input_positions": [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
                "input_abacus": [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
                "expression_ops": [[OP_NOP, -1, -1, -1]] * MAX_OPS,
                "num_operands": 0, "num_ops": 0,
                "prediction_positions": [-1] * OUT_WIDTH,
                "is_general_arithmetic": 0,
                "operator_positions": [-1] * MAX_OPS,
                "operator_types": [-1] * MAX_OPS,
                "result_abacus": [0] * OUT_WIDTH,
            }
        else:
            ctx.setdefault("operator_positions", [-1] * MAX_OPS)
            ctx.setdefault("operator_types", [-1] * MAX_OPS)
            ctx.setdefault("result_abacus", [0] * OUT_WIDTH)
        parsed_contexts.append(ctx)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.tensor([c["is_general_arithmetic"] for c in parsed_contexts], dtype=torch.bool),
        "input_positions": torch.tensor([c["input_positions"] for c in parsed_contexts], dtype=torch.long),
        "input_abacus": torch.tensor([c["input_abacus"] for c in parsed_contexts], dtype=torch.long),
        "prediction_positions": torch.tensor([c["prediction_positions"] for c in parsed_contexts], dtype=torch.long),
        "expression_ops": torch.tensor([c["expression_ops"] for c in parsed_contexts], dtype=torch.long),
        "num_operands": torch.tensor([c["num_operands"] for c in parsed_contexts], dtype=torch.long),
        "num_ops": torch.tensor([c["num_ops"] for c in parsed_contexts], dtype=torch.long),
        "operator_positions": torch.tensor([c["operator_positions"] for c in parsed_contexts], dtype=torch.long),
        "operator_types": torch.tensor([c["operator_types"] for c in parsed_contexts], dtype=torch.long),
        "result_abacus": torch.tensor([c["result_abacus"] for c in parsed_contexts], dtype=torch.long),
    }

print("\n" + "=" * 60)
print("Running autoregressive generation (same as _eval_batch)...")
print("=" * 60)

sequences = [list(prompt_tokens)]
prompt_lengths = [first_result]
generated = []
num_result_tokens = sample["num_result_tokens"]

for step in range(num_result_tokens):
    batch = _build_inference_batch(sequences, prompt_lengths)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        logits = model(batch).logits.detach().float().cpu()
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    length = int(batch["attention_mask"].sum(dim=1).cpu()[0].item())
    nt = int(torch.argmax(logits[0, length - 1]).item())
    sequences[0].append(nt)
    generated.append(nt)
    print(f"  Step {step}: pos={length-1}, token={nt} ('{tokenizer.decode([nt])}')")

pred_text = tokenizer.decode(generated)
pred_digits = [int(c) for c in pred_text if c.isdigit()]
expected_digits = [d for d in sample["output_digits"] if d >= 0]
print(f"\nPredicted: {pred_digits} -> {pred_text}")
print(f"Expected:  {expected_digits} -> {sample['output_val']}")
print(f"Match: {pred_digits == expected_digits}")

# Also check what the state looks like
print("\n" + "=" * 60)
print("Checking encoder/decoder state from last forward pass...")
print("=" * 60)
state = model.state
print(f"encoder_logits keys: {list(state.encoder_logits.keys()) if state.encoder_logits else 'empty'}")
print(f"decoder_digits: {state.decoder_digits}")
print(f"output_digits: {state.output_digits}")
print(f"min_confidence: {state.min_confidence}")
