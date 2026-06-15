"""Explore the arithmetic model's capabilities and failure modes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
import torch
from transformers import GPT2TokenizerFast

from embedded_programs.constants import SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder, InferenceContextParser,
    ARITH_TRAIN_TEMPLATES, ARITH_NOVEL_TEMPLATES,
    OUT_WIDTH, MAX_OPERANDS, MAX_DIGITS_PER_OPERAND, MAX_OPS, OP_NOP,
    generate_expression, render_expression, parse_expression,
    collect_leaves, compile_and_run, normalize_arithmetic_text,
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
print(f"Model loaded on {device}")

enc = GeneralArithmeticEncoder(tokenizer)
parser = InferenceContextParser(tokenizer)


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


def eval_sample(sample: dict) -> tuple[int, int, list[int], list[int]]:
    """Run autoregressive inference on a build_sample output.
    Returns (predicted_val, expected_val, pred_digits, expected_digits)."""
    first_result = next((p for p in sample["result_positions"] if p >= 0), None)
    if first_result is None:
        return -1, sample["output_val"], [], []
    prompt_tokens = list(sample["input_ids"][:first_result])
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

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    expected_digits = [d for d in sample["output_digits"] if d >= 0]
    if len(pred_digits) >= len(expected_digits):
        pred_digits = pred_digits[:len(expected_digits)]

    pred_val = int("".join(str(d) for d in pred_digits).lstrip("0") or "0") if pred_digits else 0
    return pred_val, sample["output_val"], pred_digits, expected_digits


def make_sample_from_expr(expr_str: str, templates=ARITH_TRAIN_TEMPLATES, template_idx=0):
    """Build a sample from an expression string like '12 + 34' or '5 * 9 - 3'."""
    import re
    tokens = re.findall(r'\d+|[+\-*/]', expr_str)
    ast = parse_expression(tokens)
    result_int = max(0, compile_and_run(ast))
    result_int = min(result_int, 10**OUT_WIDTH - 1)

    # Re-render with zero-padding
    from embedded_programs.compiled_models.arithmetic.arithmetic import Num, BinOp

    def rebuild_ast_padded(node):
        if isinstance(node, Num):
            return Num(node.value)
        return BinOp(rebuild_ast_padded(node.left), node.op, rebuild_ast_padded(node.right))

    padded_ast = rebuild_ast_padded(ast)
    padded_expr_str = render_expression(padded_ast, pad_width=MAX_DIGITS_PER_OPERAND)

    # Use the encoder to build a proper sample with this expression
    rng = random.Random(0)
    # We'll build the sample manually using the encoder's methods
    prefix, infix, suffix = templates[template_idx]
    prefix_ids = enc.encode_segment(prefix)
    infix_ids = enc.encode_segment(infix)
    suffix_ids = enc.encode_segment(suffix)

    expr_tokens_enc, expr_positions = enc._tokenize_expression(padded_expr_str, leading_space=not prefix_ids)
    result_str = f"{result_int:0{OUT_WIDTH}d}"
    r_ids, r_local_pos = enc.encode_digits(result_str, leading_space=not infix_ids)

    token_ids = prefix_ids + expr_tokens_enc + infix_ids + r_ids + suffix_ids

    r_offset = len(prefix_ids) + len(expr_tokens_enc) + len(infix_ids)
    r_digit_token_positions = [p + r_offset for p in r_local_pos]

    # Use build_sample for the full sample (easiest path)
    # Override the RNG to produce our specific expression
    sample = enc.build_sample(rng, templates=templates, training=False)
    # Actually, let's just construct the key fields we need
    # by hacking build_sample to use our AST.

    # Better: just use build_sample as-is for controlled expressions
    # and manually construct for custom ones. For custom, we need all metadata.
    # The simplest approach: temporarily monkey-patch generate_expression.
    return sample  # fallback


def run_controlled_test(label, expr_str, expected, templates=ARITH_TRAIN_TEMPLATES, template_idx=0):
    """Test a specific expression using proper tokenization."""
    import re
    tokens = re.findall(r'\d+|[+\-*/]', expr_str)

    # Zero-pad operands
    padded_tokens = []
    for t in tokens:
        if t.isdigit() or (len(t) > 1 and t[0].isdigit()):
            padded_tokens.append(f"{int(t):0{MAX_DIGITS_PER_OPERAND}d}")
        else:
            padded_tokens.append(t)

    ast = parse_expression(padded_tokens)
    result_int = max(0, compile_and_run(ast))
    result_int = min(result_int, 10**OUT_WIDTH - 1)
    leaves = collect_leaves(ast)
    n_inputs = len(leaves)

    from embedded_programs.data.arithmetic import _linearize_ops
    from embedded_programs.embeddings.abacus import compute_abacus_positions

    padded_expr_str = render_expression(ast, pad_width=MAX_DIGITS_PER_OPERAND)
    result_str = f"{result_int:0{OUT_WIDTH}d}"

    prefix, infix, suffix = templates[template_idx]
    prefix_ids = enc.encode_segment(prefix)
    infix_ids = enc.encode_segment(infix)
    suffix_ids = enc.encode_segment(suffix)

    expr_toks, _ = enc._tokenize_expression(padded_expr_str, leading_space=not prefix_ids)
    r_ids, r_local_pos = enc.encode_digits(result_str, leading_space=not infix_ids)

    token_ids = prefix_ids + expr_toks + infix_ids + r_ids + suffix_ids
    r_offset = len(prefix_ids) + len(expr_toks) + len(infix_ids)
    r_digit_token_positions = [p + r_offset for p in r_local_pos]

    result_positions = r_digit_token_positions
    prediction_positions = [result_positions[0] - 1] + result_positions[:-1]

    operand_digit_positions, raw_op_positions, raw_op_types = enc._find_operand_positions(
        padded_expr_str, expr_toks, len(prefix_ids)
    )

    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_vals = [-1] * MAX_OPERANDS
    rng = random.Random(0)
    for oi, leaf in enumerate(leaves):
        if oi >= MAX_OPERANDS:
            break
        input_vals[oi] = leaf.value
        if oi < len(operand_digit_positions):
            digit_pos_list = operand_digit_positions[oi]
            abacus = compute_abacus_positions(
                list(range(len(digit_pos_list))), len(digit_pos_list), training=False,
            )
            for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
                slot = oi * MAX_DIGITS_PER_OPERAND + di
                if slot < len(input_positions):
                    input_positions[slot] = pos
                    input_abacus[slot] = ab_val

    ops = _linearize_ops(ast, n_inputs)
    expression_ops = []
    for op_code, left_idx, right_idx, target_idx in ops:
        expression_ops.append([op_code, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    output_digits = [int(c) for c in result_str]
    r_abacus = compute_abacus_positions(list(range(OUT_WIDTH)), OUT_WIDTH, training=False)

    operator_positions = list(raw_op_positions) + [-1] * (MAX_OPS - len(raw_op_positions))
    operator_positions = operator_positions[:MAX_OPS]
    operator_types = list(raw_op_types) + [-1] * (MAX_OPS - len(raw_op_types))
    operator_types = operator_types[:MAX_OPS]

    token_ids.append(tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1
    program_mask.append(0)

    pad = SEQ_LEN - len(token_ids)
    input_ids_padded = token_ids + [tokenizer.pad_token_id] * pad
    attention_mask_padded = attention_mask + [0] * pad
    labels_padded = labels + [-100] * pad
    program_mask_padded = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
    prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))

    sample = {
        "input_ids": input_ids_padded,
        "attention_mask": attention_mask_padded,
        "labels": labels_padded,
        "program_mask": program_mask_padded,
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "input_vals": input_vals,
        "expression_ops": expression_ops,
        "num_operands": n_inputs,
        "num_ops": len(ops),
        "result_positions": result_positions_padded,
        "prediction_positions": prediction_positions_padded,
        "result_token_ids": [token_ids[pos] for pos in result_positions] + [-1] * (OUT_WIDTH - len(result_positions)),
        "num_result_tokens": len(result_positions),
        "output_digits": output_digits,
        "output_val": result_int,
        "result_abacus": r_abacus,
        "operator_positions": operator_positions,
        "operator_types": operator_types,
        "is_general_arithmetic": 1,
    }

    pred_val, exp_val, pred_digits, exp_digits = eval_sample(sample)
    ok = pred_val == expected
    status = "OK" if ok else f"FAIL (got {pred_val}, expected {expected})"
    prompt_text = tokenizer.decode(token_ids[:r_offset])
    print(f"  {label}: '{prompt_text.strip()}' -> {pred_val} {status}")
    return ok


results = []

print("\n" + "=" * 70)
print("1. SIMPLE ADDITION (train template)")
print("=" * 70)
for a, b in [(12, 34), (99, 1), (0, 0), (50, 50), (7, 8), (45, 55), (1, 99)]:
    results.append(run_controlled_test(f"{a}+{b}", f"{a}+{b}", a + b))

print("\n" + "=" * 70)
print("2. SIMPLE SUBTRACTION")
print("=" * 70)
for a, b in [(99, 1), (50, 25), (99, 0), (77, 77), (88, 33), (100 - 1, 50)]:
    results.append(run_controlled_test(f"{a}-{b}", f"{a}-{b}", a - b))

print("\n" + "=" * 70)
print("3. MULTIPLICATION")
print("=" * 70)
for a, b in [(3, 7), (9, 9), (5, 5), (2, 8), (6, 4), (99, 2), (7, 3)]:
    results.append(run_controlled_test(f"{a}*{b}", f"{a}*{b}", a * b))

print("\n" + "=" * 70)
print("4. DIVISION")
print("=" * 70)
for q, d in [(12, 3), (8, 2), (7, 7), (45, 9), (1, 1), (99, 3), (80, 4)]:
    a = q * d
    results.append(run_controlled_test(f"{a}/{d}", f"{a}/{d}", q))

print("\n" + "=" * 70)
print("5. MULTI-OPERAND (3-5 ops)")
print("=" * 70)
multi = [
    ("10+20+30", 60),
    ("50-10+20", 60),
    ("10+5*3", 25),
    ("99-50+1-10", 40),
    ("2*3+4*5", 26),
    ("80-20-30", 30),
    ("3*7+2*9", 39),
]
for expr, exp in multi:
    results.append(run_controlled_test(expr, expr, exp))

print("\n" + "=" * 70)
print("6. LARGE EXPRESSIONS (10+ operands, addition only)")
print("=" * 70)
rng = random.Random(42)
for trial in range(5):
    n = rng.randint(10, 15)
    operands = [rng.randint(1, 20) for _ in range(n)]
    expr = "+".join(str(x) for x in operands)
    expected = sum(operands)
    results.append(run_controlled_test(f"{n}-op sum={expected}", expr, expected))

print("\n" + "=" * 70)
print("7. LARGE EXPRESSIONS (10+ operands, mixed ops)")
print("=" * 70)
for trial in range(5):
    n = rng.randint(8, 12)
    # Build expression that stays non-negative
    operands = [rng.randint(10, 50)]
    ops_list = []
    running = operands[0]
    for _ in range(n - 1):
        if running > 30:
            op = rng.choice(['+', '-'])
        else:
            op = '+'
        val = rng.randint(1, 20)
        if op == '-' and val > running:
            op = '+'
        ops_list.append(op)
        operands.append(val)
        if op == '+':
            running += val
        else:
            running -= val
    expr = str(operands[0])
    for op, val in zip(ops_list, operands[1:]):
        expr += f"{op}{val}"
    # Evaluate properly with parse_expression
    import re
    toks = re.findall(r'\d+|[+\-*/]', expr)
    ptoks = []
    for t in toks:
        if t.isdigit() or (len(t) > 1 and t[0].isdigit()):
            ptoks.append(f"{int(t):0{MAX_DIGITS_PER_OPERAND}d}")
        else:
            ptoks.append(t)
    ast = parse_expression(ptoks)
    expected = max(0, compile_and_run(ast))
    expected = min(expected, 10**OUT_WIDTH - 1)
    results.append(run_controlled_test(f"{n}-op mixed={expected}", expr, expected))

print("\n" + "=" * 70)
print("8. NOVEL TEMPLATES")
print("=" * 70)
novel_exprs = [
    ("25+37", 62), ("80-15", 65), ("9*7", 63), ("54/6", 9),
    ("10+20+30+40", 100), ("3*8-4", 20),
]
for expr, exp in novel_exprs:
    results.append(run_controlled_test(f"novel: {expr}", expr, exp, templates=ARITH_NOVEL_TEMPLATES, template_idx=0))

print("\n" + "=" * 70)
print("9. RANDOM SAMPLES (using build_sample, same as training eval)")
print("=" * 70)
rng2 = random.Random(999)
n_random = 50
correct = 0
for i in range(n_random):
    sample = enc.build_sample(rng2, templates=ARITH_TRAIN_TEMPLATES, training=False)
    pred_val, exp_val, pd, ed = eval_sample(sample)
    ok = pred_val == exp_val
    correct += int(ok)
    if not ok:
        prompt_ids = sample["input_ids"]
        first_r = next((p for p in sample["result_positions"] if p >= 0), len(prompt_ids))
        prompt_text = tokenizer.decode(prompt_ids[:first_r])
        print(f"  FAIL #{i}: '{prompt_text.strip()}' -> {pred_val} (expected {exp_val})")
print(f"  Random samples: {correct}/{n_random} ({100*correct/n_random:.1f}%)")
results.extend([correct == n_random] * 0)  # don't count in main total

print("\n" + "=" * 70)
print("10. EDGE CASES")
print("=" * 70)
edge = [
    ("0+0", 0), ("0*5", 0), ("99*9", 891), ("1/1", 1),
    ("99+99", 198), ("99-0", 99), ("0-0", 0),
]
for expr, exp in edge:
    results.append(run_controlled_test(expr, expr, exp))

print("\n" + "=" * 70)
print("11. PRECEDENCE TESTS")
print("=" * 70)
prec = [
    ("2*3+4", 10), ("10+2*5", 20), ("20-3*4", 8),
    ("2*3*4", 24), ("10+20-5*2", 20), ("6/2+4", 7),
    ("12/3*2", 8), ("50-18/3", 44),
]
for expr, exp in prec:
    results.append(run_controlled_test(expr, expr, exp))

print("\n" + "=" * 70)
print("12. STRESS: MAXIMUM OPERANDS (20)")
print("=" * 70)
for trial in range(3):
    operands = [rng.randint(1, 10) for _ in range(20)]
    expr = "+".join(str(x) for x in operands)
    expected = sum(operands)
    results.append(run_controlled_test(f"20-op sum={expected}", expr, expected))

print("\n" + "=" * 70)
print("13. CHAINED MULTIPLICATION")
print("=" * 70)
chain_mul = [
    ("2*2*2", 8), ("2*3*5", 30), ("3*3*3", 27), ("2*2*2*2", 16),
    ("9*9", 81),
]
for expr, exp in chain_mul:
    results.append(run_controlled_test(expr, expr, exp))

print("\n" + "=" * 70)
print("14. DIVISION IN COMPOUND EXPRESSIONS")
print("=" * 70)
div_compound = [
    ("20/4+10", 15), ("30+12/3", 34), ("18/2-3", 6),
    ("36/6+24/4", 12), ("100-81/9", 91),
]
for expr, exp in div_compound:
    results.append(run_controlled_test(expr, expr, exp))

print("\n" + "=" * 70)
print("15. NATURAL FORMAT PREPROCESSING")
print("=" * 70)

# Test normalize_arithmetic_text directly
natural_tests = [
    ("Calculate 12 + 34 . The answer is", "Calculate 0 1 2 + 0 3 4 . The answer is"),
    ("What is 5 + 9 ? Answer :", "What is 0 0 5 + 0 0 9 ? Answer :"),
    ("Evaluate 99 * 2 =", "Evaluate 0 9 9 * 0 0 2 ="),
    ("0 1 2 + 0 3 4", "0 1 2 + 0 3 4"),  # already spaced - left unchanged
    ("100 - 7", "1 0 0 - 0 0 7"),
    ("3 + 4", "0 0 3 + 0 0 4"),  # single digits get zero-padded
    ("999 + 1", "9 9 9 + 0 0 1"),
    ("1000 + 1", "9 9 9 + 0 0 1"),  # clamped to 999
]
norm_pass = 0
for natural, expected_norm in natural_tests:
    got = normalize_arithmetic_text(natural)
    ok = got == expected_norm
    norm_pass += int(ok)
    status = "OK" if ok else f"FAIL"
    if not ok:
        print(f"  {status}: '{natural}' -> '{got}' (expected '{expected_norm}')")
    else:
        print(f"  {status}: '{natural}' -> '{got}'")
print(f"  Normalization tests: {norm_pass}/{len(natural_tests)}")

# Test that natural-format inputs through normalize_and_tokenize + eval produce
# identical results to the spaced-format inputs
print("\n  Comparing natural vs spaced inference:")
natural_exprs = [
    ("Calculate 12 + 34 . The answer is", "12+34", 46),
    ("What is 50 - 25 ? Answer :", "50-25", 25),
    ("Evaluate 9 * 7 =", "9*7", 63),
    ("Calculate 99 + 1 . The answer is", "99+1", 100),
    ("Compute 3 * 8 - 4 . Result :", "3*8-4", 20),
]
nat_pass = 0
for natural_prompt, expr, expected in natural_exprs:
    # Natural format path: normalize, tokenize, parse, run
    nat_tokens = parser.normalize_and_tokenize(natural_prompt)
    nat_ctx = parser.parse(nat_tokens, prompt_length=len(nat_tokens))

    # Spaced format path: use run_controlled_test's method
    # Tokenize the already-normalized version for comparison
    spaced_prompt = normalize_arithmetic_text(natural_prompt)
    spaced_tokens = tokenizer.encode(spaced_prompt, add_special_tokens=False)

    tokens_match = nat_tokens == spaced_tokens
    ctx_match = nat_ctx is not None

    # Run inference with natural-format tokens
    sequences = [list(nat_tokens)]
    prompt_lengths = [len(nat_tokens)]
    generated = []
    for step in range(OUT_WIDTH):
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

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    pred_val = int("".join(str(d) for d in pred_digits).lstrip("0") or "0") if pred_digits else 0
    ok = pred_val == expected
    nat_pass += int(ok)
    status = "OK" if ok else f"FAIL (got {pred_val})"
    print(f"  {status}: '{natural_prompt}' -> {pred_val} (expected {expected})")

print(f"  Natural-format inference: {nat_pass}/{len(natural_exprs)}")
results.extend([True] * nat_pass + [False] * (len(natural_exprs) - nat_pass))

# SUMMARY
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
total = len(results)
correct_count = sum(1 for r in results if r)
print(f"Controlled tests: {correct_count}/{total} ({100*correct_count/total:.1f}%)")
failures_idx = [i for i, r in enumerate(results) if not r]
if failures_idx:
    print(f"Failed test indices: {failures_idx}")
