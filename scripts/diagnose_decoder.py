"""Diagnose decoder injection strength vs LLM signal at result-digit positions."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import random

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS
from embedded_programs.compiled_models.addition.addition_llama import Spirit20LlamaDecoder
from embedded_programs.constants import (
    LLAMA_MODEL_NAME,
    NOVEL_TEMPLATES,
    TRAIN_TEMPLATES,
)
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import collate_examples, move_batch
from embedded_programs.models.addition.llama_addition import Spirit20LlamaLM

CHECKPOINT = Path("/home/data/models/embedded_programs/llama_addition/phase3_final.pt")
FALLBACK = Path("/home/data/models/embedded_programs/llama_addition/phase2_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EXAMPLES = 8
SEED = 42


def build_batch(
    encoder: AdditionEncoder,
    templates: tuple[tuple[str, str, str, str], ...],
    n: int,
    seed: int,
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    rng = random.Random(seed)
    examples = [encoder.build_sample(rng, templates, training=False) for _ in range(n)]
    batch = collate_examples(examples)
    return batch, examples


def get_digit_token_ids(tokenizer) -> dict[int, int]:
    """Map digit value (0-9) to its Llama token ID."""
    mapping = {}
    for d in range(10):
        tids = tokenizer.encode(f" {d}", add_special_tokens=False)
        if len(tids) == 1:
            mapping[d] = tids[0]
        else:
            tids = tokenizer.encode(str(d), add_special_tokens=False)
            mapping[d] = tids[0]
    return mapping


def run_with_decoder(model, batch):
    """Normal forward pass — decoder active."""
    model.state.clear()
    context = model.build_context(batch)
    model.encoder_wrapper.set_context(context)
    model.decoder_wrapper.set_context(context)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
    late_hidden = model.state.late_hidden_states  # pre-injection snapshot
    output_digits = dict(model.state.output_digits)  # computed digits
    return outputs.logits, late_hidden, output_digits


def run_without_decoder(model, batch):
    """Forward pass with decoder disabled (output_digits emptied before decoder runs)."""
    model.state.clear()
    context = model.build_context(batch)
    model.encoder_wrapper.set_context(context)
    # Disable decoder by setting context to None
    model.decoder_wrapper.set_context(None)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
    return outputs.logits


def capture_attention_weights(decoder: Spirit20LlamaDecoder, batch, late_hidden, output_digits):
    """Re-run decoder forward to capture attention weights per sample."""
    dev = late_hidden.device
    batch_size = late_hidden.shape[0]
    hidden_dim = late_hidden.shape[-1]

    all_attn = {}
    all_injection = {}

    late_hidden = late_hidden.float()

    for bi in range(batch_size):
        if bi not in output_digits or not output_digits[bi]:
            continue

        out_digits = output_digits[bi]
        digit_values = []
        for d in out_digits[:OUTPUT_DIGITS]:
            oh = F.one_hot(torch.tensor(d, device=dev), 10).float()
            digit_values.append(decoder.digit_value_proj(oh))
        while len(digit_values) < OUTPUT_DIGITS:
            digit_values.append(torch.zeros(hidden_dim, device=dev))
        digit_values = torch.stack(digit_values)

        queries = decoder.query_proj(late_hidden[bi])  # (T, key_dim)
        attn_logits = queries @ decoder.digit_slot_keys.T  # (T, OUTPUT_DIGITS)
        attn_weights = F.softmax(attn_logits, dim=-1)  # (T, OUTPUT_DIGITS)

        pos_injection = attn_weights @ digit_values  # (T, hidden_dim)
        injection = decoder.logit_scale * pos_injection

        all_attn[bi] = attn_weights.detach().cpu()
        all_injection[bi] = injection.detach().cpu()

    return all_attn, all_injection


def analyze_batch(
    label: str,
    model: Spirit20LlamaLM,
    batch: dict[str, torch.Tensor],
    examples: list[dict],
    tokenizer,
    digit_token_ids: dict[int, int],
):
    batch = move_batch(batch, DEVICE)

    # Forward with decoder
    logits_post, late_hidden, output_digits = run_with_decoder(model, batch)
    # Forward without decoder
    logits_pre = run_without_decoder(model, batch)

    # Capture attention weights by re-running decoder math
    attn_map, injection_map = capture_attention_weights(
        model.decoder_module, batch, late_hidden, output_digits
    )

    logits_post = logits_post.float().cpu()
    logits_pre = logits_pre.float().cpu()
    late_hidden_cpu = late_hidden.float().cpu() if late_hidden is not None else None

    pred_pos = batch["prediction_positions"].cpu()  # (B, 11)
    result_digits = batch["result_digits"].cpu()  # (B, 11)
    num_result = batch["num_result_tokens"].cpu()

    # Aggregate stats
    norms_pre = []
    norms_delta = []
    ratios = []
    cosines = []
    logit_shifts = []
    rank_pre_list = []
    rank_post_list = []
    entropies = []
    correct_attn_list = []

    print(f"\n{'='*80}")
    print(f"  {label.upper()} TEMPLATES  ({len(examples)} examples)")
    print(f"{'='*80}")

    for bi in range(len(examples)):
        ex = examples[bi]
        n_digits = int(num_result[bi].item())
        text = tokenizer.decode(ex["input_ids"][:sum(ex["attention_mask"])])

        print(f"\n--- Example {bi}: a={ex['a']}, b={ex['b']}, result={ex['result']} ---")
        print(f"  Template: {ex['template'][:80]}")
        print(f"  Text: ...{text[-120:]}")

        if bi not in output_digits:
            print(f"  [No output_digits computed — encoder failed]")
            continue

        computed = output_digits[bi]
        expected = [int(result_digits[bi, d].item()) for d in range(n_digits)]
        print(f"  Computed digits: {computed[:n_digits]}  Expected: {expected}")

        for d in range(n_digits):
            pp = int(pred_pos[bi, d].item())
            if pp < 0:
                continue
            correct_digit = int(result_digits[bi, d].item())
            if correct_digit < 0:
                continue
            correct_tid = digit_token_ids[correct_digit]

            # Logit analysis
            digit_tids = [digit_token_ids[v] for v in range(10)]
            pre_digit_logits = logits_pre[bi, pp, digit_tids]
            post_digit_logits = logits_post[bi, pp, digit_tids]

            rank_pre = int((pre_digit_logits >= pre_digit_logits[correct_digit]).sum().item())
            rank_post = int((post_digit_logits >= post_digit_logits[correct_digit]).sum().item())

            delta_logit = float(post_digit_logits[correct_digit] - pre_digit_logits[correct_digit])

            pre_top = int(pre_digit_logits.argmax().item())
            post_top = int(post_digit_logits.argmax().item())

            rank_pre_list.append(rank_pre)
            rank_post_list.append(rank_post)
            logit_shifts.append(delta_logit)

            # Hidden state norms (at prediction position in late_hidden)
            if late_hidden_cpu is not None and bi in injection_map:
                h_pre = late_hidden_cpu[bi, pp]
                inj = injection_map[bi][pp]
                norm_pre = float(h_pre.norm().item())
                norm_delta = float(inj.norm().item())
                ratio = norm_delta / max(norm_pre, 1e-8)
                cos = float(F.cosine_similarity(h_pre.unsqueeze(0), inj.unsqueeze(0)).item())

                norms_pre.append(norm_pre)
                norms_delta.append(norm_delta)
                ratios.append(ratio)
                cosines.append(cos)
            else:
                norm_pre = norm_delta = ratio = cos = float("nan")

            # Attention analysis
            if bi in attn_map:
                aw = attn_map[bi][pp]  # (OUTPUT_DIGITS,)
                entropy = float(-(aw * (aw + 1e-8).log()).sum().item())
                correct_slot_attn = float(aw[d].item())
                entropies.append(entropy)
                correct_attn_list.append(correct_slot_attn)
            else:
                entropy = correct_slot_attn = float("nan")

            print(
                f"  Digit {d}: expect={correct_digit}  "
                f"pre_top={pre_top} post_top={post_top}  "
                f"rank {rank_pre}->{rank_post}  "
                f"Δlogit={delta_logit:+.2f}  "
                f"‖h‖={norm_pre:.1f} ‖Δ‖={norm_delta:.2f} ratio={ratio:.4f} cos={cos:.3f}  "
                f"attn[{d}]={correct_slot_attn:.3f} H={entropy:.2f}"
            )

    # Aggregate
    print(f"\n{'='*80}")
    print(f"  AGGREGATE — {label.upper()}")
    print(f"{'='*80}")
    if norms_pre:
        import numpy as np
        print(f"  ‖h_pre‖:  mean={np.mean(norms_pre):.1f}  std={np.std(norms_pre):.1f}")
        print(f"  ‖Δ‖:     mean={np.mean(norms_delta):.3f}  std={np.std(norms_delta):.3f}")
        print(f"  ‖Δ‖/‖h‖: mean={np.mean(ratios):.5f}  std={np.std(ratios):.5f}")
        print(f"  cos(h,Δ): mean={np.mean(cosines):.4f}  std={np.std(cosines):.4f}")
    if logit_shifts:
        import numpy as np
        print(f"  Δlogit_correct: mean={np.mean(logit_shifts):+.3f}  std={np.std(logit_shifts):.3f}")
        print(f"  rank_pre:  mean={np.mean(rank_pre_list):.2f}  (1=best)")
        print(f"  rank_post: mean={np.mean(rank_post_list):.2f}  (1=best)")
        n_improved = sum(1 for rp, ro in zip(rank_post_list, rank_pre_list) if rp < ro)
        n_same = sum(1 for rp, ro in zip(rank_post_list, rank_pre_list) if rp == ro)
        n_worse = sum(1 for rp, ro in zip(rank_post_list, rank_pre_list) if rp > ro)
        print(f"  Rank changes: {n_improved} improved, {n_same} same, {n_worse} worse")
    if entropies:
        import numpy as np
        print(f"  Attn entropy: mean={np.mean(entropies):.3f}  std={np.std(entropies):.3f}  (max={np.log(OUTPUT_DIGITS):.3f})")
        print(f"  Attn on correct slot: mean={np.mean(correct_attn_list):.4f}  std={np.std(correct_attn_list):.4f}")


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    digit_token_ids = get_digit_token_ids(tokenizer)
    print(f"Digit token IDs: {digit_token_ids}")

    print("Loading model...")
    model = Spirit20LlamaLM()

    ckpt = CHECKPOINT if CHECKPOINT.exists() else FALLBACK
    print(f"Loading checkpoint: {ckpt}")
    model.load_checkpoint(ckpt)
    model.to(DEVICE)
    model.eval()

    encoder = AdditionEncoder(tokenizer)

    for label, templates, seed in [
        ("train", TRAIN_TEMPLATES, SEED),
        ("novel", NOVEL_TEMPLATES, SEED + 1000),
    ]:
        batch, examples = build_batch(encoder, templates, N_EXAMPLES, seed)
        analyze_batch(label, model, batch, examples, tokenizer, digit_token_ids)

    print("\nDone.")


if __name__ == "__main__":
    main()
