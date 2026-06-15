import torch

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.models.addition.gpt2_models import HybridGPT2LM
from embedded_programs.evaluation import evaluate_arithmetic, evaluate_perplexity, evaluate_lambada
from embedded_programs.constants import TRAIN_TEMPLATES, NOVEL_TEMPLATES, SHORT_LENGTHS
from embedded_programs.data.language import load_or_prepare_language_chunks

setup_environment()

device = torch.device("cuda")
tokenizer = load_tokenizer()

checkpoint_path = "/home/data/models/embedded_programs/embedded_program_experiment_20260313_045234/phase2_final.pt"

hybrid = HybridGPT2LM(layer_index=6)
payload = torch.load(checkpoint_path, map_location="cpu")
state = payload["hybrid_state_dict"]
filtered = {k: v for k, v in state.items() if "gate" not in k and "last_gate" not in k}
hybrid.load_state_dict(filtered, strict=False)
hybrid.to(device)
hybrid.eval()
hybrid.set_digit_token_ids([tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)])

print("=== Arithmetic (train templates) ===")
result = evaluate_arithmetic(hybrid, tokenizer, device, num_examples=2000, templates=TRAIN_TEMPLATES, seed=42)
print(f"  exact_match: {result['exact_match']:.4f}")
print(f"  digit_accuracy: {result['digit_accuracy']:.4f}")
print(f"  carry_accuracy: {result['carry_accuracy']}")

print("\n=== Arithmetic (novel templates) ===")
result_novel = evaluate_arithmetic(hybrid, tokenizer, device, num_examples=1000, templates=NOVEL_TEMPLATES, seed=43)
print(f"  exact_match: {result_novel['exact_match']:.4f}")
print(f"  digit_accuracy: {result_novel['digit_accuracy']:.4f}")

print("\n=== Arithmetic (distractor) ===")
result_dist = evaluate_arithmetic(hybrid, tokenizer, device, num_examples=1000, templates=TRAIN_TEMPLATES, seed=44, distractor=True)
print(f"  exact_match: {result_dist['exact_match']:.4f}")
print(f"  digit_accuracy: {result_dist['digit_accuracy']:.4f}")

print("\n=== Shorter operands ===")
for width in SHORT_LENGTHS:
    r = evaluate_arithmetic(hybrid, tokenizer, device, num_examples=500, templates=TRAIN_TEMPLATES, seed=45 + width, width=width)
    print(f"  width={width}: exact_match={r['exact_match']:.4f} digit_accuracy={r['digit_accuracy']:.4f}")

print("\n=== Perplexity ===")
val_chunks = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)
ppl = evaluate_perplexity(hybrid, val_chunks, device)
print(f"  perplexity: {ppl:.2f}")

print("\n=== LAMBADA ===")
lambada = evaluate_lambada(hybrid, tokenizer, device, num_examples=256)
print(f"  accuracy: {lambada:.4f}")
