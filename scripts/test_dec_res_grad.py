"""Test: decoder_residual_loss gradient flow with real model + gradient checkpointing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from embedded_programs.constants import MODELS_ROOT, DTYPE
from embedded_programs.models.addition.llama_addition import Spirit20LlamaLM
from embedded_programs.runtime import load_llama_tokenizer

device = torch.device("cuda")
tokenizer = load_llama_tokenizer()
digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
print(f"digit_token_ids: {digit_token_ids}")

model = Spirit20LlamaLM(encoder_layer=4, decoder_layer=15)
model.load_baseline_checkpoint(MODELS_ROOT / "llama_addition" / "phase1_final.pt")
model.to(device)
model.freeze_middle_layers()
model.model.gradient_checkpointing_enable()
model.train()

from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import collate_examples, move_batch
import random

enc = AdditionEncoder(tokenizer)
rng = random.Random(42)
from embedded_programs.constants import TRAIN_TEMPLATES
samples = [enc.build_sample(rng, TRAIN_TEMPLATES, width=10, training=True) for _ in range(4)]
batch = move_batch(collate_examples(samples), device)

with torch.autocast(device_type="cuda", dtype=DTYPE):
    outputs = model(batch)
    dec_res_loss = model.decoder_residual_loss(digit_token_ids)

print(f"\ndec_res_loss = {dec_res_loss.item():.6f}")
print(f"requires_grad = {dec_res_loss.requires_grad}")

dec_res_loss.backward()

print("\nGradients after dec_res_loss.backward():")
for name, p in model.decoder_module.named_parameters():
    if p.grad is not None:
        print(f"  {name}: grad_norm = {p.grad.norm().item():.6f}")
    else:
        print(f"  {name}: grad = None")

# Manual SGD step
with torch.no_grad():
    for p in model.decoder_module.parameters():
        if p.grad is not None:
            p.sub_(p.grad * 1.0)
model.decoder_module.zero_grad()

with torch.autocast(device_type="cuda", dtype=DTYPE):
    outputs2 = model(batch)
    dec_res_loss2 = model.decoder_residual_loss(digit_token_ids)

print(f"\ndec_res_loss after update: {dec_res_loss2.item():.6f} (was {dec_res_loss.item():.6f})")
print(f"delta: {dec_res_loss2.item() - dec_res_loss.item():.6f}")
model.model.gradient_checkpointing_disable()
