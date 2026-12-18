import pytest
import torch

from tests.resources import needs_gpu, needs_qwen, needs_superclevr_images

pytestmark = [pytest.mark.slow, needs_gpu, needs_qwen, needs_superclevr_images]

QUESTIONS = ["Are there the same number of big cyan metallic jets and purple bicycles?",
             "How many things?"]


@pytest.fixture(scope="module")
def vlm():
    from embedded_programs.superclevr.reader.vlm import load_image, load_vlm
    device = f"cuda:{torch.cuda.device_count() - 1}" if torch.cuda.device_count() > 1 else "cuda"
    model, processor = load_vlm(read_layer=None, device=device)
    return model, processor, [load_image(0), load_image(1)], device


def test_selections_cover_image_and_exact_question(vlm):
    from embedded_programs.superclevr.reader.vlm import prepare_inputs
    model, processor, images, device = vlm
    inputs, image_select, question_select = prepare_inputs(processor, images, QUESTIONS, device)
    assert image_select.sum(1).tolist() == [300, 300]
    for row, question in zip(range(2), QUESTIONS):
        ids = inputs["input_ids"][row][question_select[row]]
        assert processor.tokenizer.decode(ids) == question


def test_truncated_read_equals_full_hidden_state_and_lora_is_live(vlm):
    from embedded_programs.core.lm_family import text_decoder, truncate_layers
    from embedded_programs.superclevr.reader.vlm import attach_lora, prepare_inputs, read_hidden, inner_model
    model, processor, images, device = vlm
    layer = 12
    inputs, _, _ = prepare_inputs(processor, images, QUESTIONS, device)
    with torch.no_grad():
        full = inner_model(model)(**inputs, use_cache=False, output_hidden_states=True).hidden_states[layer]
        truncate_layers(model, layer)
        text_decoder(model).norm = torch.nn.Identity()
        truncated = read_hidden(model, inputs)[1]
    real = inputs["attention_mask"].bool()
    assert torch.equal(full[real], truncated[real])
    peft = attach_lora(model, rank=4, alpha=8, dropout=0.0, read_layer=layer)
    names = [n for n, _ in peft.named_parameters() if "lora_B" in n]
    assert any("linear_attn.in_proj_qkv" in n for n in names) and any("self_attn.q_proj" in n for n in names)
    assert not any("visual" in n for n in names)
    with torch.no_grad():
        for n, p in peft.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)
        embeddings, on = read_hidden(peft, inputs)
        with peft.disable_adapter():
            embeddings_off, off = read_hidden(peft, inputs)
    assert torch.equal(embeddings[real], embeddings_off[real])            # LoRA never touches the vision tokens
    assert torch.equal(off[real], truncated[real]) and not torch.allclose(on[real], off[real])


def test_cached_answer_scores_equal_full_sequence_scores():
    from embedded_programs.superclevr.reader.text_baseline import ANSWER_INSTRUCTION, _continuations, variant_scores
    from embedded_programs.superclevr.reader.vlm import load_image, load_vlm, chat
    device = f"cuda:{torch.cuda.device_count() - 1}" if torch.cuda.device_count() > 1 else "cuda"
    model, processor = load_vlm(read_layer=None, device=device)
    images, questions = [load_image(3), load_image(4)], ["What color is the large bus?", "How many cars are there?"]
    scores = variant_scores(model, processor, images, questions, device)
    tokens, lengths, _ = _continuations(processor.tokenizer)
    inputs = chat(processor, images, [f"{q}\n{ANSWER_INSTRUCTION}" for q in questions], generation=True, device=device)
    for a in (0, 5, int(lengths.argmax())):
        ids = tokens[a, :lengths[a]].to(device)
        full = {k: v for k, v in inputs.items()}
        full["input_ids"] = torch.cat([inputs["input_ids"], ids.expand(2, -1)], 1)
        full["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones(2, len(ids), dtype=torch.long, device=device)], 1)
        full["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros(2, len(ids), dtype=torch.long, device=device)], 1)
        with torch.no_grad():
            logits = model(**full, use_cache=False, logits_to_keep=len(ids) + 1).logits[:, :-1].float()
        expected = logits.log_softmax(-1).gather(2, ids.expand(2, -1)[..., None]).squeeze(-1).sum(1)
        assert torch.allclose(scores[:, a], expected, atol=0.15), (a, scores[:, a], expected)
