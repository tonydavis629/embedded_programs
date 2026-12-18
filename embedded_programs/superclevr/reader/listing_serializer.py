"""Frozen zero-shot listing serialization from model outputs; no reference annotations."""
import json
import re

import torch

from embedded_programs.superclevr.data.dataset import COLORS, IMAGE_SIZE, MATERIALS, SIZES
from embedded_programs.superclevr.reader.listing_belief import DISPLAY_TO_FINE

PROMPT = (
    "List every vehicle in this image as a JSON array, one object per vehicle, ordered left to right. "
    "Each object has exactly these keys: \"bbox_2d\": [x1, y1, x2, y2]; "
    "\"color\": one of " + ", ".join(COLORS) + "; \"material\": \"metal\" (shiny, reflective) or \"rubber\" (matte); "
    "\"size\": \"large\" or \"small\"; \"type\": one of " + ", ".join(DISPLAY_TO_FINE) + ". "
    "Output only the JSON array.")


def parse_listing(text: str) -> list[dict]:
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for item in items:
        if not isinstance(item, dict) or "bbox_2d" not in item:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in item["bbox_2d"])
        except (TypeError, ValueError):
            continue
        shape = str(item.get("type", "")).lower().strip()
        out.append({"centre": ((x1 + x2) / 2, (y1 + y2) / 2), "bottom": y2, "color": str(item.get("color", "")).lower(),
                    "material": str(item.get("material", "")).lower(), "size": str(item.get("size", "")).lower(),
                    "shape": DISPLAY_TO_FINE.get(shape, shape)})
    return out


VALUES = {"color": COLORS, "material": MATERIALS, "size": SIZES}

def first_tokens(tokenizer) -> dict[str, torch.Tensor]:
    """First token id of every value word as it appears after ``"color":"`` (no leading space)."""
    out = {}
    for attribute, values in VALUES.items():
        ids = [tokenizer.encode(v, add_special_tokens=False)[0] for v in values]
        assert len(set(ids)) == len(ids), (attribute, ids)
        out[attribute] = torch.tensor(ids)
    return out


@torch.no_grad()
def attribute_beliefs(model, processor, images, prompts, texts, device, tokens) -> list[list[dict]]:
    """Teacher-force each generated listing; at every ``"attr":"`` the distribution over values.

    The assistant text is tokenized standalone with character offsets; its ids must equal the tail
    of the chat input, which the template guarantees (checked), so a value's first token is the
    token starting at the character after its key, and its distribution is the logit one before."""
    tok = processor.tokenizer
    convs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": p}]},
              {"role": "assistant", "content": [{"type": "text", "text": t}]}]
             for im, p, t in zip(images, prompts, texts)]
    inputs = processor.apply_chat_template(convs, add_generation_prompt=False, tokenize=True, return_dict=True,
                                           return_tensors="pt", processor_kwargs={"padding": True}).to(device)
    encoded = [tok(text, add_special_tokens=False, return_offsets_mapping=True) for text in texts]
    keep = max(len(e["input_ids"]) for e in encoded) + 3            # only the assistant tail's logits
    logits = model(**inputs, use_cache=False, logits_to_keep=keep).logits
    T = inputs["input_ids"].shape[1]
    out = []
    for b, (text, enc) in enumerate(zip(texts, encoded)):
        ids = inputs["input_ids"][b].tolist()
        n = len(enc["input_ids"])
        # the assistant text sits right before the closing <|im_end|>\n of the sequence
        tail_end = len(ids) - 2
        while tail_end > 0 and ids[tail_end] != tok.convert_tokens_to_ids("<|im_end|>"):
            tail_end -= 1
        offset = tail_end - n
        # the text's first token may merge with the template's newline; the rest must match
        if offset < 0 or ids[offset + 1:tail_end] != enc["input_ids"][1:]:
            out.append([])
            continue
        start_of = {span[0]: i for i, span in enumerate(enc["offset_mapping"])}
        objects, current, pos = [], {}, 0
        for match in re.finditer(r'"(color|material|size)":\s*"|\}', text):
            if match.group(0) == "}":
                if current:
                    objects.append(current)
                current = {}
                continue
            attribute = match.group(1)
            i = start_of.get(match.end())
            if i is None or i < 2:
                continue
            row = torch.log_softmax(logits[b, offset + i - 1 - (T - keep)].float(), -1)[tokens[attribute].to(device)]
            current[attribute] = torch.softmax(row, -1).cpu().tolist()
        out.append(objects)
    return out



def serialize_listing(text, belief):
    """Convert the generated boxes to native pixels, keeping the model's attribute laws."""
    objects = []
    for k, obj in enumerate(parse_listing(text)):
        cx, cy = obj['centre'][0] * IMAGE_SIZE[0] / 1000, obj['centre'][1] * IMAGE_SIZE[1] / 1000
        objects.append({'centre': [cx, cy], 'bottom': obj['bottom'] * IMAGE_SIZE[1] / 1000,
            **{key: obj[key] for key in ('color', 'material', 'size', 'shape')},
            'belief': belief[k] if k < len(belief) else {}})
    return {'text': text, 'objects': objects}
