import torch
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerBase

from embedded_programs.constants import LAMBADA_NAME, LANGUAGE_CHUNK_ROOT, SEQ_LEN, WIKITEXT_NAME


def load_or_prepare_language_chunks(
    tokenizer: PreTrainedTokenizerBase,
    split: str,
    max_chunks: int | None = None,
    tokenizer_name: str = "gpt2",
) -> torch.Tensor:
    full_cache_path = LANGUAGE_CHUNK_ROOT / f"wikitext103_{tokenizer_name}_{split}_seq{SEQ_LEN}.pt"
    cache_name = (
        f"wikitext103_{tokenizer_name}_{split}_seq{SEQ_LEN}_chunks{max_chunks}.pt"
        if max_chunks is not None
        else f"wikitext103_{tokenizer_name}_{split}_seq{SEQ_LEN}.pt"
    )
    cache_path = LANGUAGE_CHUNK_ROOT / cache_name
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        chunks = payload["chunks"]
        if max_chunks is not None:
            return chunks[:max_chunks]
        return chunks
    if max_chunks is not None and full_cache_path.exists():
        payload = torch.load(full_cache_path, map_location="cpu")
        return payload["chunks"][:max_chunks]

    dataset = load_dataset(*WIKITEXT_NAME, split=split)
    eos_token_id = tokenizer.eos_token_id
    batch_size = 2048
    token_buffer: list[int] = []
    chunk_tensors: list[torch.Tensor] = []
    produced_chunks = 0

    progress = tqdm(range(0, len(dataset), batch_size), desc=f"tokenize_{split}", leave=False)
    for start in progress:
        stop = min(start + batch_size, len(dataset))
        texts = [text for text in dataset[start:stop]["text"] if text and text.strip()]
        if not texts:
            continue
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in encoded:
            token_buffer.extend(ids)
            token_buffer.append(eos_token_id)

        usable = (len(token_buffer) // SEQ_LEN) * SEQ_LEN
        if usable <= 0:
            continue
        rows = torch.tensor(token_buffer[:usable], dtype=torch.long).view(-1, SEQ_LEN)
        if max_chunks is not None and produced_chunks + rows.size(0) >= max_chunks:
            needed = max_chunks - produced_chunks
            if needed > 0:
                chunk_tensors.append(rows[:needed].clone())
            token_buffer = token_buffer[needed * SEQ_LEN :]
            produced_chunks = max_chunks
            break
        chunk_tensors.append(rows.clone())
        produced_chunks += rows.size(0)
        token_buffer = token_buffer[usable:]

    if not chunk_tensors:
        raise RuntimeError(f"No language chunks produced for split '{split}'.")

    array = torch.cat(chunk_tensors, dim=0)
    torch.save({"chunks": array}, cache_path)
    if max_chunks is not None:
        return array[:max_chunks]
    return array


def load_lambada_texts(limit: int | None = None) -> list[str]:
    dataset = load_dataset(*LAMBADA_NAME, split="test")
    texts = [text for text in dataset["text"] if text and text.strip()]
    if limit is not None:
        texts = texts[:limit]
    return texts


class LanguageBatchSource:
    def __init__(self, chunks: torch.Tensor, seed: int):
        self.chunks = chunks
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.order = torch.randperm(len(chunks), generator=self.generator)
        self.index = 0

    def next_chunk(self) -> torch.Tensor:
        if self.index >= len(self.order):
            self.order = torch.randperm(len(self.chunks), generator=self.generator)
            self.index = 0
        item = self.chunks[self.order[self.index]]
        self.index += 1
        return item.clone()
