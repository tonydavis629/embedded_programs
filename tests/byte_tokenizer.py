"""A byte-level tokenizer stub for tests that need encode/decode without model files."""


class ByteTokenizer:
    pad_token_id, eos_token_id, vocab_size = 0, 1, 128
    all_special_ids = [0, 1]

    def get_vocab(self):
        return {chr(i): i for i in range(128)}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))
