"""CUB argument targets preserve incomplete training images without species defaults."""
from pathlib import Path

import torch

from embedded_programs.cub.program import BirdDB


def database():
    return BirdDB(torch.tensor([[90., 10., 80., 20.], [10., 90., 20., 80.]]),
                  ['color', 'shape'], [['red', 'blue'], ['round', 'long']],
                  [[0, 1], [2, 3]], ['a', 'b'])


def test_partial_training_labels_ignore_heldout_annotations_and_species(tmp_path):
    from embedded_programs.cub.arguments import training_targets
    annotations = tmp_path / 'annotations.txt'
    annotations.write_text('1 1 1 3\n1 2 1 4\n1 3 1 2\n2 1 0 4\n999 heldout-not-readable\n')
    rows = [{'id': str(i), 'input': {'image_id': i}, 'answer': 987} for i in (1, 2)]
    result = training_targets(rows, database(), annotations, min_certainty=3)
    assert [r['tool_target'] for r in result] == ['B 2 0 ;', 'B 0 0 ;']
    assert [r['known_categories'] for r in result] == [1, 0]
    rows[0]['answer'] = -123
    assert training_targets(rows, database(), annotations, min_certainty=3) == result


class Tokenizer:
    pad_token_id, eos_token_id, vocab_size = 0, 1, 128
    all_special_ids = [0, 1]

    def get_vocab(self):
        return {chr(i): i for i in range(128)}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def test_tensor_calls_use_same_species_lookup_and_reject_invalid_or_empty_calls():
    from embedded_programs.cub.tool import CubTool
    from embedded_programs.cub.program import BirdIdentifier
    torch.set_num_threads(2)
    tokenizer = Tokenizer()
    tool = CubTool(tokenizer, database(), device='cpu')
    values = ['1 1 ;', '2 2 ;', '0 2 ;', '0 0 ;', '3 1 ;', '1 ;', '1 1 1 ;',
              '-1 1 ;', '1.0 1 ;', '1 1', '1 1 ; 2', '1 1 ;;', '1 1 ; B 2 2 ;',
              '1x 1 ;', '10000000000000000000000000000000000001 1 ;', '1 1 ;' + ' ' * 300]
    completions = [tokenizer.encode(v) for v in values]
    # No image-level annotation, species label, or filename enters execution.
    result = tool.execute_many([{'answer': 10000}] * len(values), completions)
    assert result == [0, 1, 1] + [None] * (len(values) - 3)
    executor = BirdIdentifier(database(), rule='loglik')
    p, mask = executor.encode({'shape': 'long'})
    assert result[2] == int(executor(p[None], mask[None]).argmax(1))


def test_shared_argument_sft_keeps_image_gradient_and_family_end_token():
    from types import SimpleNamespace
    from embedded_programs.evaluation.paper_study.multimodal_text import MultimodalTextTool

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.))

        def forward(self, input_ids, pixel_values, logits_to_keep, **kwargs):
            assert input_ids[0, -1] == 4  # Configured Gemma-style end token, not Qwen's.
            logits = self.weight * pixel_values[:, :1] * torch.tensor([0., 0., 1., 0., 1.])
            return SimpleNamespace(logits=logits[:, None].expand(-1, logits_to_keep, -1))

    backend = MultimodalTextTool()
    backend.cfg = {'method': 'SFT', 'micro_batch': 1, 'response_prefix': 'B '}
    backend.model = Model()
    backend.tokenizer = SimpleNamespace(encode=lambda *a, **k: [2], pad_token_id=0)
    backend.end_id = 4
    backend.optimizer = torch.optim.SGD(backend.model.parameters(), lr=.1)

    def prepare(rows):
        backend.prompt_tokens += 2 * len(rows)
        return {'input_ids': torch.tensor([[1, 3]] * len(rows)),
                'attention_mask': torch.ones(len(rows), 2, dtype=torch.long),
                'pixel_values': torch.tensor([[r['image']] for r in rows])}

    backend.prepare_batch = prepare
    stats = backend.step([{'id': 'a', 'image': 1.}], {'a': {'tool_target': 'B 1 0 ;'}})
    assert stats['grad_norm'] > 0 and backend.model.weight > 0
    assert stats['target_tokens'] == 2
