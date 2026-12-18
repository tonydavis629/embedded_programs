"""An untrained postfix prior fills both halves of a comparison: the second half's blocks follow the first's."""
import torch
from torch import nn

from embedded_programs.superclevr.program.program_inventory import Inventory
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.reader.heads import LexicalProgramHead


class WordTokenizer:
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]}


def untrained_program(question, program, keys):
    torch.manual_seed(0)
    tokenizer, embedding = WordTokenizer(), nn.Embedding(2000, 512)
    inventory = Inventory(keys, [0] * len(keys))
    head = LexicalProgramHead(n_skeletons=len(keys), embedding=embedding, tokenizer=tokenizer, hidden=32, dim=32,
                              n_layers=1, skeleton_keys=keys,
                              lexicon={'car': ['cars'], 'bus': ['buses']})
    ids = torch.tensor([tokenizer(question)['input_ids']])
    _, slots = head(torch.randn(1, ids.shape[1], 32), torch.ones_like(ids, dtype=torch.float), ids)
    skeleton, values = inventory.encode(parse(program))
    used = inventory.used[skeleton]
    return slots[0, skeleton].argmax(-1)[used].tolist(), torch.tensor(values)[used].tolist()


def test_equality_halves_read_their_own_objects_and_parts():
    question = 'is the hood of the red car the same color as the roof of the bus that is left of the cyan thing'
    program = ['scene', 'filter_color=red', 'filter_shape=car', 'unique', 'part_of=hood', 'query_pcolor',
               'scene', 'filter_color=cyan', 'unique', 'relate=left', 'filter_shape=bus', 'unique', 'part_of=roof',
               'query_pcolor', 'equal_color']
    keys = ['scene unique part_of query_pcolor scene unique relate unique part_of query_pcolor equal_color',
            'scene unique relate unique relate unique count']
    predicted, reference = untrained_program(question, program, keys)
    assert predicted == reference


def test_count_comparison_halves_read_their_own_sets_and_parts():
    question = 'are there fewer red cars with a blue hood than buses with a large wheel'
    program = ['scene', 'filter_color=red', 'filter_shape=car', 'parts_role=hood', 'filter_pcolor=blue', 'owners',
               'count', 'scene', 'filter_shape=bus', 'parts_role=wheel', 'filter_psize=large', 'owners', 'count',
               'less_than']
    keys = ['scene parts_role owners count scene parts_role owners count less_than', 'scene count']
    predicted, reference = untrained_program(question, program, keys)
    assert predicted == reference
