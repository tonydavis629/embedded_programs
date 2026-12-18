"""The lexical program adapter reads slot values from the question words, in postfix order."""
import torch
from torch import nn

from embedded_programs.superclevr.program.program_inventory import Inventory
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.reader.heads import GROUPS, LexicalProgramHead, coverage_loss


class WordTokenizer:
    """One id per whitespace word; value words and question words share ids."""
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False):
        return {'input_ids': [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]}


def head_and_ids(question, keys, **kwargs):
    torch.manual_seed(0)
    tokenizer = WordTokenizer()
    embedding = nn.Embedding(2000, 512)
    head = LexicalProgramHead(n_skeletons=len(keys), embedding=embedding, tokenizer=tokenizer, hidden=32,
                              dim=32, n_layers=1, skeleton_keys=keys, **kwargs)
    ids = torch.tensor([tokenizer(question)['input_ids']])
    return head, ids


def test_mentions_prefer_part_names_and_merge_shape_names():
    question = 'what color is the left headlight of the red car that is behind the school bus'
    head, ids = head_and_ids(question, ['scene count'])
    cosine, _ = head.lexical(ids)
    found = head.mentions(cosine, torch.ones_like(ids, dtype=torch.float))[0]
    words = question.split()
    named = {(words[t], GROUPS[g]) for t, g in found.nonzero().tolist()}
    assert named == {('left', 'part'), ('red', 'color'), ('car', 'shape'), ('behind', 'relation'),
                     ('school', 'shape')}


def test_untrained_reader_fills_chain_blocks_in_postfix_order():
    question = 'how many large things are left of the red car that is behind the cyan bus'
    program = parse(['scene', 'filter_color=cyan', 'filter_shape=bus', 'unique', 'relate=behind',
                     'filter_color=red', 'filter_shape=car', 'unique', 'relate=left', 'filter_size=large', 'count'])
    key = 'scene unique relate unique relate count'
    inventory = Inventory([key, 'scene count'], [0, 0])
    head, ids = head_and_ids(question, inventory.keys)
    hidden = torch.randn(1, ids.shape[1], 32)
    _, slots = head(hidden, torch.ones_like(ids, dtype=torch.float), ids)
    skeleton, values = inventory.encode(program)
    used = inventory.used[skeleton]
    assert slots[0].argmax(-1)[used].tolist() == torch.tensor(values)[used].tolist()


def test_coverage_counts_missed_and_repeated_reads():
    # two color slots used by skeleton 0, one by skeleton 1; one color word at token 0
    slot_group = torch.tensor([GROUPS.index('color')] * 2)
    used = torch.tensor([[True, True], [True, False]])
    mentions = torch.zeros(1, 2, len(GROUPS))
    mentions[0, 0, GROUPS.index('color')] = 1.
    both_read = torch.tensor([[[1., 1.], [0., 0.]]])            # [B, T, S]: both slots on the word
    one_read = torch.tensor([[[1., 0.], [0., 1.]]])
    first, second = torch.log(torch.tensor([[1., 1e-9]])), torch.log(torch.tensor([[1e-9, 1.]]))
    close = lambda value, target: abs(float(value) - target) < 1e-6
    assert close(coverage_loss(both_read, mentions, first, used, slot_group), 1.)    # read twice
    assert close(coverage_loss(one_read, mentions, first, used, slot_group), 0.)
    assert close(coverage_loss(both_read, mentions, second, used, slot_group), 0.)   # one used slot reads it
    none = torch.zeros(1, 2, 2)
    assert close(coverage_loss(none, mentions, second, used, slot_group), 1.)        # missed


def test_public_synonyms_are_read_as_their_values():
    question = 'how many matte things are behind the big bikes'
    head, ids = head_and_ids(question, ['scene count'], lexicon={'rubber': ['matte'], 'large': ['big'],
                                                                 'bicycle': ['bike', 'bikes']})
    cosine, learned = head.lexical(ids)
    found = head.mentions(cosine, torch.ones_like(ids, dtype=torch.float))[0]
    words = question.split()
    assert {(words[t], GROUPS[g]) for t, g in found.nonzero().tolist()} == {
        ('matte', 'material'), ('behind', 'relation'), ('big', 'size'), ('bikes', 'shape')}
    assert torch.isfinite(learned).all()
