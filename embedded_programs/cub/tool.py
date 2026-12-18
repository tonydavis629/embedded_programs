"""Generated attribute token IDs -> tensor interpreter -> shared compiled bird lookup."""
import torch
import torch.nn.functional as F

from embedded_programs.cub.program import BirdIdentifier
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.core.program_interpreter import ByteProgramInterpreter


def instruction(db):
    lines = ['Inspect the bird image and report attribute arguments, not a species name.',
        f'Write B followed by exactly {len(db.categories)} space-separated integers and a final semicolon.',
        'Each integer selects a value from its category below. Use 0 for an unobserved or unknown category.',
        'Keep the category order. Write only the call. Do not add an explanation.']
    for k, (category, values) in enumerate(zip(db.categories, db.values), 1):
        lines.append(f'{k}. {category}: ' + ', '.join(f'{i}={v}' for i, v in enumerate(values, 1)))
    return '\n'.join(lines)


class CubInterpreter(ByteProgramInterpreter):
    """Strict bounded decimal slots; malformed/all-unknown calls have no prediction."""
    def __init__(self, tokenizer, n_values):
        super().__init__(tokenizer, max_program_bytes=256)
        self.register_buffer('sizes', torch.tensor(n_values))

    def forward(self, ids):
        byte, present = self._reconstruct_bytes(ids)
        b, width = byte.shape
        col = torch.arange(width, device=ids.device)[None].expand(b, -1)
        digit = present & (byte >= 48) & (byte <= 57)
        previous = F.pad(digit[:, :-1], (1, 0))
        starts = digit & ~previous
        slot = (starts.long().cumsum(1) - 1).clamp(0, len(self.sizes) - 1)
        start_pos = torch.where(starts, col, 0).cummax(1).values
        ends = torch.zeros(b, len(self.sizes), dtype=torch.long, device=ids.device)
        ends.scatter_reduce_(1, slot, torch.where(digit, col, 0), reduce='amax')
        place = (ends.gather(1, slot) - col).clamp(0, 1)
        numbers = torch.zeros_like(ends)
        numbers.scatter_add_(1, slot, torch.where(digit, (byte - 48) * (10 ** place), 0))
        terminator = present & (byte == 59)
        end_pos = torch.where(terminator, col, width).amin(1)
        allowed = ~present | (byte == 32) | digit | terminator | ((col == 0) & (byte == 66))
        valid = ((starts.sum(1) == len(self.sizes)) & (terminator.sum(1) == 1)
                 & allowed.all(1) & (byte[:, 0] == 66)
                 & (~digit | ((col < end_pos[:, None]) & (col - start_pos < 2))).all(1)
                 & ((numbers >= 0) & (numbers <= self.sizes)).all(1))
        # The command letter and each number must be separated by whitespace.
        prior_byte = F.pad(byte[:, :-1], (1, 0))
        valid &= (~starts | (prior_byte == 32)).all(1)
        keep = ((ids == self.eos_id).cumsum(1) == 0) & (ids != self.pad_id)
        valid &= (self.tok_nbytes[ids] * keep).sum(1) <= self.LMAX
        mask = numbers > 0
        return numbers, mask, valid & mask.any(1)


class CubTool:
    def __init__(self, tokenizer, db, *, device):
        self.device, self.tokenizer = device, tokenizer
        self.prefix = tokenizer.encode('B ', add_special_tokens=False)
        self.pad_id = tokenizer.pad_token_id
        self.interpreter = CubInterpreter(tokenizer, [len(v) for v in db.values]).to(device)
        self.executor = BirdIdentifier(db, rule='loglik').to(device)

    @torch.no_grad()
    def execute_values(self, rows, values):
        """Native call arguments: value codes are written as the B call and read by the same interpreter."""
        return self.execute_many(rows, [self.tokenizer.encode(' '.join(map(str, v)) + ';', add_special_tokens=False)
                                        if v is not None else [] for v in values])

    @torch.no_grad()
    def execute_many(self, rows, completions):
        ids, _ = pad_ids([self.prefix + list(c) for c in completions], self.pad_id)
        values, mask, valid = self.interpreter(ids.to(self.device))
        probabilities = F.one_hot((values - 1).clamp(0, self.executor.n_values - 1),
                                 self.executor.n_values).float()
        prediction = self.executor(probabilities, mask.float()).argmax(-1)
        return [int(p) if ok else None for p, ok in zip(prediction.tolist(), valid.tolist())]
