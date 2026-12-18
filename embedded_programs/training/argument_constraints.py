"""Finite public numeric-call grammar shared by generation and policy scoring."""
import torch


class NumericCallConstraint(torch.nn.Module):
    """Canonical bounded integer slots, then a semicolon; no example labels."""
    def __init__(self, tokenizer, sizes):
        super().__init__()
        edges = [{} for _ in range(len(sizes) + 2)]
        terminal, dead = len(sizes), len(sizes) + 1
        for position, maximum in enumerate(sizes):
            for value in range(maximum + 1):
                suffix = ' ;' if position == len(sizes) - 1 else ' '
                tokens = tokenizer.encode(str(value) + suffix, add_special_tokens=False)
                node = position
                for index, token in enumerate(tokens):
                    last = index == len(tokens) - 1
                    if token not in edges[node]:
                        if last:
                            edges[node][token] = position + 1
                        else:
                            edges[node][token] = len(edges)
                            edges.append({})
                    elif last and edges[node][token] != position + 1:
                        raise ValueError('numeric tokenization is not prefix-separable')
                    node = edges[node][token]
        edges[terminal][tokenizer.eos_token_id] = terminal
        edges[dead][tokenizer.eos_token_id] = dead
        width = max(map(len, edges))
        allowed = torch.full((len(edges), width), -1, dtype=torch.long)
        following = torch.full_like(allowed, dead)
        for node, choices in enumerate(edges):
            for column, (token, destination) in enumerate(sorted(choices.items())):
                allowed[node, column], following[node, column] = token, destination
        self.register_buffer('allowed', allowed)
        self.register_buffer('following', following)
        self.dead = dead

    def advance(self, state, token):
        match = self.allowed[state] == token[:, None]
        destination = self.following[state].gather(1, match.long().argmax(1)[:, None]).squeeze(1)
        return torch.where(match.any(1), destination, self.dead)

    def processor(self, prompt_width, offset=0):
        """Create one stateful processor per independent generation batch (``offset``: its first prompt)."""
        grammar = self
        class Processor:
            def __init__(self):
                self.state, self.seen = None, prompt_width

            def __call__(self, input_ids, scores):
                if self.state is None:
                    self.state = torch.zeros(len(input_ids), dtype=torch.long, device=input_ids.device)
                for column in range(self.seen, input_ids.shape[1]):
                    self.state = grammar.advance(self.state, input_ids[:, column])
                self.seen = input_ids.shape[1]
                allowed = grammar.allowed[self.state]
                selected = scores.gather(1, allowed.clamp_min(0)).masked_fill(allowed < 0, -torch.inf)
                # Scatter padded entries onto a sentinel vocabulary column, then
                # discard it. Otherwise duplicate padding could overwrite token 0.
                result = scores.new_full((len(scores), scores.shape[1] + 1), -torch.inf)
                columns = torch.where(allowed >= 0, allowed, scores.shape[1])
                result.scatter_(1, columns, selected)
                return result[:, :-1]
        return Processor()

    def logprobs(self, logits, ids, n_prompt, *, first, completion_mask):
        """Score teacher-forced tokens under the exact same constrained policy."""
        state = torch.zeros(len(ids), dtype=torch.long, device=ids.device)
        choices, valid = [], []
        for column in range(logits.shape[1]):
            token = ids[:, first + column]
            allowed = self.allowed[state]
            choices.append(allowed)
            valid.append((allowed == token[:, None]).any(1))
            state = torch.where(completion_mask[:, column], self.advance(state, token), state)
        allowed = torch.stack(choices, 1)
        valid = torch.stack(valid, 1)
        if not bool((valid | ~completion_mask).all()):
            raise ValueError('teacher trace is outside the public argument grammar')
        candidate = logits.gather(2, allowed.clamp_min(0)).masked_fill(allowed < 0, -torch.inf)
        chosen = logits.gather(2, ids[:, first:, None]).squeeze(-1)
        return torch.where(completion_mask, chosen - candidate.logsumexp(-1), 0.)
