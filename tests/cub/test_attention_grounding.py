"""Each grounding arm uses the compiled bird scoring rule it trained with."""

from scripts.eval.cub_attention.attention_grounding import arm_rule


def test_arm_rule_can_differ_from_table_one_rule():
    config = {"rule": "loglik"}
    assert arm_rule(config, {"name": "exact"}) == "loglik"
    assert arm_rule(config, {"name": "mean_match", "rule": "tool"}) == "tool"


def test_cross_image_floor_never_scores_same_image_and_is_batch_independent():
    import torch
    from scripts.eval.cub_attention.attention_grounding import grounding

    class FixedHead:
        def attention(self, hidden, mask):
            return hidden.transpose(1, 2)

    hidden = torch.zeros(4, 8, 3)
    parts = torch.zeros(4, 15, 3)
    for i in range(4):
        beak, back = i % 3, (i + 1) % 3
        hidden[i, beak, 0] = hidden[i, back, 1] = 1
        hidden[i, :, 2] = 1 / 8
        parts[i, 0] = torch.tensor([back, 0, 1])
        parts[i, 1] = torch.tensor([beak, 0, 1])
    kwargs = dict(head=FixedHead(), hidden=hidden, mask=torch.ones(4, 8),
        grids=[(4, 2)] * 3 + [(2, 4)], parts=parts, diags=torch.ones(4),
        cats=['bill_shape', 'back_color', 'shape'], sigma=.2, n_perm=2,
        device='cpu', shift_parts=True)
    one = grounding(**kwargs, batch=1)
    all_rows = grounding(**kwargs, batch=192)
    assert one['accuracy'] == all_rows['accuracy']
    assert one['n'] == all_rows['n'] == 6  # Unique-shape image has no different-image partner.
    assert one['accuracy'] < 1
