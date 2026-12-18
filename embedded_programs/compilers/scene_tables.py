"""Lower Super-CLEVR's public finite domains to the existing executor's tables."""
import torch

from embedded_programs.compilers.finite import Domain, tabulate


def compile_vocabulary(space, part_space=None):
    from embedded_programs.superclevr.program.programs import ANY_ROLE, VALUE_DOMAINS, attribute_matches
    from embedded_programs.superclevr.program.program_inventory import PART_FILTER_VALUES
    from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, FILTER_ATTRIBUTES, FILTER_VALUES, format_answer
    from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES

    tensors = {}
    for a in FILTER_ATTRIBUTES:
        filters = Domain(a + '_filter', (None, *FILTER_VALUES[a]))
        values = Domain(a, space.values(a))
        selector = tabulate((filters, values),
                            lambda f, v: f is None or attribute_matches(a, f, v), dtype=torch.bool)
        combo = torch.as_tensor(space.combo_attribute(a)).clone()
        tensors['filter_' + a] = selector[:, combo]
        tensors['combo_' + a] = combo
        tensors['answer_' + a] = torch.tensor([ANSWER_INDEX[format_answer(v)] for v in values.values])
    if part_space is not None:
        roles = {name: i for i, name in enumerate(part_space.role_names)}
        tensors['roles'] = torch.tensor([-1 if r == ANY_ROLE else roles.get(r, len(roles))
                                         for r in VALUE_DOMAINS['parts_role']])
        for a in PART_ATTRIBUTES:
            domain = dict(part_space.attributes)[a]
            tensors['value_' + a] = torch.tensor([-1] + [domain.index(v) if v in domain else len(domain)
                                                        for v in PART_FILTER_VALUES[a]])
    return tensors


def compile_parts(part_space):
    from embedded_programs.superclevr.data.parts import PART_KEYS

    tensors = {
        'part_roles': torch.tensor([part_space.role_names.index(r) for r in part_space.roles]),
        'part_values': torch.as_tensor(part_space.value_table).clone(),
        'part_slots': torch.as_tensor(part_space.slots).clone(),
        'part_keys': torch.stack([torch.as_tensor(part_space.key_part_of_shape(k)) for k in PART_KEYS]),
    }
    for column, (attribute, values) in enumerate(part_space.attributes):
        ids = tensors['part_values'][column]
        query = torch.nn.functional.one_hot(ids.clamp_min(0), len(values)).float()
        query[0] = 0  # inherited is read from the object's body, not a colored state
        tensors['part_query_' + attribute] = query
    return tensors


def vocabulary_views(tensors, part_space=None):
    """The canonical tuple consumed by ``belief_tables.argument_tables``."""
    from embedded_programs.superclevr.data.dataset import FILTER_ATTRIBUTES
    from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES

    return ({a: tensors['filter_' + a] for a in FILTER_ATTRIBUTES},
            {a: tensors['combo_' + a] for a in FILTER_ATTRIBUTES},
            tensors['roles'] if part_space is not None else None,
            {a: tensors['value_' + a] for a in PART_ATTRIBUTES} if part_space is not None else {})
