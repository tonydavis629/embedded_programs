"""External text baseline: predicted DSL/part arguments, then compiled hard execution.

Parsing belongs exclusively to this text-tool control. SPACE receives tensors and never
calls this parser. Both controls share the public listing and frozen program inventory.
"""
import json

import torch

from embedded_programs.superclevr.program.belief_executor import execute_programs
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.programs import FUNCTIONS, VALUE_DOMAINS, parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief, argmax_scene
from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
from embedded_programs.superclevr.data.parts import PARTS_BY_SHAPE, part_key
from embedded_programs.superclevr.reader.listing_belief import DISPLAY_TO_FINE


def object_parts(obj):
    """Part keys of one listed object's fine shape, mapped to their part names."""
    fine = DISPLAY_TO_FINE.get(obj['shape'], obj['shape'])
    return {part_key(p): p for p in PARTS_BY_SHAPE.get(fine, ())}


def interface_examples():
    """Unpaired public syntax examples; no dataset question or reference program is used."""
    return [
        {'program': ['scene', 'count'], 'parts': []},
        {'program': ['scene', 'filter_color=red', 'count'], 'parts': []},
        {'program': ['scene', 'filter_shape=sedan', 'unique', 'part_of=hood', 'query_pcolor'],
         'parts': [[0, 'hood', 'blue', 'metal', 'small']]},
    ]


class SuperClevrTool:
    """A bounded public program and per-listed-object part override interface."""

    def __init__(self, inventory, inputs, device):
        self.inventory, self.inputs, self.device = inventory, inputs, device
        self.part_space = default_part_space(DEFAULT_SPACE)
        self.part_indices = {name: i for i, name in enumerate(self.part_space.names)}
        operations = {name: {'inputs': spec.inputs, 'output': spec.output,
                             **({'values': VALUE_DOMAINS[name]} if spec.takes_value else {})}
                      for name, spec in FUNCTIONS.items()}
        # The text arm adds the JSON-object reply format and JSON examples; the native
        # tool schema (`rules`) shows the same examples as call arguments.
        arguments = (
            'The program is a postfix list of function or function=value strings: operands '
            'precede their operator. Filter at most once per attribute in a filter chain. '
            'Removing filters and =values must give one of the allowed skeletons below. '
            'Parts is a list of [object_slot, part_key, color, material, size] overrides; '
            'unmentioned parts inherit the body attributes. Object slots are the supplied '
            'listing indices. Never add an answer field or prose. Execution commits the '
            'supplied body distributions to their most likely values. Use the image to '
            'predict part attributes. Every complete program starts with "scene". '
            'Write each operation as a separate JSON string; never return a whole skeleton '
            'as one string. Operations with values must include = and one allowed value, '
            'such as "filter_color=red", "relate=left" or "part_of=hood". '
            'Use exact part_keys from the listing, including underscores. ')
        inventory_text = ('\nOperations: ' + json.dumps(operations, separators=(',', ':'))
            + '\nAllowed skeletons (schemas, not JSON output strings):\n' + '\n'.join(inventory.keys))
        self.instruction = ('Return exactly one JSON object with keys "program" and "parts". ' + arguments
            + 'The syntax examples below are not solutions to the current question.\n'
            + '\n'.join(json.dumps(x) for x in interface_examples()) + inventory_text)
        self.rules = (arguments + 'Syntax examples, not solutions to the current question: '
            + '; '.join(f"program={json.dumps(x['program'])}, parts={json.dumps(x['parts'])}" for x in interface_examples())
            + '. Omitted parts means no overrides.' + inventory_text)

    def body(self, row):
        """Expose exactly the listing attribute laws available to SPACE, plus the question."""
        image = row['input']['image_index']
        listing, scene = self.inputs.listing(image), self.inputs.base_scene(image)
        objects = []
        dimensions = [len(values) for _, values in DEFAULT_SPACE.attributes]
        for slot, obj in enumerate(listing['objects'][:self.inputs.n_slots]):
            fine = DISPLAY_TO_FINE.get(obj['shape'], obj['shape'])
            joint = scene.attrs[0, slot].reshape(dimensions)
            probabilities = {name: dict(zip(values, joint.sum(tuple(j for j in range(len(dimensions))
                if j != i)).tolist())) for i, (name, values) in enumerate(DEFAULT_SPACE.attributes)}
            objects.append({'slot': slot, 'shape': fine, 'centre': obj['centre'], 'bottom': obj['bottom'],
                'probabilities': probabilities, 'part_keys': list(object_parts(obj))})
        return ('Question: ' + row['input']['question'] + '\nPublic generated listing: '
                + json.dumps(objects, separators=(',', ':')))

    def _decode(self, row, text):
        payload = json.loads(text)
        if not isinstance(payload, dict) or set(payload) != {'program', 'parts'}:
            raise ValueError('expected program and parts only')
        program, overrides = payload['program'], payload['parts']
        if not isinstance(program, list) or not all(isinstance(token, str) for token in program):
            raise ValueError('program must contain only DSL tokens')
        if len(program) > 100 or not isinstance(overrides, list):
            raise ValueError('invalid bounded tool arguments')
        skeleton, slots = self.inventory.encode(parse(program))
        image = row['input']['image_index']
        scene = argmax_scene(self.inputs.base_scene(image))
        objects = self.inputs.listing(image)['objects'][:self.inputs.n_slots]
        parts = scene.attrs.new_zeros(1, scene.n_slots, len(self.part_space.names), self.part_space.n_states)
        parts[..., 0] = 1.
        seen = set()
        for override in overrides:
            if not isinstance(override, list) or len(override) != 5:
                raise ValueError('part override must have five arguments')
            slot, key, color, material, size = override
            if type(slot) is not int or not 0 <= slot < len(objects) or not all(
                    isinstance(v, str) for v in (key, color, material, size)):
                raise ValueError('invalid object slot or part values')
            names = object_parts(objects[slot])
            if key not in names or (slot, key) in seen:
                raise ValueError('absent or duplicate part')
            seen.add((slot, key))
            state = self.part_space.state_index({'color': color, 'material': material, 'size': size})
            index = self.part_indices[names[key]]
            parts[0, slot, index] = 0.
            parts[0, slot, index, state] = 1.
        return skeleton, slots, SceneBelief(scene.presence, scene.attrs, scene.rel, parts)

    @torch.no_grad()
    def execute_many(self, rows, texts):
        """Invalid text or invalid symbolic execution is failure, never an answer fallback."""
        if len(rows) != len(texts):
            raise ValueError('one tool call is required per public input')
        predictions, valid = [None] * len(rows), []
        for i, (row, text) in enumerate(zip(rows, texts)):
            try:
                valid.append((i, *self._decode(row, text)))
            except (ValueError, KeyError, TypeError, AssertionError):
                continue
        if not valid:
            return predictions
        scene = SceneBelief(*(torch.cat([getattr(item[3], field) for item in valid]).to(self.device)
                              for field in SceneBelief._fields))
        law = execute_programs(self.inventory.skeletons,
            torch.tensor([item[1] for item in valid], device=self.device),
            torch.tensor([item[2] for item in valid], device=self.device), scene.state(), scene.rel,
            parts=scene.parts, part_space=self.part_space)
        for item, mass in zip(valid, law.mass):
            if mass.sum() > .5:
                predictions[item[0]] = ANSWER_VOCAB[int(mass.argmax())]
        return predictions
