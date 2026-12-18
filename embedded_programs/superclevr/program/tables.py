"""Ahead-of-time Super-CLEVR tables attached to the canonical exact tensor kernel."""
from torch import nn

from embedded_programs.compilers.solver_compiler import scene_inventory
from embedded_programs.compilers.solver_schemas import scene_spaces
from embedded_programs.superclevr.program.belief_executor import execute_belief, execute_programs, plan_of


class SuperClevrProgram(nn.Module):
    """Adapter skeleton/slot IDs and scene beliefs -> the existing ``AnswerLaw``.

    All parsing, type checking, and named-domain lowering finish in construction.
    Forward uses the same batching, exact scene/part marginalization, and invalid
    mass convention as ``execute_programs``. This module has no learned weights.
    """

    def __init__(self, schema, tensors):
        super().__init__()
        self.inventory = scene_inventory(schema['skeletons'])
        self.space, self.part_space = scene_spaces(schema)
        self.plans = {key: plan_of(key) for key in self.inventory.keys}
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor.detach().clone())

    def execute(self, skeleton, slot_ids, state, rel, space=None, parts=None, part_space=None):
        """Drop-in ``executor=`` callable for the existing candidate-mixture path."""
        return execute_belief(skeleton, slot_ids, state, rel, self.space, parts, self.part_space,
                              plan=self.plans[skeleton.key], tables=dict(self.named_buffers()))

    def forward(self, skel_ids, slot_ids, state, rel, parts=None, *, chunk=48, budget=2e8):
        return execute_programs(self.inventory.skeletons, skel_ids, slot_ids, state, rel, self.space,
                                executor=self.execute, parts=parts, part_space=self.part_space,
                                chunk=chunk, budget=budget, plans=self.plans)
