# Fixed solver compiler

`compile_program(schema)` turns a readable schema into fixed tensors.
`artifact.build()` installs those tensors in the same CUB, CLUTRR, Super-CLEVR,
GSM8K, or SATBench executor used by the existing Qwen/Gemma systems. There is no fitting step.
Schema functions, JSON, and public database files are read at construction time.
Inference consumes tensors produced by the learned adapters.

The compiler targets the repository's tensor circuits. It does **not** synthesize
Qwen attention/MLP weights, compile arbitrary Python, or replace the learned
adapters/LoRAs. Existing temperatures and learned score scales remain outside the
fixed program. This boundary preserves the current models' soft-input behavior.

## Design and sources

The implementation applies three ideas from the compiler literature:

- [RASP, *Thinking Like Transformers*](https://proceedings.mlr.press/v139/weiss21a.html):
  expose typed, restricted operations; represent selection as finite predicates
  and separate it from aggregation. Super-CLEVR's existing typed postfix DSL is
  the source language for its supported program family.
- [Tracr](https://github.com/google-deepmind/tracr/blob/main/README.md): declare
  ordered categorical bases, evaluate finite functions at compile time, and lower
  them into fixed linear algebra. `Domain` and `FiniteMap` preserve those bases
  explicitly. Changing their order changes the adapter interface.
- [ALTA](https://arxiv.org/abs/2410.18077): describe defined transitions as sparse
  rules with explicit state domains. CLUTRR's abstract family rules expand into
  named, gendered transitions. Its existing chart recurrence reuses the emitted
  composition kernel. This implementation does not implement ALTA's Universal
  Transformer backend or conditional halting mechanism.

Equivalence includes uncertain adapter reads, not only one-hot inputs. For finite
functions, the compiler supplies the **multilinear extension**: a function compiles to
`kernel[flat_input_assignment, output] = 1`. Contracting an independent joint law
with this kernel gives its exact pushforward. The existing scene and chart
algorithms preserve shared random variables and legal-bracketing semantics;
replacing them with independent local averages would change the models.
GSM8K and SATBench instead retain the approximations of their existing bounded
executors, described below. Compiling them does not make their full marginals exact.

## Compile the current solvers

```python
from embedded_programs.compilers import (
    compile_program, load_program, cub_schema, clutrr_schema, superclevr_schema,
    gsm8k_schema, satbench_schema,
)
from embedded_programs.cub.program import load_bird_db

# Qwen's current CUB configuration uses loglik; BirdIdentifier's default is tool.
cub = compile_program(cub_schema(load_bird_db(), rule="loglik", floor=1e-3))
cub.save("cub.pt")
bird = load_program("cub.pt").build().to("cuda")
# scores = bird(attribute_probabilities, category_mask)     # [B, 200]
# committed_scores = bird(bird.commit(attribute_probabilities), category_mask)

clutrr = compile_program(clutrr_schema())  # published relation/rule YAML only
clutrr.save("clutrr.pt")
kinship = load_program("clutrr.pt").build().to("cuda")
# probabilities = kinship(edge_probabilities, lengths)     # [B, 21]
# sentence_map = clutrr.tensors["sentence_table"]           # [2, 2, 16, 14]

# Use the existing public inventory's keys IN THEIR ORIGINAL ORDER to reuse a head.
# For the paper configuration:
# from embedded_programs.superclevr.data.grammar import load_public_inventory
# inventory = load_public_inventory(cfg["public_grammar"])
# schema = superclevr_schema(inventory.keys)
schema = superclevr_schema([
    "scene count",
    "scene unique relate count",
    "scene parts_role owners count",
    "scene unique part_of query_pcolor",
])
scene_program = compile_program(schema).build().to("cuda")
# answer_law = scene_program(skeleton_ids, slot_ids, scene.state(), scene.rel, scene.parts)

# Paper GSM8K layout: 16 text numbers + 3 constants + 10 scratch registers.
arithmetic = compile_program(gsm8k_schema()).build().to("cuda")
# result = arithmetic(leaf_m, leaf_e, num_operands, p_op, p_left, p_right, p_tgt)
# m, e, status = arithmetic.solve_program(operand_m, operand_e, instructions, num_operands)

# Paper SATBench bounds: 130 variables, 130 clauses, 9 literals per clause,
# stack depth 5, and 31 search steps. Formula-beam selection remains in the reader.
sat = compile_program(satbench_schema()).build().to("cuda")
# result = sat({"clauses": clauses, "n_vars": n_vars, "n_clauses": n_clauses})
```

`skeleton_ids` has shape `[B]`, `slot_ids` is `[B,39]`, and scene beliefs have the
existing `SceneBelief` layout. Filters, relation directions, roles, and named
parts are selected by these tensor IDs. The DSL names describe fixed topology;
no predicted string is parsed. Count and query answers use the original 46-way
answer vocabulary, with invalid mass returned separately.

For the current soft program adapter, pass the compiled executor to the existing
mixture function. Its candidate policy, weights, and missing-mass handling are
unchanged:

```python
from embedded_programs.superclevr.reader.reader import mixture_law

# result = mixture_law(
#     scene_program.inventory, scene, program_belief, k=8, cover=6,
#     space=scene_program.space, part_space=scene_program.part_space,
#     executor=scene_program.execute,
# )
```

All emitted tensors are inspectable in `artifact.tensors`. Built modules register
their execution tensors as buffers, support `.to(device)`, and have no trainable
parameters. CUB and CLUTRR retain the original solver `state_dict` names. Artifacts
contain ordinary dictionaries and tensors and load with `weights_only=True`;
building a saved artifact needs no CUB or CLUTRR files. Arithmetic's derived buffers
are nonpersistent in module checkpoints and saved in the compiler artifact; this
preserves the existing arithmetic adapter checkpoint interface. DPLL retains its
original persistent buffer names. Existing solver constructors call the same
compiler functions, so model construction and explicit artifacts share one source
of fixed tensors.

| Schema | Emitted tensors | Preserved computation |
|---|---|---|
| CUB | `weights`, `value_mask` | Mean of selected category scores; percentage or floored normalized log probability |
| CLUTRR | `table`, `composition_kernel`, `edge_map`, `sentence_table` | Legal binary bracketings, INVALID removal at each composed span, final normalization, direction/gender inversion |
| Super-CLEVR | Filter selectors, combo/value maps, answer indices, part role/state/universe/key/query maps, slot masks | Exact scene-belief pushforward, shared relation bits, part inheritance, same-object equality, original invalid mass |
| GSM8K | Operation codes, register indices, integer powers of ten | Sparse per-register arithmetic beliefs, decimal mantissa/exponent kernels, top-K pruning, failure mass, hard instruction execution |
| SATBench | Variable/clause/literal/stack/summary indices and output-bank offsets | Bounded DPLL unit propagation, pure literals, branching/backtracking, SAT/UNSAT/overflow, assignments and diagnostics |

Super-CLEVR's skeleton plans are constructed once from the stored schema.
Its runtime still uses the existing grouped/chunked executor and dynamic cell
coarsening; CLUTRR retains its existing length-based chart scheduling. This work
does not claim a new static ONNX export or remove the kernels' host scheduling.
No external semantic interpreter is invoked by a compiled solver.

### Register solver boundaries

GSM8K's schema fixes the operation vocabulary, register count, instruction limit,
and input/output support sizes. The compiler binds these declarations to the
existing integer arithmetic kernels; it does not enumerate the numeric domain.
The adapter supplies mantissa/exponent tensors and distributions over operations
and pointers. Number extraction and the adapter's constant bank stay in the
existing reader. Division retains the kernel's decimal precision and rounding.
The soft executor keeps marginal value distributions per register and prunes to
top-K supports. Repeated register reads can lose correlations even without
pruning; the result is not the exact marginal over entire programs. These
approximations, invalid-write rules, and failure mass are preserved.

SATBench's schema fixes the CNF dimensions and search bounds. Its solver receives
signed literal tensors with zero padding and returns the original decision,
assignment, and diagnostic tensors. The existing `top_k_cnfs` / `verdict_marginal`
adapter interface works with a built artifact unchanged: it normalizes over the
retained formula beam and differentiates its weights, not the discrete search.
If any retained formula exhausts the DPLL budget, the marginal remains unresolved
(`NaN`); overflow is never silently converted to UNSAT. The schema helper defaults
match the paper; the standalone `DPLL()` constructor retains its own existing
90-variable/50-clause defaults.

## Write a schema or finite function

The schema helpers return JSON-compatible dictionaries. You can edit them directly
or serialize them with `json.dumps(schema, indent=2)`. The CLI accepts that JSON:

```bash
python -m embedded_programs.compilers schema.json program.pt
```

CUB declares category names, value names, and columns into a public class table:

```python
schema = {
    "task": "cub200", "rule": "tool",
    "class_names": ["bird_a", "bird_b"],
    "categories": [{"name": "color", "values": ["red", "blue"], "columns": [0, 1]}],
    "percentages": [[80, 20], [10, 90]],
}
bird = compile_program(schema).build()
```

CLUTRR declares `relations`, `edge_relations`, `stated_relations`, `genders`, and
`invalid`, followed by `names[abstract][gender]`, `inverse[abstract]`, and
`rules[left_abstract][right_abstract] = result_abstract`. For example,
`rules["child"]["child"] = "grand"`; the right relation supplies the output
gender. Undefined compositions go to INVALID. Public schemas are accepted
without consulting any task examples or target labels.

For new finite operators, provide a Python function evaluated over explicit
domains, or sparse transitions with a default:

```python
from embedded_programs.compilers.finite import Domain, compile_function, compile_rules

bit = Domain("bit", (0, 1))
xor = compile_function((bit, bit), bit, lambda left, right: left ^ right)
same_xor = compile_rules((bit, bit), bit, [((0, 1), 1), ((1, 0), 1)], default=0)
# xor.indices: [[0, 1], [1, 0]]
# xor.kernel: [4, 2], suitable for joint.flatten(-2) @ xor.kernel
```

No callable is stored in the resulting finite map. Conflicting transitions,
out-of-domain function results, ill-typed skeletons, and skeletons outside the
current executor's bounds fail at compilation.

## Equivalence checks

```bash
python -m pytest tests/compilers/test_solver_compiler.py -q
```

Tests freeze original tensor fingerprints before the refactor, including the full
200-class public CUB table for both scoring rules. They check original CLUTRR
outputs and gradients, every categorical composition, all 111 public Super-CLEVR
skeletons, representative one-hot/soft scene and part inputs, adapter mixture
gradients, tensor-only saved artifacts, and construction without dataset files.
GSM8K and SATBench checks use a separate frozen pre-refactor receipt: arithmetic
constants, hard/one-hot/soft outputs and gradients; all DPLL output fields,
including empty clauses and budget exhaustion; and the weighted-formula interface.
Both targets also exercise saved-artifact construction and the paper's bounds.
The full CUB fingerprint checks skip if its public database is absent; the
synthetic CUB, CLUTRR, and public-grammar tests are self-contained. These are
solver equivalence tests, not training runs or benchmark accuracy measurements.
