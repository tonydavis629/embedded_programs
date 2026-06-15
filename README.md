# Embedded Programs

A hybrid neural-symbolic framework that integrates hand-compiled symbolic programs into GPT-2 transformer blocks. Each "embedded program" is a small symbolic transformer that executes deterministic logic (arithmetic, logical inference, kinematics) and communicates with the host LM through learned encoder/decoder interfaces.

## Directory Structure

```
embedded_programs/
  embeddings/                 Learned positional embeddings
    abacus.py                 AbacusEmbedding for digit significance encoding
  compiled_models/            Symbolic programs compiled to transformer weights
    spirit20/                 20-digit addition (Spirit-20 adder) + program bridge
    arithmetic/               General arithmetic expression evaluation + program bridge
    kinematics/               Two-phase kinematic equations + program bridge
    physics/                  Multi-equation physics solver + program bridge
    reasoning/                BCP, Horn clause, soft BCP, FOL engines + program bridges
    arc/                      ARC-AGI grid codec, primitives, program selector
  compilers/                  RASP/ALTA/numerical compilers that produce the above
  models/                     Hybrid GPT-2 model wrappers (learned encoder/decoder + GPT-2)
    spirit20/                 HybridGPT2LM, GPT2AdditionHybrid, AdditionKinematicsHybridGPT2LM
    arithmetic/               ArithmeticHybridGPT2
    kinematics/               KinematicsHybridGPT2
    physics/                  PhysicsHybridGPT2LM
    reasoning/                FOLHybridGPT2, HornClauseHybridGPT2, BCPHybridGPT2, SoftBCPHybridGPT2
    arc/                      HybridARCGPT2LM
  data/                       Dataset loaders and batch generators
  config_loader.py            YAML config loader with dot-path overrides
scripts/
  train/                      Training scripts (subdirs mirror compiled_models/)
    configs/                  Per-script YAML hyperparameter configs
    addition/
      train_gpt2_addition.py  Spirit-20 encoder-decoder addition
    arithmetic/
      train_arithmetic.py     General arithmetic expression solving
    kinematics/
      train_kinematics.py     Two-phase kinematic equation solving
      train_addition_kinematics.py  Joint addition + kinematics training
    physics/
      train_physics.py        Multi-equation physics solving
    reasoning/
      train_fol.py            First-order logic inference
      train_horn_clause.py    Horn clause reasoning (use --config for ProofWriter variant)
      train_bcp.py            BCP engine on ProofWriter/FOLIO
      train_soft_bcp.py       Soft BCP differentiable reasoning encoder
    arc/
      train_arc.py            ARC-AGI hybrid model (phases A/B/C)
      train_arc_meta.py       ARC meta-learning
  eval/                       Evaluation scripts
    eval_arc.py               ARC evaluation
    eval_hybrid.py            Spirit-20 hybrid evaluation
  tools/                      Utilities
    demo_compilers.py         Compiler demo
    generate_samples.py       Sample generation for inspection
    prepare_nli_datasets.py   NLI dataset preparation
    validate_compilation.py   End-to-end compiler pipeline verification
tests/                        pytest test suite
```

## Domains

**Spirit-20** -- 20-digit integer addition. A transformer compiled from RASP that performs carry-propagating addition. Integrated into GPT-2 via `Spirit20EmbeddedProgram` with learned digit encoder/decoder and abacus positional embeddings.

**Arithmetic** -- General arithmetic expression evaluation (add, subtract, multiply, divide). Compiled symbolic programs parse and evaluate multi-operand expressions.

**ARC-AGI** -- Abstraction and Reasoning Corpus. Grid-to-grid transformations using a library of composable primitives (rotations, reflections, color maps, cropping). The program selector learns to compose primitives to solve ARC tasks.

**FOL (First-Order Logic)** -- A universal looped transformer that performs forward chaining over unary predicates and binary relations. Trained to answer entailment queries from natural language.

**BCP (Boolean Constraint Propagation)** -- Symbolic backward-chaining engine for natural language inference. Used with ProofWriter and FOLIO datasets. Available in hard (BCP), horn clause, and soft (differentiable) variants.

**Kinematics** -- Two-phase kinematic equation solving (velocity, displacement, acceleration). Compiled to a looped transformer that iteratively refines numerical outputs.

**Physics** -- Multi-equation physics solver covering mechanics, thermodynamics, optics, and more. Supports equation chaining for multi-step problems.

## Running Experiments

All scripts use `uv run python`:

```bash
uv run python scripts/train/addition/train_gpt2_addition.py
uv run python scripts/train/reasoning/train_fol.py --config scripts/train/configs/train_fol.yaml --seed 123
uv run python scripts/train/arc/train_arc.py --phase A --batch-size 4
uv run python scripts/train/reasoning/train_horn_clause.py --config scripts/train/configs/train_proofwriter.yaml
uv run python scripts/eval/eval_arc.py
```

Each training script reads defaults from its YAML config in `scripts/train/configs/` and accepts CLI overrides for common parameters (`--seed`, `--phase2-steps`, etc.).

## compiled_models vs models

- `compiled_models/` contains the symbolic programs themselves -- pure transformer weight matrices produced by the compilers, plus program bridge layers (`*_program.py`) that wire symbolic outputs into GPT-2 hidden states. These run deterministic algorithms (addition, forward chaining, BCP) with no learned parameters in the engine itself.
- `models/` contains hybrid GPT-2 model wrappers that combine a pretrained GPT-2 with a compiled program at a specific transformer layer. They add learned encoder/decoder interfaces and manage the hybrid forward pass.
- `embeddings/` contains learned positional embedding utilities (abacus embeddings) shared across multiple domains.

## Tests

```bash
uv run python -m pytest tests/ -x --tb=short
```

## Naming

This repo uses synthetic and real data. Synthetic data is labeled synth_*, real data is labeled wp_* (word problem)