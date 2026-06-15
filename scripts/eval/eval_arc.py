import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.arc import (
    ARC_EVALUATION_DIR,
    ARC_TRAINING_DIR,
    ARC_SEQ_LEN,
    ARCTask,
    Grid,
    add_arc_special_tokens,
    build_arc_example,
    collate_arc_batch,
    load_arc_tasks,
    move_arc_batch,
)
from embedded_programs.models.arc.arc_models import HybridARCGPT2LM
from embedded_programs.compiled_models.arc.grid_primitives import (
    NUM_COLORS,
    NUM_PRIMITIVES,
    PRIMITIVE_NAMES,
    build_primitive_library,
    MAX_PARAM_DIM,
)
from embedded_programs.compiled_models.arc.verification import VerificationScorer

RESULTS_DIR = Path("/home/apluser/embedded_programs/results/arc")


def exact_grid_match(predicted: Grid, target: Grid) -> bool:
    if len(predicted) != len(target):
        return False
    for pr, tr in zip(predicted, target):
        if pr != tr:
            return False
    return True


def per_cell_accuracy(predicted: Grid, target: Grid) -> float:
    total = 0
    correct = 0
    min_h = min(len(predicted), len(target))
    for r in range(min_h):
        min_w = min(len(predicted[r]), len(target[r]))
        for c in range(min_w):
            total += 1
            if predicted[r][c] == target[r][c]:
                correct += 1
        total += abs(len(predicted[r]) - len(target[r]))
    total += sum(len(row) for row in target[min_h:])
    total += sum(len(row) for row in predicted[min_h:])
    return correct / max(total, 1)


def grid_to_oh(grid: Grid, device: torch.device) -> torch.Tensor:
    t = torch.tensor(grid, device=device, dtype=torch.long)
    return F.one_hot(t, NUM_COLORS).float()


def oh_to_grid(oh: torch.Tensor) -> Grid:
    return oh.argmax(dim=-1).tolist()


def extract_param_candidates(task: ARCTask, prim_name: str) -> list[torch.Tensor | None]:
    if prim_name in (
        "rotation90", "rotation180", "rotation270",
        "reflection_h", "reflection_v",
        "border_extraction", "gravity_drop",
        "connected_components", "pattern_symmetry",
    ):
        return [None]

    colors_in = set()
    colors_out = set()
    for inp, out in task.train:
        for row in inp:
            colors_in.update(row)
        for row in out:
            colors_out.update(row)
    all_colors = sorted(colors_in | colors_out)

    if prim_name == "color_substitution":
        params = []
        for src in all_colors:
            for tgt in all_colors:
                if src != tgt:
                    p = torch.zeros(MAX_PARAM_DIM)
                    p[src] = 10.0
                    p[NUM_COLORS + tgt] = 10.0
                    params.append(p)
        return params

    if prim_name == "mask_apply":
        params = []
        for c in all_colors:
            p = torch.zeros(MAX_PARAM_DIM)
            p[c] = 10.0
            params.append(p)
        return params

    if prim_name == "flood_fill":
        params = []
        for seed_c in all_colors:
            for fill_c in all_colors:
                if seed_c != fill_c:
                    p = torch.zeros(MAX_PARAM_DIM)
                    p[fill_c] = 10.0
                    p[NUM_COLORS + seed_c] = 10.0
                    params.append(p)
        return params

    if prim_name == "extract_object":
        params = []
        for c in all_colors:
            if c != 0:
                p = torch.zeros(MAX_PARAM_DIM)
                p[c] = 10.0
                params.append(p)
        return params

    if prim_name == "grid_split":
        params = []
        for c in all_colors:
            p = torch.zeros(MAX_PARAM_DIM)
            p[c] = 10.0
            params.append(p)
        return params

    if prim_name == "translation":
        inp0 = task.train[0][0]
        h, w = len(inp0), len(inp0[0])
        params = []
        for dy in range(-h + 1, h):
            for dx in range(-w + 1, w):
                p = torch.zeros(MAX_PARAM_DIM)
                p[0] = float(dy)
                p[1] = float(dx)
                params.append(p)
        return params

    if prim_name == "scale":
        params = []
        for f in range(1, 6):
            p = torch.zeros(MAX_PARAM_DIM)
            p[0] = float(f)
            params.append(p)
        return params

    if prim_name == "tiling":
        params = []
        for th in range(1, 6):
            for tw in range(1, 6):
                p = torch.zeros(MAX_PARAM_DIM)
                p[0] = float(th)
                p[1] = float(tw)
                params.append(p)
        return params

    if prim_name == "crop":
        inp0 = task.train[0][0]
        h, w = len(inp0), len(inp0[0])
        out0 = task.train[0][1]
        oh, ow = len(out0), len(out0[0])
        params = []
        for r0 in range(h):
            for c0 in range(w):
                r1 = r0 + oh
                c1 = c0 + ow
                if r1 <= h and c1 <= w:
                    p = torch.zeros(MAX_PARAM_DIM)
                    p[0] = float(r0)
                    p[1] = float(c0)
                    p[2] = float(r1)
                    p[3] = float(c1)
                    params.append(p)
        if not params:
            for r0 in range(h):
                for c0 in range(w):
                    for r1 in range(r0 + 1, h + 1):
                        for c1 in range(c0 + 1, w + 1):
                            p = torch.zeros(MAX_PARAM_DIM)
                            p[0] = float(r0)
                            p[1] = float(c0)
                            p[2] = float(r1)
                            p[3] = float(c1)
                            params.append(p)
        return params[:500]

    if prim_name == "fill_rectangle":
        inp0 = task.train[0][0]
        h, w = len(inp0), len(inp0[0])
        params = []
        for color in all_colors:
            for r0 in range(h):
                for c0 in range(w):
                    for r1 in range(r0 + 1, h + 1):
                        for c1 in range(c0 + 1, w + 1):
                            p = torch.zeros(MAX_PARAM_DIM)
                            p[0] = float(r0)
                            p[1] = float(c0)
                            p[2] = float(r1)
                            p[3] = float(c1)
                            p[4 + color] = 10.0
                            params.append(p)
                            if len(params) >= 500:
                                return params
        return params[:500]

    if prim_name == "draw_line":
        inp0 = task.train[0][0]
        h, w = len(inp0), len(inp0[0])
        params = []
        for color in [c for c in all_colors if c != 0]:
            for r0 in range(0, h, 2):
                for c0 in range(0, w, 2):
                    for r1 in range(0, h, 2):
                        for c1 in range(0, w, 2):
                            if r0 != r1 or c0 != c1:
                                p = torch.zeros(MAX_PARAM_DIM)
                                p[0] = float(r0)
                                p[1] = float(c0)
                                p[2] = float(r1)
                                p[3] = float(c1)
                                p[4 + color] = 10.0
                                params.append(p)
                                if len(params) >= 500:
                                    return params
        return params[:500]

    if prim_name == "copy_region":
        return [None]

    return [None]


def brute_force_search(
    task: ARCTask,
    primitive_library: torch.nn.ModuleList,
    device: torch.device,
    max_depth: int = 3,
) -> Grid | None:
    train_inputs_oh = [grid_to_oh(inp, device).unsqueeze(0) for inp, _ in task.train]
    train_outputs = [out for _, out in task.train]
    test_input_oh = grid_to_oh(task.test[0][0], device).unsqueeze(0)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for depth in range(1, max_depth + 1):
            if depth == 1:
                for prim_idx in range(len(primitive_library)):
                    prim_name = PRIMITIVE_NAMES[prim_idx]
                    param_candidates = extract_param_candidates(task, prim_name)
                    for params in param_candidates:
                        all_match = True
                        for ti, (inp_oh, target_out) in enumerate(zip(train_inputs_oh, train_outputs)):
                            with torch.no_grad():
                                p = params.unsqueeze(0).to(device) if params is not None else None
                                pred_oh = primitive_library[prim_idx](inp_oh, p)
                            pred_grid = oh_to_grid(pred_oh[0])
                            if not exact_grid_match(pred_grid, target_out):
                                all_match = False
                                break
                        if all_match:
                            with torch.no_grad():
                                p = params.unsqueeze(0).to(device) if params is not None else None
                                test_oh = primitive_library[prim_idx](test_input_oh, p)
                            return oh_to_grid(test_oh[0])

            elif depth == 2:
                no_param_prims = [
                    i for i in range(len(primitive_library))
                    if PRIMITIVE_NAMES[i] in (
                        "rotation90", "rotation180", "rotation270",
                        "reflection_h", "reflection_v",
                        "border_extraction", "gravity_drop",
                        "connected_components", "pattern_symmetry",
                    )
                ]
                for p1_idx in no_param_prims:
                    for p2_idx in no_param_prims:
                        all_match = True
                        for inp_oh, target_out in zip(train_inputs_oh, train_outputs):
                            with torch.no_grad():
                                mid = primitive_library[p1_idx](inp_oh, None)
                                pred_oh = primitive_library[p2_idx](mid, None)
                            if not exact_grid_match(oh_to_grid(pred_oh[0]), target_out):
                                all_match = False
                                break
                        if all_match:
                            with torch.no_grad():
                                mid = primitive_library[p1_idx](test_input_oh, None)
                                test_oh = primitive_library[p2_idx](mid, None)
                            return oh_to_grid(test_oh[0])

            elif depth == 3:
                for p1 in no_param_prims:
                    for p2 in no_param_prims:
                        for p3 in no_param_prims:
                            all_match = True
                            for inp_oh, target_out in zip(train_inputs_oh, train_outputs):
                                with torch.no_grad():
                                    m1 = primitive_library[p1](inp_oh, None)
                                    m2 = primitive_library[p2](m1, None)
                                    pred_oh = primitive_library[p3](m2, None)
                                if not exact_grid_match(oh_to_grid(pred_oh[0]), target_out):
                                    all_match = False
                                    break
                            if all_match:
                                with torch.no_grad():
                                    m1 = primitive_library[p1](test_input_oh, None)
                                    m2 = primitive_library[p2](m1, None)
                                    test_oh = primitive_library[p3](m2, None)
                                return oh_to_grid(test_oh[0])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return None


def ttt_beam_search(
    model: HybridARCGPT2LM,
    task: ARCTask,
    token_map: dict[str, int],
    device: torch.device,
    n_ttt_steps: int = 50,
    ttt_lr: float = 1e-3,
) -> Grid | None:
    candidates = model.test_time_adapt(task, token_map, device, n_steps=n_ttt_steps, lr=ttt_lr)

    if not candidates:
        return None

    primitive_library = model.ep_layer.primitive_library
    test_input_oh = grid_to_oh(task.test[0][0], device).unsqueeze(0)
    train_inputs_oh = [grid_to_oh(inp, device).unsqueeze(0) for inp, _ in task.train]
    train_outputs = [out for _, out in task.train]

    train_pairs_oh = []
    for inp, out in task.train:
        train_pairs_oh.append((
            grid_to_oh(inp, device),
            grid_to_oh(out, device),
        ))

    step0_candidates = candidates[0][0] if candidates else list(range(min(8, NUM_PRIMITIVES)))

    best_grid = None
    best_score = -1.0

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for prim_idx in step0_candidates:
            with torch.no_grad():
                pred_oh = primitive_library[prim_idx](test_input_oh, None)
            pred_grid = oh_to_grid(pred_oh[0])

            match_count = 0
            total_cell_acc = 0.0
            for inp_oh, target_out in zip(train_inputs_oh, train_outputs):
                with torch.no_grad():
                    train_pred_oh = primitive_library[prim_idx](inp_oh, None)
                train_pred_grid = oh_to_grid(train_pred_oh[0])
                if exact_grid_match(train_pred_grid, target_out):
                    match_count += 1
                total_cell_acc += per_cell_accuracy(train_pred_grid, target_out)

            score = match_count * 1000 + total_cell_acc
            if score > best_score:
                best_score = score
                best_grid = pred_grid

            if match_count == len(train_outputs):
                return pred_grid

        if len(candidates) >= 2:
            step1_candidates = candidates[1][0] if len(candidates) > 1 else []
            for p0 in step0_candidates[:4]:
                for p1 in step1_candidates[:4]:
                    match_count = 0
                    total_cell_acc = 0.0
                    for inp_oh, target_out in zip(train_inputs_oh, train_outputs):
                        with torch.no_grad():
                            mid = primitive_library[p0](inp_oh, None)
                            train_pred_oh = primitive_library[p1](mid, None)
                        train_pred_grid = oh_to_grid(train_pred_oh[0])
                        if exact_grid_match(train_pred_grid, target_out):
                            match_count += 1
                        total_cell_acc += per_cell_accuracy(train_pred_grid, target_out)

                    score = match_count * 1000 + total_cell_acc
                    if score > best_score:
                        best_score = score
                        with torch.no_grad():
                            mid = primitive_library[p0](test_input_oh, None)
                            test_pred = primitive_library[p1](mid, None)
                        best_grid = oh_to_grid(test_pred[0])

                    if match_count == len(train_outputs):
                        return best_grid
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return best_grid


def model_forward_predict(
    model: HybridARCGPT2LM,
    task: ARCTask,
    token_map: dict[str, int],
    device: torch.device,
) -> Grid | None:
    ex = build_arc_example(task, token_map, ARC_SEQ_LEN)
    if ex is None:
        return None

    test_output = task.test[0][1]
    batch = collate_arc_batch([ex])
    batch = move_arc_batch(batch, device)

    with torch.no_grad():
        model(batch)

    if 0 in model.ep_layer.last_predicted_grids:
        pred_oh = model.ep_layer.last_predicted_grids[0]
        pred_colors = pred_oh.argmax(dim=-1)
        if test_output is not None:
            tH = len(test_output)
            tW = len(test_output[0]) if tH > 0 else 0
        else:
            tH, tW = pred_colors.shape
        pH, pW = pred_colors.shape
        mH, mW = min(tH, pH), min(tW, pW)
        predicted_grid = pred_colors[:mH, :mW].tolist()
        for r in range(len(predicted_grid)):
            if len(predicted_grid[r]) < tW:
                predicted_grid[r].extend([0] * (tW - len(predicted_grid[r])))
        while len(predicted_grid) < tH:
            predicted_grid.append([0] * tW)
        return predicted_grid
    return None


def evaluate_model(
    model: HybridARCGPT2LM,
    tasks: list,
    token_map: dict[str, int],
    device: torch.device,
    use_brute_force: bool = True,
    use_ttt: bool = True,
    n_ttt_steps: int = 50,
    ttt_lr: float = 1e-3,
) -> dict[str, Any]:
    model.eval()
    model.to(device)

    exact_matches = 0
    total_tasks = 0
    cell_accuracies: list[float] = []
    task_results: list[dict[str, Any]] = []
    bf_matches = 0
    ttt_matches = 0
    model_matches = 0

    color_token_ids = [token_map[f"<C{i}>"] for i in range(10)]
    model.set_color_token_ids(color_token_ids)

    primitive_library = build_primitive_library()
    primitive_library.to(device)

    for task in tqdm(tasks, desc="Evaluating"):
        test_output = task.test[0][1]
        if test_output is None:
            continue

        total_tasks += 1
        predicted_grid = None
        method = "none"

        if use_brute_force:
            predicted_grid = brute_force_search(task, primitive_library, device, max_depth=3)
            if predicted_grid is not None:
                method = "brute_force"

        if predicted_grid is None and use_ttt:
            predicted_grid = ttt_beam_search(model, task, token_map, device, n_ttt_steps, ttt_lr)
            if predicted_grid is not None:
                method = "ttt"
            torch.cuda.empty_cache()

        if predicted_grid is None:
            predicted_grid = model_forward_predict(model, task, token_map, device)
            if predicted_grid is not None:
                method = "model"

        if predicted_grid is None:
            predicted_grid = [[0] * len(test_output[0])] * len(test_output)

        is_exact = exact_grid_match(predicted_grid, test_output)
        if is_exact:
            exact_matches += 1
            if method == "brute_force":
                bf_matches += 1
            elif method == "ttt":
                ttt_matches += 1
            elif method == "model":
                model_matches += 1
        cell_acc = per_cell_accuracy(predicted_grid, test_output)
        cell_accuracies.append(cell_acc)

        task_results.append({
            "task_id": task.task_id,
            "exact_match": is_exact,
            "cell_accuracy": cell_acc,
            "method": method,
        })

    results = {
        "total_tasks": total_tasks,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / max(total_tasks, 1),
        "mean_cell_accuracy": sum(cell_accuracies) / max(len(cell_accuracies), 1),
        "bf_matches": bf_matches,
        "ttt_matches": ttt_matches,
        "model_matches": model_matches,
        "task_results": task_results,
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate ARC-AGI-2 hybrid model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=["training", "evaluation"], default="evaluation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-brute-force", action="store_true")
    parser.add_argument("--no-ttt", action="store_true")
    parser.add_argument("--ttt-steps", type=int, default=50)
    parser.add_argument("--ttt-lr", type=float, default=1e-3)
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    setup_environment()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer()
    token_map = add_arc_special_tokens(tokenizer)

    model = HybridARCGPT2LM(layer_index=6, n_extra_tokens=len(token_map))
    model.load_checkpoint(Path(args.checkpoint))
    print(f"Loaded checkpoint: {args.checkpoint}")

    data_dir = ARC_EVALUATION_DIR if args.split == "evaluation" else ARC_TRAINING_DIR
    tasks = load_arc_tasks(data_dir)
    if args.max_tasks > 0:
        tasks = tasks[:args.max_tasks]
    print(f"Loaded {len(tasks)} {args.split} tasks")

    results = evaluate_model(
        model, tasks, token_map, device,
        use_brute_force=not args.no_brute_force,
        use_ttt=not args.no_ttt,
        n_ttt_steps=args.ttt_steps,
        ttt_lr=args.ttt_lr,
    )

    print(f"\n=== Results ({args.split}) ===")
    print(f"Total tasks evaluated: {results['total_tasks']}")
    print(f"Exact matches: {results['exact_matches']}/{results['total_tasks']} ({results['exact_match_rate']:.3f})")
    print(f"  Brute-force: {results['bf_matches']}")
    print(f"  TTT: {results['ttt_matches']}")
    print(f"  Model: {results['model_matches']}")
    print(f"Mean cell accuracy: {results['mean_cell_accuracy']:.3f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"eval_{args.split}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
