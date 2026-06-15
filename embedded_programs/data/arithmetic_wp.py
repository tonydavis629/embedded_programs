"""
Word arithmetic data generation: word problems with implicit arithmetic operations.

Templates encode the operation in natural language context. Numbers use the same
spaced-digit format as regular arithmetic so the existing digit classifier,
detector, and decoder can be reused. The only new neural component needed is an
OperationClassifier that infers the operation from context tokens.
"""

import random
from typing import Any

import numpy as np
import torch
from transformers import GPT2TokenizerFast

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Num,
    compile_and_run,
    evaluate_ast,
)
from embedded_programs.constants import SEQ_LEN
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
    _linearize_ops,
    collate_general_arithmetic,
)
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.embeddings.abacus import compute_abacus_positions


# (op_code, before_A, between_AB, after_B_before_result, after_result)
SYNTH_TRAIN_TEMPLATES: list[tuple[int, str, str, str, str]] = [
    # ADD
    (OP_ADD, "A farmer has ", " apples and picks ", " more . How many apples now ? ", " ."),
    (OP_ADD, "There are ", " birds in a tree . ", " more arrive . How many birds total ? ", " ."),
    (OP_ADD, "A store has ", " red shirts and ", " blue shirts . How many shirts in all ? ", " ."),
    (OP_ADD, "Sam earned ", " dollars on Monday and ", " dollars on Tuesday . What is the total ? ", " ."),
    (OP_ADD, "A box contains ", " pencils and ", " pens . How many items are there ? ", " ."),
    (OP_ADD, "The library received ", " books in the morning and ", " books in the afternoon . How many books arrived ? ", " ."),
    # SUB
    (OP_SUB, "A jar has ", " cookies . Someone eats ", " of them . How many are left ? ", " ."),
    (OP_SUB, "There are ", " students in a class . ", " go home early . How many remain ? ", " ."),
    (OP_SUB, "A tank holds ", " liters of water . ", " liters leak out . How much water remains ? ", " ."),
    (OP_SUB, "Tom has ", " stickers and gives away ", " . How many does he keep ? ", " ."),
    (OP_SUB, "A parking lot has ", " cars . ", " cars leave . How many cars are still there ? ", " ."),
    (OP_SUB, "The store had ", " hats . After selling ", " , how many hats are left ? ", " ."),
    # MUL
    (OP_MUL, "There are ", " boxes with ", " items each . How many items total ? ", " ."),
    (OP_MUL, "A garden has ", " rows of ", " plants . How many plants in all ? ", " ."),
    (OP_MUL, "Each shelf holds ", " books and there are ", " shelves . How many books ? ", " ."),
    (OP_MUL, "A baker makes ", " trays of ", " muffins each . How many muffins ? ", " ."),
    (OP_MUL, "There are ", " classrooms with ", " desks per room . How many desks total ? ", " ."),
    (OP_MUL, "A pack has ", " cards and there are ", " packs . How many cards in all ? ", " ."),
    (OP_MUL, "A machine produces ", " parts per cycle . After ", " cycles , how many parts are made ? ", " ."),
    (OP_MUL, "A worker earns ", " dollars per hour . In ", " hours , how much is earned ? ", " ."),
    (OP_MUL, "A truck carries ", " crates per trip . Over ", " trips , how many crates total ? ", " ."),
    # DIV
    (OP_DIV, "A man has ", " watermelons and divides them into ", " groups . How many in each ? ", " ."),
    (OP_DIV, "There are ", " cookies shared equally among ", " children . How many does each get ? ", " ."),
    (OP_DIV, "A rope is ", " meters long and is cut into ", " equal pieces . How long is each piece ? ", " ."),
    (OP_DIV, "A farmer distributes ", " eggs into ", " baskets evenly . How many per basket ? ", " ."),
    (OP_DIV, "There are ", " seats arranged in ", " equal rows . How many seats per row ? ", " ."),
    (OP_DIV, "A teacher splits ", " worksheets among ", " students equally . How many each ? ", " ."),
    # Contrastive pairs — same keywords, different operations
    # MUL/DIV — "splits"
    (OP_MUL, "A group of ", " friends splits the cost , paying ", " dollars each . What was the total cost ? ", " ."),
    (OP_DIV, "A teacher splits ", " worksheets into ", " equal piles . How many in each pile ? ", " ."),
    # MUL/SUB — "step off"
    (OP_MUL, "If ", " buses arrive and ", " people step off from every bus , how many people arrived ? ", " ."),
    (OP_SUB, "A bus had ", " passengers and ", " people step off . How many remain on the bus ? ", " ."),
    # ADD/SUB — "tossed"
    (OP_ADD, "The pot had ", " coins . Someone tossed in ", " more . How many coins now ? ", " ."),
    (OP_SUB, "The jar had ", " coins . Someone tossed out ", " of them . How many coins remain ? ", " ."),
    # MUL/DIV — "copies"/"each"
    (OP_MUL, "There are ", " identical paintings and ", " copies were made of each one . How many copies total ? ", " ."),
    (OP_DIV, "There are ", " copies of a painting shared among ", " galleries . How many does each gallery get ? ", " ."),
    # DIV with weak keywords (no "divide"/"split"/"share")
    (OP_DIV, "A collection of ", " stamps is organized into ", " albums . How many stamps per album ? ", " ."),
    (OP_DIV, "A total of ", " items came from ", " boxes . How many items were in each box ? ", " ."),
    # MUL unusual domains
    (OP_MUL, "A choir has ", " singers and they rehearse ", " songs . How many individual performances ? ", " ."),
    # ── Contrastive MUL/DIV pairs on "each" / "per" ──
    # "each" — MUL asks total, DIV asks per-unit
    (OP_MUL, "A caterer prepares ", " plates with ", " items on each plate . How many items total ? ", " ."),
    (OP_DIV, "A caterer prepares ", " items across ", " plates . How many items on each plate ? ", " ."),
    (OP_MUL, "There are ", " rows with ", " seats in each row . How many seats in all ? ", " ."),
    (OP_DIV, "There are ", " seats spread across ", " rows . How many in each row ? ", " ."),
    (OP_MUL, "A parking garage has ", " levels with ", " spots on each level . How many spots total ? ", " ."),
    (OP_DIV, "A parking garage has ", " spots across ", " levels . How many per level ? ", " ."),
    # "per" — MUL asks total, DIV asks rate
    (OP_MUL, "A factory runs ", " shifts per day for ", " days . How many shifts total ? ", " ."),
    (OP_DIV, "A factory ran ", " shifts over ", " days . How many shifts per day ? ", " ."),
    (OP_MUL, "A runner covers ", " miles per hour for ", " hours . How many miles total ? ", " ."),
    (OP_DIV, "A runner covers ", " miles in ", " hours . How many miles per hour ? ", " ."),
    (OP_MUL, "The printer outputs ", " pages per minute . After ", " minutes , how many pages ? ", " ."),
    (OP_DIV, "The printer outputs ", " pages in ", " minutes . How many pages per minute ? ", " ."),
    # More MUL with "each" where question asks for total
    (OP_MUL, "We bought ", " tickets at ", " dollars each . What did we pay ? ", " ."),
    (OP_MUL, "So there are ", " teams and ", " players on each team . How many players ? ", " ."),
    (OP_MUL, "She reads ", " pages every night for ", " nights . How many pages read ? ", " ."),
    (OP_MUL, "Over ", " days , exactly ", " packages were delivered daily . How many packages total ? ", " ."),
    (OP_MUL, "Each of the ", " departments has a budget of ", " dollars . What is the combined budget ? ", " ."),
    # ADD — varied domains
    (OP_ADD, "First ", " geese landed on the lake , then ", " more flew in . How many geese on the lake ? ", " ."),
    (OP_ADD, "In the fridge there are ", " apples and ", " oranges . How many fruits ? ", " ."),
    # SUB — varied domains
    (OP_SUB, "Out of ", " contestants , ", " were eliminated . How many are still competing ? ", " ."),
    (OP_SUB, "Starting with ", " tokens , a player spent ", " . How many tokens left ? ", " ."),
]

SYNTH_NOVEL_TEMPLATES: list[tuple[int, str, str, str, str]] = [
    # ADD
    (OP_ADD, "In the morning ", " ducks were on the pond . Later ", " more joined . How many ducks in total ? ", " ."),
    (OP_ADD, "A child collected ", " seashells on Saturday and ", " on Sunday . What is the total collection ? ", " ."),
    # SUB
    (OP_SUB, "A warehouse stored ", " crates . After ", " crates were sent out , how many remain ? ", " ."),
    (OP_SUB, "The zoo had ", " animals . After ", " were transferred , how many are still at the zoo ? ", " ."),
    # MUL
    (OP_MUL, "A factory produces ", " widgets per hour . In ", " hours , how many widgets are made ? ", " ."),
    (OP_MUL, "Each bag weighs ", " kilograms . With ", " bags , what is the total weight ? ", " ."),
    # DIV
    (OP_DIV, "A pile of ", " bricks is split into ", " equal stacks . How many bricks in each stack ? ", " ."),
    (OP_DIV, "A budget of ", " dollars is divided among ", " departments . How much does each get ? ", " ."),
]

OP_CHAR = {OP_ADD: '+', OP_SUB: '-', OP_MUL: '*', OP_DIV: '/'}

# Multi-op templates: (ops_list, segments_list)
# segments_list has len(ops_list)+2 entries:
#   [before_first_operand, between_op1_operands, ..., before_result, after_result]
# So for N operands (N-1 ops), segments has N+1 entries.
SYNTH_MULTI_TRAIN_TEMPLATES: list[tuple[list[int], list[str]]] = [
    # 3 operands: ADD + ADD
    ([OP_ADD, OP_ADD], [
        "There are ", " red balls , ", " blue balls , and ",
        " green balls . How many balls are there in total ? ", " ."
    ]),
    ([OP_ADD, OP_ADD], [
        "A store sold ", " apples in the morning , ", " at noon , and ",
        " in the evening . How many apples were sold ? ", " ."
    ]),
    ([OP_ADD, OP_ADD], [
        "Sam collected ", " stamps on Monday , ", " on Tuesday , and ",
        " on Wednesday . How many stamps in all ? ", " ."
    ]),
    # 3 operands: ADD + SUB
    ([OP_ADD, OP_SUB], [
        "A jar had ", " marbles . Someone added ", " more then removed ",
        " . How many marbles remain ? ", " ."
    ]),
    ([OP_ADD, OP_SUB], [
        "There were ", " birds in a tree . ", " more flew in but then ",
        " flew away . How many birds are left ? ", " ."
    ]),
    # 3 operands: SUB + SUB
    ([OP_SUB, OP_SUB], [
        "A box had ", " pencils . First ", " were taken , then ",
        " more were removed . How many pencils are left ? ", " ."
    ]),
    ([OP_SUB, OP_SUB], [
        "The tank held ", " liters . ", " liters leaked out , then ",
        " liters were drained . How much water remains ? ", " ."
    ]),
    # 3 operands: MUL + ADD
    ([OP_MUL, OP_ADD], [
        "There are ", " students each carrying ", " books plus ",
        " extra books for the class . How many books in total ? ", " ."
    ]),
    ([OP_MUL, OP_ADD], [
        "A baker makes ", " trays of ", " cookies each , plus ",
        " extra cookies . How many cookies total ? ", " ."
    ]),
    # 3 operands: MUL + SUB
    ([OP_MUL, OP_SUB], [
        "A factory produced ", " batches of ", " items each but ",
        " items were defective . How many good items ? ", " ."
    ]),
    # 3 operands: ADD + MUL (note: precedence matters — this is (a+b)*c)
    ([OP_ADD, OP_MUL], [
        "First ", " red and ", " blue marbles were combined . Each marble was then copied ",
        " times . How many marbles now ? ", " ."
    ]),
    # 3 operands: SUB + MUL
    ([OP_SUB, OP_MUL], [
        "From a batch of ", " items , ", " were removed . The rest were packed into ",
        " identical sets . How many items total after packing ? ", " ."
    ]),
    # 3 operands: DIV + ADD
    ([OP_DIV, OP_ADD], [
        "A total of ", " cookies were shared among ", " children . Each child also got ",
        " extra cookies from a second batch . How many cookies per child in total ? ", " ."
    ]),
    # 3 operands: MUL + MUL
    ([OP_MUL, OP_MUL], [
        "There are ", " buildings each with ", " floors and each floor has ",
        " windows . How many windows total ? ", " ."
    ]),
    # 3 operands: ADD + DIV
    ([OP_ADD, OP_DIV], [
        "A factory made ", " widgets in the morning and ", " in the afternoon . They were packed equally into ",
        " boxes . How many widgets per box ? ", " ."
    ]),
    # 3 operands: MUL + SUB (different wording)
    ([OP_MUL, OP_SUB], [
        "A store ordered ", " packs of ", " notebooks each but returned ",
        " defective notebooks . How many good notebooks remain ? ", " ."
    ]),
    # 3 operands: SUB + ADD
    ([OP_SUB, OP_ADD], [
        "A tank had ", " gallons . After ", " gallons leaked , someone added ",
        " more gallons . How many gallons now ? ", " ."
    ]),
    # 3 operands: DIV + SUB
    ([OP_DIV, OP_SUB], [
        "A pile of ", " bricks is split equally into ", " groups . Then ",
        " bricks are removed from each group . How many bricks per group now ? ", " ."
    ]),
    # 3 operands: DIV + MUL
    ([OP_DIV, OP_MUL], [
        "A rope of ", " meters is cut into ", " equal pieces . Each piece is then folded ",
        " times . How many layers of rope per piece ? ", " ."
    ]),
]

SYNTH_MULTI_NOVEL_TEMPLATES: list[tuple[list[int], list[str]]] = [
    # 3 operands: ADD + ADD
    ([OP_ADD, OP_ADD], [
        "In a garden there are ", " roses , ", " tulips , and ",
        " daisies . How many flowers total ? ", " ."
    ]),
    # 3 operands: ADD + SUB
    ([OP_ADD, OP_SUB], [
        "A shelf had ", " books . ", " new books arrived but ",
        " old books were donated . How many books now ? ", " ."
    ]),
    # 3 operands: MUL + ADD
    ([OP_MUL, OP_ADD], [
        "Each of ", " rooms has ", " chairs , plus there are ",
        " extra chairs in the hallway . How many chairs total ? ", " ."
    ]),
    # 3 operands: SUB + SUB
    ([OP_SUB, OP_SUB], [
        "A farmer had ", " sheep . ", " were sold and later ",
        " wandered off . How many sheep remain ? ", " ."
    ]),
    # 3 operands: MUL + SUB
    ([OP_MUL, OP_SUB], [
        "A workshop built ", " sets of ", " parts each but ",
        " parts failed inspection . How many good parts ? ", " ."
    ]),
    # 3 operands: DIV + ADD
    ([OP_DIV, OP_ADD], [
        "A shipment of ", " items was split among ", " warehouses . Each warehouse received ",
        " bonus items . How many items per warehouse ? ", " ."
    ]),
    # 3 operands: SUB + ADD
    ([OP_SUB, OP_ADD], [
        "A pond had ", " fish . ", " were caught but then ",
        " new fish were released . How many fish now ? ", " ."
    ]),
    # 3 operands: SUB + MUL
    ([OP_SUB, OP_MUL], [
        "Out of ", " tickets , ", " were returned . The remaining tickets were doubled by selling ",
        " copies of each . How many tickets sold ? ", " ."
    ]),
]


def build_synthetic_sample(
    encoder: GeneralArithmeticEncoder,
    rng: random.Random,
    templates: list[tuple[int, str, str, str, str]] | None = None,
    training: bool = True,
    ops_allowed: list[int] | None = None,
) -> dict[str, Any]:
    """Build a single word problem sample.

    Uses the same output format as GeneralArithmeticEncoder.build_sample() so
    it can be collated with regular arithmetic samples.
    """
    if templates is None:
        templates = SYNTH_TRAIN_TEMPLATES

    available = templates
    if ops_allowed is not None:
        available = [t for t in templates if t[0] in ops_allowed]
        if not available:
            available = templates

    op_code, seg1, seg2, seg3, seg4 = rng.choice(available)

    # Generate operands per operation constraints
    if op_code == OP_ADD:
        a = rng.randint(0, 99)
        b = rng.randint(0, 99)
    elif op_code == OP_SUB:
        a = rng.randint(0, 99)
        b = rng.randint(0, a)
    elif op_code == OP_MUL:
        a = rng.randint(2, 99)
        b = rng.randint(2, 9)
    elif op_code == OP_DIV:
        b = rng.randint(2, 9)
        q = rng.randint(1, 99)
        a = q * b
    else:
        raise ValueError(f"Unknown op_code: {op_code}")

    # Compute result
    ast = BinOp(OP_CHAR[op_code], Num(a), Num(b))
    result_int = max(0, compile_and_run(ast))
    result_int = min(result_int, 10**OUT_WIDTH - 1)

    # Format operands and result as zero-padded spaced digits
    a_str = f"{a:0{MAX_DIGITS_PER_OPERAND}d}"
    b_str = f"{b:0{MAX_DIGITS_PER_OPERAND}d}"
    result_str = f"{result_int:0{OUT_WIDTH}d}"

    # Tokenize segments
    seg1_ids = encoder.encode_segment(seg1)
    seg2_ids = encoder.encode_segment(seg2)
    seg3_ids = encoder.encode_segment(seg3)
    seg4_ids = encoder.encode_segment(seg4)

    # Encode digit groups — leading_space depends on whether preceding segment is empty
    a_ids, a_local_pos = encoder.encode_digits(a_str, leading_space=not seg1_ids)
    b_ids, b_local_pos = encoder.encode_digits(b_str, leading_space=not seg2_ids)
    r_ids, r_local_pos = encoder.encode_digits(result_str, leading_space=not seg3_ids)

    # Assemble token sequence
    token_ids = seg1_ids + a_ids + seg2_ids + b_ids + seg3_ids + r_ids + seg4_ids

    # Compute offsets
    a_offset = len(seg1_ids)
    b_offset = len(seg1_ids) + len(a_ids) + len(seg2_ids)
    r_offset = len(seg1_ids) + len(a_ids) + len(seg2_ids) + len(b_ids) + len(seg3_ids)

    # Build input_positions (2 operands x MAX_DIGITS_PER_OPERAND)
    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_vals = [-1] * MAX_OPERANDS

    input_vals[0] = a
    input_vals[1] = b

    for oi, (local_pos, offset, val_str) in enumerate([
        (a_local_pos, a_offset, a_str),
        (b_local_pos, b_offset, b_str),
    ]):
        digit_pos_list = [p + offset for p in local_pos]
        abacus = compute_abacus_positions(
            list(range(len(digit_pos_list))), len(digit_pos_list),
            training=training, rng=rng,
        )
        for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
            slot = oi * MAX_DIGITS_PER_OPERAND + di
            if slot < len(input_positions):
                input_positions[slot] = pos
                input_abacus[slot] = ab_val

    # Result positions
    r_digit_token_positions = [p + r_offset for p in r_local_pos]
    result_positions = r_digit_token_positions
    result_token_ids_list = [token_ids[pos] for pos in result_positions]

    prediction_positions = [p - 1 for p in result_positions]
    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1

    # Add EOS, attention mask, labels
    token_ids.append(encoder.tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask.append(0)

    if len(token_ids) > SEQ_LEN:
        raise ValueError(f"Word problem sample length {len(token_ids)} exceeds {SEQ_LEN}.")

    pad = SEQ_LEN - len(token_ids)
    input_ids = token_ids + [encoder.tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
    result_token_ids_padded = result_token_ids_list + [-1] * (OUT_WIDTH - len(result_token_ids_list))
    prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))
    num_result_tokens = len(result_positions)

    # Expression ops: single binary op
    n_inputs = 2
    ops = _linearize_ops(ast, n_inputs)
    expression_ops = []
    for op_c, left_idx, right_idx, target_idx in ops:
        expression_ops.append([op_c, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    output_digits = [int(c) for c in result_str]
    while len(output_digits) < OUT_WIDTH:
        output_digits = [-1] * (OUT_WIDTH - len(output_digits)) + output_digits

    r_abacus = compute_abacus_positions(
        list(range(OUT_WIDTH)), OUT_WIDTH, training=training, rng=rng,
    )

    # No operator tokens in word problems
    operator_positions = [-1] * MAX_OPS
    operator_types = [-1] * MAX_OPS

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "input_vals": input_vals,
        "expression_ops": expression_ops,
        "num_operands": n_inputs,
        "num_ops": len(ops),
        "result_positions": result_positions_padded,
        "prediction_positions": prediction_positions_padded,
        "result_token_ids": result_token_ids_padded,
        "num_result_tokens": num_result_tokens,
        "output_digits": output_digits,
        "output_val": result_int,
        "result_abacus": r_abacus,
        "operator_positions": operator_positions,
        "operator_types": operator_types,
        "is_general_arithmetic": 1,
        "synth_op": op_code,
        "synth_ops": [op_code] + [-1] * (MAX_OPS - 1),
    }


def _build_multi_op_ast(ops_list: list[int], operand_vals: list[int]):
    """Build a left-associative AST from ops and operands.

    For ops [+, *] and operands [a, b, c]: ((a + b) * c)
    This matches the sequential reading order of word problem templates.
    """
    node = Num(operand_vals[0])
    for i, op_code in enumerate(ops_list):
        node = BinOp(OP_CHAR[op_code], node, Num(operand_vals[i + 1]))
    return node


def build_multi_op_synthetic_sample(
    encoder: GeneralArithmeticEncoder,
    rng: random.Random,
    templates: list[tuple[list[int], list[str]]] | None = None,
    training: bool = True,
) -> dict[str, Any]:
    """Build a multi-operand word problem sample.

    Templates are (ops_list, segments_list) where segments_list has
    n_operands + 2 entries:
      seg[0] operand[0] seg[1] operand[1] ... seg[N-1] operand[N-1] seg[N] result seg[N+1]
    """
    if templates is None:
        templates = SYNTH_MULTI_TRAIN_TEMPLATES

    ops_list, segments = rng.choice(templates)
    n_operands = len(ops_list) + 1
    assert len(segments) == n_operands + 2, (
        f"Template has {len(segments)} segments but needs {n_operands + 2} "
        f"for {n_operands} operands"
    )

    # Generate operands with constraints to keep results in range
    for _attempt in range(200):
        operand_vals = []
        for i in range(n_operands):
            if i == 0:
                operand_vals.append(rng.randint(2, 50))
            else:
                prev_op = ops_list[i - 1]
                if prev_op == OP_MUL:
                    operand_vals.append(rng.randint(2, 9))
                elif prev_op == OP_DIV:
                    operand_vals.append(rng.randint(2, 9))
                elif prev_op == OP_SUB:
                    operand_vals.append(rng.randint(0, 30))
                else:
                    operand_vals.append(rng.randint(0, 50))

        ast = _build_multi_op_ast(ops_list, operand_vals)
        try:
            result_int = compile_and_run(ast)
        except Exception:
            continue
        if result_int < 0 or result_int >= 10**OUT_WIDTH:
            continue
        if any(op == OP_DIV for op in ops_list):
            raw = evaluate_ast(ast)
            if abs(raw - round(raw)) > 0.01:
                continue
        break
    else:
        operand_vals = [rng.randint(1, 30) for _ in range(n_operands)]
        ops_list = [OP_ADD] * (n_operands - 1)
        ast = _build_multi_op_ast(ops_list, operand_vals)
        result_int = compile_and_run(ast)
        result_int = max(0, min(result_int, 10**OUT_WIDTH - 1))

    # Format as zero-padded spaced digits
    operand_strs = [f"{v:0{MAX_DIGITS_PER_OPERAND}d}" for v in operand_vals]
    result_str = f"{result_int:0{OUT_WIDTH}d}"

    # Tokenize segments
    seg_ids_list = [encoder.encode_segment(s) for s in segments]

    # Tokenize operand digit groups
    digit_groups = []
    for oi, op_str in enumerate(operand_strs):
        leading_space = not seg_ids_list[oi]
        ids, local_pos = encoder.encode_digits(op_str, leading_space=leading_space)
        digit_groups.append((ids, local_pos))

    # Result digits — seg[n_operands] precedes the result
    r_leading = not seg_ids_list[n_operands]
    r_ids, r_local_pos = encoder.encode_digits(result_str, leading_space=r_leading)

    # Assemble: seg[0] op0 seg[1] op1 ... seg[N-1] opN-1 seg[N] result seg[N+1]
    token_ids: list[int] = []
    offsets: list[int] = []

    for oi in range(n_operands):
        token_ids.extend(seg_ids_list[oi])
        offsets.append(len(token_ids))
        token_ids.extend(digit_groups[oi][0])

    token_ids.extend(seg_ids_list[n_operands])  # before result
    r_offset = len(token_ids)
    token_ids.extend(r_ids)
    token_ids.extend(seg_ids_list[n_operands + 1])  # after result

    # Build input_positions for all operands
    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_vals = [-1] * MAX_OPERANDS

    for oi in range(n_operands):
        input_vals[oi] = operand_vals[oi]
        local_pos = digit_groups[oi][1]
        offset = offsets[oi]
        digit_pos_list = [p + offset for p in local_pos]
        abacus = compute_abacus_positions(
            list(range(len(digit_pos_list))), len(digit_pos_list),
            training=training, rng=rng,
        )
        for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
            slot = oi * MAX_DIGITS_PER_OPERAND + di
            if slot < len(input_positions):
                input_positions[slot] = pos
                input_abacus[slot] = ab_val

    # Result positions
    r_digit_token_positions = [p + r_offset for p in r_local_pos]
    result_positions = r_digit_token_positions
    result_token_ids_list = [token_ids[pos] for pos in result_positions]

    prediction_positions = [p - 1 for p in result_positions]
    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1

    # Add EOS, attention mask, labels
    token_ids.append(encoder.tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask.append(0)

    if len(token_ids) > SEQ_LEN:
        raise ValueError(f"Multi-op word problem length {len(token_ids)} exceeds {SEQ_LEN}.")

    pad = SEQ_LEN - len(token_ids)
    input_ids = token_ids + [encoder.tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
    result_token_ids_padded = result_token_ids_list + [-1] * (OUT_WIDTH - len(result_token_ids_list))
    prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))
    num_result_tokens = len(result_positions)

    # Expression ops
    linearized = _linearize_ops(ast, n_operands)
    expression_ops = []
    for op_c, left_idx, right_idx, target_idx in linearized:
        expression_ops.append([op_c, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    # synth_ops: padded list of op codes for multi-op classifier target
    wp_ops = list(ops_list) + [-1] * (MAX_OPS - len(ops_list))

    output_digits = [int(c) for c in result_str]
    while len(output_digits) < OUT_WIDTH:
        output_digits = [-1] * (OUT_WIDTH - len(output_digits)) + output_digits

    r_abacus = compute_abacus_positions(
        list(range(OUT_WIDTH)), OUT_WIDTH, training=training, rng=rng,
    )

    operator_positions = [-1] * MAX_OPS
    operator_types = [-1] * MAX_OPS

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "input_vals": input_vals,
        "expression_ops": expression_ops,
        "num_operands": n_operands,
        "num_ops": len(linearized),
        "result_positions": result_positions_padded,
        "prediction_positions": prediction_positions_padded,
        "result_token_ids": result_token_ids_padded,
        "num_result_tokens": num_result_tokens,
        "output_digits": output_digits,
        "output_val": result_int,
        "result_abacus": r_abacus,
        "operator_positions": operator_positions,
        "operator_types": operator_types,
        "is_general_arithmetic": 1,
        "synth_op": -1,  # multi-op: use synth_ops instead
        "synth_ops": wp_ops,
    }


TEMPLATE_TO_OP = {"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL, "div": OP_DIV}


def build_asdiv_sample(
    encoder: GeneralArithmeticEncoder,
    record: dict[str, Any],
    rng: random.Random,
    training: bool = True,
) -> dict[str, Any] | None:
    """Convert a normalized ASDIV record into a word arithmetic sample.

    Finds each operand's surface form in the question text, replaces with
    spaced-digit format, appends an answer segment, and builds full metadata.
    Returns None if the record can't be converted (out of range, operand not found, etc).
    """
    import re

    question = record["question"]
    arguments = record.get("arguments", [])
    answer_value = record.get("answer_value")
    equation = record.get("equation", "")
    template = record.get("program_template", "")

    if answer_value is None:
        return None
    answer_int = int(round(answer_value))
    if answer_int < 0 or answer_int >= 10**OUT_WIDTH or abs(answer_value - answer_int) > 0.01:
        return None

    # Parse operands from arguments — use absolute values since the operation
    # (ADD/SUB/etc.) is tracked separately via ops_list.  ASDIV normalises
    # subtracted operands as negative values (e.g. 13 − 6 stores args [13, −6]).
    operand_vals = []
    for arg in arguments:
        v = arg.get("value")
        if v is None:
            return None
        vi = int(round(abs(v)))
        if vi >= 10**MAX_DIGITS_PER_OPERAND or abs(abs(v) - vi) > 0.01:
            return None
        operand_vals.append(vi)

    n_operands = len(operand_vals)
    if n_operands < 2 or n_operands > MAX_OPERANDS:
        return None

    # Parse ops from equation
    ops_list = []
    if template in TEMPLATE_TO_OP:
        ops_list = [TEMPLATE_TO_OP[template]]
    elif template == "mixed_arithmetic":
        # Parse from equation string: "7+3*2" -> [ADD, MUL]
        tokens = re.split(r'([+\-*/])', equation.strip())
        for tok in tokens:
            tok = tok.strip()
            if tok in ('+', '-', '*', '/'):
                ops_list.append({'+': OP_ADD, '-': OP_SUB, '*': OP_MUL, '/': OP_DIV}[tok])
    else:
        return None

    if len(ops_list) != n_operands - 1:
        return None

    # Find operand surface forms in question text and build segments
    positions: list[tuple[int, int, int]] = []  # (start, end, operand_idx)
    used: set[int] = set()
    for oi, arg in enumerate(arguments):
        surface = str(arg.get("surface_form", str(operand_vals[oi])))
        # Strip leading minus — operation sign is tracked in ops_list, not the operand
        if surface.startswith("-"):
            surface = surface[1:]
        pattern = re.escape(surface)
        found = False
        for m in re.finditer(pattern, question):
            if m.start() not in used:
                positions.append((m.start(), m.end(), oi))
                used.add(m.start())
                found = True
                break
        if not found:
            # Try bare number
            for m in re.finditer(rf'\b{operand_vals[oi]}\b', question):
                if m.start() not in used:
                    positions.append((m.start(), m.end(), oi))
                    used.add(m.start())
                    found = True
                    break
        if not found:
            return None

    positions.sort(key=lambda x: x[0])
    text_order = [oi for _, _, oi in positions]

    # Build text segments: seg[0] op0 seg[1] op1 ... seg[N-1] opN-1 seg[N] result seg[N+1]
    segments: list[str] = []
    prev_end = 0
    for start, end, _ in positions:
        segments.append(question[prev_end:start])
        prev_end = end
    segments.append(question[prev_end:] + " The answer is ")
    segments.append(" .")

    # Reorder operands to text order for tokenization
    ordered_operands = [operand_vals[oi] for oi in text_order]
    operand_strs = [f"{v:0{MAX_DIGITS_PER_OPERAND}d}" for v in ordered_operands]
    result_str = f"{answer_int:0{OUT_WIDTH}d}"

    # Tokenize
    seg_ids_list = [encoder.encode_segment(s) for s in segments]
    digit_groups = []
    for oi, op_str in enumerate(operand_strs):
        leading_space = not seg_ids_list[oi]
        ids, local_pos = encoder.encode_digits(op_str, leading_space=leading_space)
        digit_groups.append((ids, local_pos))

    r_leading = not seg_ids_list[n_operands]
    r_ids, r_local_pos = encoder.encode_digits(result_str, leading_space=r_leading)

    # Assemble tokens
    token_ids: list[int] = []
    offsets: list[int] = []
    for oi in range(n_operands):
        token_ids.extend(seg_ids_list[oi])
        offsets.append(len(token_ids))
        token_ids.extend(digit_groups[oi][0])

    token_ids.extend(seg_ids_list[n_operands])
    r_offset = len(token_ids)
    token_ids.extend(r_ids)
    token_ids.extend(seg_ids_list[n_operands + 1])

    # Map text-order positions back to formula-order for input_positions
    formula_to_text = {}
    for text_idx, formula_idx in enumerate(text_order):
        formula_to_text[formula_idx] = text_idx

    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_vals = [-1] * MAX_OPERANDS

    for formula_oi in range(n_operands):
        text_oi = formula_to_text.get(formula_oi)
        if text_oi is None:
            return None
        input_vals[formula_oi] = operand_vals[formula_oi]
        local_pos = digit_groups[text_oi][1]
        offset = offsets[text_oi]
        digit_pos_list = [p + offset for p in local_pos]
        abacus = compute_abacus_positions(
            list(range(len(digit_pos_list))), len(digit_pos_list),
            training=training, rng=rng,
        )
        for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
            slot = formula_oi * MAX_DIGITS_PER_OPERAND + di
            if slot < len(input_positions):
                input_positions[slot] = pos
                input_abacus[slot] = ab_val

    # Result positions
    r_digit_token_positions = [p + r_offset for p in r_local_pos]
    result_positions = r_digit_token_positions
    result_token_ids_list = [token_ids[pos] for pos in result_positions]
    prediction_positions = [p - 1 for p in result_positions]
    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1

    token_ids.append(encoder.tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask.append(0)

    if len(token_ids) > SEQ_LEN:
        return None

    pad = SEQ_LEN - len(token_ids)
    input_ids = token_ids + [encoder.tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
    result_token_ids_padded = result_token_ids_list + [-1] * (OUT_WIDTH - len(result_token_ids_list))
    prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))

    # Build AST from formula-order ops and operands
    ast = _build_multi_op_ast(ops_list, operand_vals)
    linearized = _linearize_ops(ast, n_operands)
    expression_ops = []
    for op_c, left_idx, right_idx, target_idx in linearized:
        expression_ops.append([op_c, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    wp_ops = list(ops_list) + [-1] * (MAX_OPS - len(ops_list))

    output_digits = [int(c) for c in result_str]
    while len(output_digits) < OUT_WIDTH:
        output_digits = [-1] * (OUT_WIDTH - len(output_digits)) + output_digits

    r_abacus = compute_abacus_positions(
        list(range(OUT_WIDTH)), OUT_WIDTH, training=training, rng=rng,
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "input_vals": input_vals,
        "expression_ops": expression_ops,
        "num_operands": n_operands,
        "num_ops": len(linearized),
        "result_positions": result_positions_padded,
        "prediction_positions": prediction_positions_padded,
        "result_token_ids": result_token_ids_padded,
        "num_result_tokens": len(result_positions),
        "output_digits": output_digits,
        "output_val": answer_int,
        "result_abacus": r_abacus,
        "operator_positions": [-1] * MAX_OPS,
        "operator_types": [-1] * MAX_OPS,
        "is_general_arithmetic": 1,
        "synth_op": ops_list[0] if len(ops_list) == 1 else -1,
        "synth_ops": wp_ops,
    }


def collate_word_arithmetic(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate function that wraps collate_general_arithmetic and adds synth_op(s)."""
    batch = collate_general_arithmetic(examples)
    # Single-op backward compat
    batch["synth_op"] = torch.tensor(
        [e.get("synth_op", -1) for e in examples], dtype=torch.long
    )
    # Multi-op: (B, MAX_OPS)
    batch["synth_ops"] = torch.tensor(
        [e.get("synth_ops", [-1] * MAX_OPS) for e in examples], dtype=torch.long
    )
    return batch


class WordArithmeticBatchGenerator:
    """Generates mixed batches of language, regular arithmetic, and word problems.

    Parameters:
        arith_fraction: target fraction of tokens from regular arithmetic
        synth_fraction: target fraction of tokens from word problems
        remaining fraction goes to language
    """

    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        arith_fraction: float,
        synth_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = GeneralArithmeticEncoder(tokenizer)
        self.tokenizer = tokenizer
        self.arith_fraction = arith_fraction
        self.synth_fraction = synth_fraction
        self.ops_allowed_str: list[str] | None = None
        self.ops_allowed_int: list[int] | None = None
        self.max_operands: int = 20  # max operands for arithmetic samples
        self.multi_op_fraction: float = 0.0  # fraction of WP samples that are multi-op
        self.asdiv_fraction: float = 0.0  # fraction of WP samples from ASDIV
        self.asdiv_records: list[dict[str, Any]] = []

        # Estimate token-count-based sampling probabilities
        # Word problems are roughly the same length as arithmetic samples
        probe = [
            int(sum(self.encoder.build_sample(
                random.Random(seed + i),
            )["attention_mask"]))
            for i in range(32)
        ]
        avg_arith_tokens = int(np.mean(probe))

        # For arithmetic: same formula as ArithmeticMixedBatchGenerator
        numerator = arith_fraction * SEQ_LEN
        denominator = avg_arith_tokens + arith_fraction * (SEQ_LEN - avg_arith_tokens)
        self.arith_probability = max(0.0, min(1.0, numerator / denominator))

        # For word problems: similar estimate
        synth_probe = [
            int(sum(build_synthetic_sample(
                self.encoder, random.Random(seed + 100 + i),
            )["attention_mask"]))
            for i in range(32)
        ]
        avg_wp_tokens = int(np.mean(synth_probe))
        synth_numerator = synth_fraction * SEQ_LEN
        synth_denominator = avg_wp_tokens + synth_fraction * (SEQ_LEN - avg_wp_tokens)
        self.synth_probability = max(0.0, min(1.0, synth_numerator / synth_denominator))

        # Normalize so arith + wp + language = 1
        total_prob = self.arith_probability + self.synth_probability
        if total_prob > 1.0:
            scale = 0.9 / total_prob
            self.arith_probability *= scale
            self.synth_probability *= scale

    def set_ops_allowed(self, ops: list[str] | None) -> None:
        """Set allowed operations using string chars ('+', '-', '*', '/')."""
        self.ops_allowed_str = ops
        if ops is None:
            self.ops_allowed_int = None
        else:
            char_to_code = {'+': OP_ADD, '-': OP_SUB, '*': OP_MUL, '/': OP_DIV}
            self.ops_allowed_int = [char_to_code[c] for c in ops if c in char_to_code]

    def set_multi_op_fraction(self, fraction: float) -> None:
        """Set what fraction of word problem samples should be multi-op."""
        self.multi_op_fraction = max(0.0, min(1.0, fraction))

    def set_synth_probability(self, prob: float) -> None:
        """Override the word problem sampling probability directly."""
        self.synth_probability = max(0.0, min(1.0, prob))

    def set_asdiv_records(self, records: list[dict[str, Any]]) -> None:
        """Set ASDIV records for real word problem mixing."""
        self.asdiv_records = list(records)

    def set_asdiv_fraction(self, fraction: float) -> None:
        """Set what fraction of WP samples should come from ASDIV."""
        self.asdiv_fraction = max(0.0, min(1.0, fraction))

    def set_max_operands(self, n: int) -> None:
        """Set max operands for arithmetic samples (2-20)."""
        self.max_operands = max(2, min(20, n))

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            r = self.rng.random()
            if r < self.arith_probability:
                from embedded_programs.data.arithmetic import ARITH_TRAIN_TEMPLATES
                # Sample num_operands up to current max
                num_op = self.rng.randint(2, self.max_operands) if self.max_operands > 2 else 2
                examples.append(self.encoder.build_sample(
                    self.rng, num_operands=num_op,
                    templates=ARITH_TRAIN_TEMPLATES, training=True,
                    ops_allowed=self.ops_allowed_str,
                ))
            elif r < self.arith_probability + self.synth_probability:
                # Decide: ASDIV, multi-op, or single-op synthetic
                synth_sample = None
                wp_r = self.rng.random()
                if self.asdiv_fraction > 0.0 and self.asdiv_records and wp_r < self.asdiv_fraction:
                    record = self.rng.choice(self.asdiv_records)
                    synth_sample = build_asdiv_sample(self.encoder, record, self.rng, training=True)
                if synth_sample is None and self.multi_op_fraction > 0.0 and self.rng.random() < self.multi_op_fraction:
                    synth_sample = build_multi_op_synthetic_sample(
                        self.encoder, self.rng,
                        templates=SYNTH_MULTI_TRAIN_TEMPLATES,
                        training=True,
                    )
                if synth_sample is None:
                    synth_sample = build_synthetic_sample(
                        self.encoder, self.rng,
                        templates=SYNTH_TRAIN_TEMPLATES,
                        training=True,
                        ops_allowed=self.ops_allowed_int,
                    )
                examples.append(synth_sample)
            else:
                examples.append(self._language_example())
        return collate_word_arithmetic(examples)

    def _language_example(self) -> dict[str, Any]:
        chunk = self.language_source.next_chunk()
        labels = chunk.clone()
        return {
            "input_ids": chunk.tolist(),
            "attention_mask": [1] * SEQ_LEN,
            "labels": labels.tolist(),
            "program_mask": [0] * SEQ_LEN,
            "input_positions": [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
            "input_abacus": [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND),
            "input_vals": [-1] * MAX_OPERANDS,
            "expression_ops": [[OP_NOP, -1, -1, -1]] * MAX_OPS,
            "num_operands": 0,
            "num_ops": 0,
            "result_positions": [-1] * OUT_WIDTH,
            "prediction_positions": [-1] * OUT_WIDTH,
            "result_token_ids": [-1] * OUT_WIDTH,
            "num_result_tokens": 0,
            "output_digits": [-1] * OUT_WIDTH,
            "output_val": -1,
            "result_abacus": [0] * OUT_WIDTH,
            "operator_positions": [-1] * MAX_OPS,
            "operator_types": [-1] * MAX_OPS,
            "is_general_arithmetic": 0,
            "synth_op": -1,
            "synth_ops": [-1] * MAX_OPS,
        }
