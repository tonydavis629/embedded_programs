"""Training-only scene/part targets for the explicitly program-supervised SFT arm."""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from embedded_programs.superclevr.data.parts import PARTS_BY_SHAPE, part_key
from embedded_programs.superclevr.reader.listing_belief import DISPLAY_TO_FINE, listing_boxes


def part_targets(listing, scene, *, min_iou, n_slots=10):
    """Match training objects by geometry and exact predicted shape, never by answers.

    Unmatched listings have no reference part assignment. Their tool default is inherited;
    this is a weak target, not an oracle annotation for that object. No question is removed.
    """
    objects, reference = listing['objects'][:n_slots], scene['objects']
    matches, overrides = [], []
    ambiguous = 0
    if objects and reference:
        boxes = listing_boxes(listing, n_slots)[:len(objects)].numpy()
        raw = np.array([obj['bbox'] for obj in reference], dtype=np.float32)
        gold_boxes = np.concatenate([raw[:, :2], raw[:, :2] + raw[:, 2:]], 1)
        overlap = np.maximum(0, np.minimum(boxes[:, None, 2:], gold_boxes[None, :, 2:])
                             - np.maximum(boxes[:, None, :2], gold_boxes[None, :, :2])).prod(-1)
        areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(-1)
        union = areas[:, None] + np.maximum(0, raw[:, 2:]).prod(-1)[None] - overlap
        iou = overlap / np.maximum(union, 1e-12)
        same_shape = np.array([[DISPLAY_TO_FINE.get(o['shape'], o['shape']) == g['shape']
                                for g in reference] for o in objects])
        eligible = same_shape & (iou >= min_iou)
        ambiguous = int((eligible.sum(1) > 1).sum())
        left, right = linear_sum_assignment(np.where(eligible, iou, 0), maximize=True)
        matches = [[int(i), int(j)] for i, j in zip(left, right) if eligible[i, j]]
        for slot, source in matches:
            obj = reference[source]
            for name, attrs in sorted(obj.get('parts', {}).items()):
                if name in PARTS_BY_SHAPE[obj['shape']]:
                    overrides.append([slot, part_key(name), attrs['color'], attrs['material'], attrs['size']])
    return overrides, matches, {'listing_objects': len(objects), 'reference_objects': len(reference),
        'matched_objects': len(matches), 'unmatched_listing_objects': len(objects) - len(matches),
        'unmatched_reference_objects': len(reference) - len(matches),
        'listing_objects_with_multiple_eligible_matches': ambiguous, 'part_overrides': len(overrides)}


def tool_target(program, overrides):
    """Serialize arguments only; final-answer text is not an input to this function."""
    return json.dumps({'program': program, 'parts': overrides}, separators=(', ', ': '))
