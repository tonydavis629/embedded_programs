"""Public listing serialization and crop geometry have no annotation inputs."""
import json

import torch

from embedded_programs.superclevr.reader.listing_serializer import serialize_listing
from embedded_programs.superclevr.reader.crop_features import CropCache, crop_geometry, token_centres


def test_generated_listing_preserves_beliefs_and_converts_public_box_coordinates():
    text = json.dumps([{'bbox_2d': [0, 0, 1000, 500], 'type': 'sedan',
                        'color': 'red', 'material': 'metal', 'size': 'small'}])
    beliefs = [{'color': [.125] * 8}]
    listing = serialize_listing(text, beliefs)
    obj = listing['objects'][0]
    assert obj['centre'] == [320., 120.] and obj['bottom'] == 240.
    assert obj['belief'] == beliefs[0] and listing['text'] == text
    assert serialize_listing('generation failed', [])['objects'] == []
    assert set(listing) == {'text', 'objects'}


def test_crop_geometry_preserves_token_order_and_empty_slots():
    centres = token_centres(2)
    boxes = torch.tensor([[0., 0., 16., 16.], [0., 0., 0., 0.]])
    crops = crop_geometry(boxes, scale=2, margin_tokens=0)
    assert crops[0][0].tolist() == [0] and crops[1][0].numel() == 0
    assert torch.equal(crops[0][1], centres[:1] / 16.)
    wider = crop_geometry(boxes, scale=2, margin_tokens=1)
    assert wider[0][0].tolist() == [0, 1, 40, 41]
    assert wider[1][0].numel() == 0


def test_feature_cache_indices_recover_each_image_and_keep_empty_objects():
    from embedded_programs.superclevr.reader.part_head import gather_object_tokens
    cache = CropCache(scale=2, margin_tokens=0)
    boxes = torch.tensor([[0., 0., 16., 16.], [0., 0., 0., 0.]])
    cache.append(1, torch.ones(1200, 2), boxes)
    cache.append(2, torch.full((1200, 2), 2.), boxes)
    result = cache.payload()
    tokens, positions, mask = gather_object_tokens(result, [(2, 0), (1, 1), (1, 0)], 'cpu')
    assert tokens[:, 0, 0].tolist() == [2., 0., 1.]
    assert mask[:, 0].tolist() == [1., 0., 1.]
