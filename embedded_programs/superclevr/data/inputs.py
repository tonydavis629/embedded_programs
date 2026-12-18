"""Public Super-CLEVR listings and frozen vision features, separate from all labels."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief
from embedded_programs.superclevr.data.dataset import split_of
from embedded_programs.superclevr.reader.listing_belief import DISPLAY_TO_FINE, listing_belief
from embedded_programs.superclevr.reader.part_head import gather_object_tokens
from embedded_programs.evaluation.paper_study.data import file_digest


class SuperClevrInputs:
    def __init__(self, audit_path, n_slots=10, *, splits=None):
        audit = json.loads(Path(audit_path).read_text())
        if audit['reference_annotations_accessed']:
            raise ValueError('the input cache must have public-input provenance')
        self.n_slots = n_slots
        self._scenes = {}
        self.listings, self.features = {}, {}
        tags = {'train': 'train', 'validation': 'val', 'test_small': 'test', 'test_big': 'test'}
        # Frozen readback can ship only its evaluated split, without 25 GB of unused caches.
        for split in (splits or ('train', 'validation', 'test_small')):
            tag = tags[split]
            source = audit['splits'][split]
            entry = source['listings']
            if file_digest(entry['path']) != entry['sha256']:
                raise ValueError('listing source changed after the public audit')
            self.listings[tag] = {int(k): v for k, v in json.loads(Path(entry['path']).read_text()).items()}
            self.features[tag] = torch.load(source['features']['path'], map_location='cpu',
                                             weights_only=False, mmap=True)
        self.hidden = next(iter(self.features.values()))['tokens'].shape[-1]

    @classmethod
    def generated(cls, listings, features, *, hidden, n_slots=10):
        """Use freshly predicted public inputs through the same batching/scene logic."""
        self = cls.__new__(cls)
        self.n_slots, self.hidden, self._scenes = n_slots, hidden, {}
        tags = {split_of(image) for image in listings}
        self.listings = {tag: {i: row for i, row in listings.items() if split_of(i) == tag} for tag in tags}
        self.features = {tag: features for tag in tags} if features is not None else {}
        return self

    def listing(self, image):
        return self.listings[split_of(image)].get(image, {'text': '', 'objects': []})

    def base_scene(self, image):
        # Bound each input source's cache independently; fresh profiling batches
        # must not be retained by a class-wide cache keyed on their instance.
        if image not in self._scenes:
            if len(self._scenes) == 512:
                del self._scenes[next(iter(self._scenes))]
            self._scenes[image] = listing_belief(self.listing(image), self.n_slots)
        return self._scenes[image]

    def batch(self, rows, tokenizer, device):
        """Keep each question, including empty listings/crops; no annotation files are opened."""
        tokens = tokenizer([r['input']['question'] for r in rows], padding=True, return_tensors='pt')
        images = [r['input']['image_index'] for r in rows]
        beliefs = [self.base_scene(i) for i in images]
        scene = SceneBelief(*(torch.cat([getattr(b, field) for b in beliefs]).to(device)
                             for field in ('presence', 'attrs', 'rel')))
        crop_batches, position_batches, masks, image_rows, slots, shapes = [], [], [], [], [], []
        shape_values = DEFAULT_SPACE.values('shape')
        for b, image in enumerate(images):
            objects = self.listing(image)['objects'][:self.n_slots]
            if not objects:
                continue
            cache = self.features[split_of(image)]
            if image in cache['index']:
                crops, positions, mask = gather_object_tokens(cache, [(image, k) for k in range(len(objects))], 'cpu')
            else:
                crops, positions, mask = (torch.zeros(len(objects), 1, self.hidden),
                                         torch.zeros(len(objects), 1, 2), torch.zeros(len(objects), 1))
            crop_batches.append(crops)
            position_batches.append(positions)
            masks.append(mask)
            image_rows.extend([b] * len(objects))
            slots.extend(range(len(objects)))
            for obj in objects:
                name = DISPLAY_TO_FINE.get(obj['shape'], obj['shape'])
                shapes.append(shape_values.index(name) if name in shape_values else 0)
        width = max((x.shape[1] for x in crop_batches), default=1)
        cat = lambda batches, tail: torch.cat([F.pad(x, (0, 0, 0, width - x.shape[1]))
                                               for x in batches]).to(device) if batches else torch.zeros(0, width, tail, device=device)
        return {'input_ids': tokens['input_ids'].to(device), 'attention_mask': tokens['attention_mask'].to(device),
            'scene': scene, 'crops': cat(crop_batches, self.hidden), 'positions': cat(position_batches, 2),
            'crop_mask': torch.cat([F.pad(x, (0, width - x.shape[1])) for x in masks]).to(device)
                         if masks else torch.zeros(0, width, device=device),
            'shapes': torch.tensor(shapes, dtype=torch.long, device=device),
            'image_rows': torch.tensor(image_rows, dtype=torch.long, device=device),
            'object_slots': torch.tensor(slots, dtype=torch.long, device=device)}
