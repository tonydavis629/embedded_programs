"""Public crop geometry for frozen vision features at the declared image resolution."""
from functools import lru_cache

import torch

from embedded_programs.superclevr.data.dataset import IMAGE_SIZE

GRID = (30, 40)


@lru_cache(maxsize=None)
def token_centres(scale):
    """Row-major merged vision-token centres, expressed in native image pixels."""
    rows, cols = IMAGE_SIZE[1] * scale // 32, IMAGE_SIZE[0] * scale // 32
    y, x = torch.meshgrid((torch.arange(rows) + .5) * IMAGE_SIZE[1] / rows,
                          (torch.arange(cols) + .5) * IMAGE_SIZE[0] / cols, indexing='ij')
    return torch.stack([x.flatten(), y.flatten()], -1)


def crop_geometry(boxes, *, scale, margin_tokens):
    """Per public box: token indices and positions relative to its unexpanded bounds."""
    centres = token_centres(scale)
    margin = 32 / scale * margin_tokens
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = box.tolist()
        if x2 <= x1 or y2 <= y1:
            crops.append((torch.zeros(0, dtype=torch.long), torch.zeros(0, 2)))
            continue
        inside = ((centres[:, 0] >= x1 - margin) & (centres[:, 0] <= x2 + margin)
                  & (centres[:, 1] >= y1 - margin) & (centres[:, 1] <= y2 + margin)).nonzero().flatten()
        positions = (centres[inside] - box[:2]) / (box[2:] - box[:2])
        crops.append((inside, positions))
    return crops


class CropCache:
    """Append public-image crops in order, preserving even empty object slots."""
    def __init__(self, *, scale, margin_tokens):
        self.scale, self.margin_tokens = scale, margin_tokens
        self.tokens, self.positions, self.index, self.boxes = [], [], {}, {}
        self.offset, self.empty = 0, None

    def append(self, image, features, boxes):
        self.empty = features[:0].cpu()
        ranges = []
        for inside, positions in crop_geometry(boxes, scale=self.scale, margin_tokens=self.margin_tokens):
            if len(inside):
                self.tokens.append(features[inside.to(features.device)].cpu())
                self.positions.append(positions)
            ranges.append((self.offset, self.offset + len(inside)))
            self.offset += len(inside)
        self.index[image], self.boxes[image] = ranges, boxes

    def extend(self, images, features, boxes):
        """Commit a whole batch after extraction succeeds, so OOM retries stay exact."""
        pending = CropCache(scale=self.scale, margin_tokens=self.margin_tokens)
        pending.offset = self.offset
        for image, feature, box in zip(images, features, boxes, strict=True):
            pending.append(image, feature, box)
        self.tokens.extend(pending.tokens)
        self.positions.extend(pending.positions)
        self.index.update(pending.index)
        self.boxes.update(pending.boxes)
        self.offset, self.empty = pending.offset, pending.empty

    def payload(self):
        return {'tokens': torch.cat(self.tokens) if self.tokens else self.empty,
                'positions': torch.cat(self.positions) if self.positions else torch.zeros(0, 2),
                'index': self.index, 'boxes': self.boxes}
