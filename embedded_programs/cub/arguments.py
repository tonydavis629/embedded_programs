"""Training-only human attribute targets; unknowns never come from species labels."""
from collections import Counter
from pathlib import Path


def training_targets(rows, db, annotations, *, min_certainty):
    """Keep every image; choose strongest positive evidence, then canonical value order."""
    training_ids = {int(r['input']['image_id']) for r in rows}
    records = {image: Counter() for image in training_ids}
    with Path(annotations).open() as handle:
        for line in handle:
            fields = line.split()
            image = int(fields[0])
            if image not in training_ids:
                continue
            attr, present, certainty = map(int, fields[1:4])
            if present and certainty >= min_certainty:
                records[image][attr - 1, certainty] += 1
    result = []
    for row in rows:
        record, values = records[int(row['input']['image_id'])], []
        for members in db.members:
            candidates = [(certainty, count, -members.index(attr))
                for (attr, certainty), count in record.items() if attr in members]
            values.append(1 - max(candidates)[2] if candidates else 0)
        result.append({'id': row['id'], 'attribute_values': values,
            'known_categories': sum(v > 0 for v in values),
            'tool_target': 'B ' + ' '.join(map(str, values)) + ' ;'})
    return result
