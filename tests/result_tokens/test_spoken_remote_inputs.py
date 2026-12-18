"""A held-out readback must work without copying unrelated training feature caches."""
import json
import torch
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.superclevr.data.inputs import SuperClevrInputs


def test_test_big_can_load_without_train_or_validation_artifacts(tmp_path):
    listings=tmp_path/'listing.json';listings.write_text('{}')
    features=tmp_path/'tokens.pt';torch.save({'tokens':torch.zeros(2,3,7)},features)
    audit=tmp_path/'audit.json';audit.write_text(json.dumps({'reference_annotations_accessed':False,
        'splits':{'test_big':{'listings':{'path':str(listings),'sha256':file_digest(listings)},
                            'features':{'path':str(features)}}}}))
    inputs=SuperClevrInputs(audit,splits=['test_big'])
    assert inputs.hidden==7 and set(inputs.features)=={'test'}
