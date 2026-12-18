"""Replay complete Super-CLEVR inference from images with frozen public preprocessing."""
import json
from pathlib import Path
import time

import torch

from embedded_programs.superclevr.reader.crop_features import CropCache
from embedded_programs.superclevr.reader.listing_belief import listing_boxes
from embedded_programs.superclevr.reader.preprocessing import FrozenScenePreprocessor
from embedded_programs.evaluation.paper_study.base_identity import model_files
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.inference import InferenceTimer
from embedded_programs.superclevr.data.inputs import SuperClevrInputs


class FreshSuperClevrInference:
    """Regenerate listings/crops, then execute the fixed downstream checkpoint.

    This profiles the existing multi-stage system, including its frozen autoregressive
    listing source. It does not imply that the entire system is a single LLM pass.
    One image is processed once per batch; no generated listing is reused across calls.
    """
    def __init__(self, backend, pipeline, settings):
        self.backend, self.pipeline, self.settings = backend, pipeline, settings
        self.device = backend.device

    @torch.no_grad()
    def predict(self, rows, *, readout, profile=False):
        timer = InferenceTimer(self.device, profile)
        with timer.phase('upstream_input_preparation'):
            images = list(dict.fromkeys(r['input']['image_index'] for r in rows))
        with timer.phase('upstream_listing'):
            listed = []
            stats = {'prompt_tokens': 0, 'generated_tokens': 0, 'truncated': []}
            for start in range(0, len(images), self.settings['listing_batch']):
                values, measured = self.pipeline.listings(images[start:start + self.settings['listing_batch']])
                listed.extend(values)
                for name in stats:
                    stats[name] += measured[name]
        features = None
        if self.backend.cfg['method'] == 'SPACE':
            cache = CropCache(scale=self.settings['image_scale'], margin_tokens=self.settings['margin_tokens'])
            for start in range(0, len(images), self.settings['feature_batch']):
                chunk = images[start:start + self.settings['feature_batch']]
                with timer.phase('upstream_vision_features'):
                    vision = self.pipeline.features(chunk)
                with timer.phase('upstream_crop_construction'):
                    cache.extend(chunk, vision, [listing_boxes(row, self.settings['n_slots'])
                        for row in listed[start:start + len(chunk)]])
            with timer.phase('upstream_crop_construction'):
                features = cache.payload()
        original = self.backend.inputs
        with timer.phase('upstream_input_preparation'):
            fresh = SuperClevrInputs.generated(dict(zip(images, listed, strict=True)), features,
                hidden=original.hidden, n_slots=self.settings['n_slots'])
        tool = getattr(self.backend, 'tool', None)
        original_tool_inputs = tool.inputs if tool is not None else None
        try:
            self.backend.inputs = fresh
            if tool is not None:
                tool.inputs = fresh
            result = self.backend.predict(rows, readout=readout, profile=profile)
        finally:
            self.backend.inputs = original
            if tool is not None:
                tool.inputs = original_tool_inputs
        if not profile:
            return result
        predictions, downstream = result
        counts = {'upstream_images': len(images), 'upstream_prompt_tokens': stats['prompt_tokens'],
            'upstream_generated_tokens': stats['generated_tokens'],
            'upstream_truncated_listings': sum(stats['truncated'])}
        return predictions, {'phases': timer.phases | downstream['phases'], 'counts': counts | downstream['counts']}


def load_fresh_inference(backend):
    """Use the exact completed construction recipe charged to this trained system."""
    audit = json.loads(Path(backend.cfg['input_audit']).read_text())
    record_path = audit.get('construction_record')
    if not record_path:
        raise ValueError('fresh inference requires the measured public-input construction record')
    record = json.loads(Path(record_path).read_text())
    if record['status'] != 'complete' or record['reference_annotations_accessed']:
        raise ValueError('public-input construction must be complete and annotation-free')
    if file_digest(backend.cfg['input_audit']) != record['input_audit']['sha256']:
        raise ValueError('input audit changed after construction')
    settings = record['profile_settings'] | {
        'listing_batch': min(s['listings']['final_batch'] for s in record['stages'].values()),
        'feature_batch': min(s['features']['final_batch'] for s in record['stages'].values())}
    identity = {str(p): file_digest(p) for p in model_files(settings['model_path'])}
    if identity != record['base_model_sha256']:
        raise ValueError('frozen preprocessing model changed after construction')
    began = time.monotonic()
    pipeline = FrozenScenePreprocessor(model_path=settings['model_path'], device=backend.device,
        scale=settings['image_scale'], max_new=settings['max_new'])
    if torch.device(backend.device).type == 'cuda':
        torch.cuda.synchronize(backend.device)
    metadata = {'initialization_seconds': time.monotonic() - began,
        'construction_record': record_path, 'construction_sha256': file_digest(record_path),
        'settings': settings, 'base_model_sha256': identity,
        'scope': 'Complete existing multi-stage system: regenerate frozen listings for each unique image in a batch, rebuild SPACE crop features, run the learned checkpoint and its requested executor. The text confidence pass re-encodes its image. No reference annotations. Raw image decoding/resizing may reuse the existing image cache.',
        'batch_scope': 'Unique-image reuse within each question batch only; listings/features are regenerated for each measured call. Batch-dependent readout changes are reported by the common profiler.',
        'memory_scope': 'Both the frozen preprocessing model and learned downstream model are resident. This is the implemented two-model deployment, not a minimum-memory weight-sharing optimization.'}
    return FreshSuperClevrInference(backend, pipeline, settings), metadata
