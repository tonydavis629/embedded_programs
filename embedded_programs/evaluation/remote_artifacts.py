"""Resolve Git handoff artifacts while retaining producer-only weight receipts."""
import json
from pathlib import Path

from embedded_programs.evaluation.paper_study.data import file_digest


class RemoteArtifacts:
    """Map producer paths to hash-verified exports; never synthesize local weights."""

    def __init__(self, summary):
        self.files, self.weights, self.receipts = {}, {}, []
        self._load(Path(summary).parent.parent / 'verification.json')
        # The exported summary itself must belong to the verified bundle.
        if str(Path(summary)) not in self.files:
            raise ValueError('remote artifact summary is absent from its receipt')
        self.resolve(summary)

    def _load(self, path):
        path = path.resolve()
        if str(path) in self.receipts:
            return
        self.receipts.append(str(path))
        record = json.loads(path.read_text())
        # Load predecessor bundles first: current receipts supersede interim snapshots.
        for key in ('training_artifacts', 'setup_artifacts', 'setup_bundle',
                    'previous_setup_and_environment_bundle'):
            if key in record:
                root = Path(record[key])
                self._load(root / ('verification.json' if (root / 'verification.json').exists() else 'manifest.json'))
        for entry in record['files']:
            for alias in (entry['path'], str(Path(entry['path']).resolve()), entry.get('source'), entry.get('physical_source'), entry.get('source_realpath')):
                if alias:
                    self.files[alias] = entry
        for entry in record.get('checkpoint_receipts', []):
            if isinstance(entry, dict):
                self.weights[entry['path']] = entry

    def resolve(self, path):
        entry = self.files.get(str(path))
        if entry is None:
            return Path(path)  # Public datasets remain local and undergo their normal hash checks.
        target = Path(entry['path'])
        if target.stat().st_size != entry['bytes'] or file_digest(target) != entry['sha256']:
            raise ValueError(f'remote artifact hash/size changed: {target}')
        return target

    def verify_weights(self, path, sha256):
        receipt = self.weights.get(str(path))
        if receipt is None or receipt['sha256'] != sha256:
            raise ValueError('remote weight receipt does not match the evaluated checkpoint')
