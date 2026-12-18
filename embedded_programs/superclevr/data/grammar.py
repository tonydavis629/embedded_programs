"""Public generator schemas define a shared program prior without labeled examples.

The nine published CLEVR template files and this repository's declared part/deep
generator define syntax only. Filter values remain free typed slots. No template
is assigned to a question and no empirical program frequencies become priors.
"""
from itertools import product
import json
from pathlib import Path

from embedded_programs.superclevr.program.programs import FUNCTIONS
from embedded_programs.superclevr.program.program_inventory import load_inventory
from embedded_programs.evaluation.paper_study.data import file_digest


def load_public_inventory(path):
    """All study methods use the same frozen, annotation-independent DSL prior."""
    grammar = json.loads(Path(path).read_text())
    if grammar['reference_examples_accessed'] or grammar['empirical_program_counts_used']:
        raise ValueError('the shared grammar must be independent of reference programs')
    source = grammar['inventory']
    if file_digest(source['path']) != source['sha256']:
        raise ValueError('the frozen public grammar changed')
    return load_inventory(source['path'])


def load_public_lexicon(path):
    """Public surface forms of DSL values (synonyms, category nouns, plurals); hash-pinned."""
    manifest = json.loads(Path(path).read_text())
    if manifest['reference_examples_accessed']:
        raise ValueError('the lexicon must be independent of reference examples')
    source = manifest['lexicon']
    if file_digest(source['path']) != source['sha256']:
        raise ValueError('the frozen public lexicon changed')
    return json.loads(Path(source['path']).read_text())


def template_key(nodes):
    """Expand a public template DAG into its filter-free postfix skeleton."""
    def emit(i):
        node = nodes[i]
        tokens = [t for source in node['inputs'] for t in emit(source)]
        function = node['type']
        if function.startswith('relate_filter'):
            tokens.append('relate')
            suffix = function.removeprefix('relate_filter').removeprefix('_')
        elif function.startswith('filter'):
            suffix = function.removeprefix('filter').removeprefix('_')
            if suffix in ('color', 'material', 'shape', 'size'):
                suffix = ''
        else:
            suffix = function
        if suffix:
            if suffix not in FUNCTIONS:
                raise ValueError(f'unsupported public schema operation: {function}')
            tokens.append(suffix)
        return tokens
    return ' '.join(emit(len(nodes) - 1))


def extension_keys():
    """Syntax of the local generator's declared seven families, with no scene sampling."""
    chain = lambda hops: ['scene', 'unique'] + ['relate', 'unique'] * hops
    keys = set()
    for hops, attr in product((0, 1), ('color', 'material', 'size')):
        keys.add(' '.join(chain(hops) + ['part_of', 'query_p' + attr]))
    for root in ('count', 'exist'):
        keys.add('scene parts_role owners ' + root)
    for left, right, attr in product((0, 1), (0, 1), ('color', 'material', 'size')):
        tokens = chain(left) + ['part_of', 'query_p' + attr]
        tokens += chain(right) + ['part_of', 'query_p' + attr, 'equal_' + attr]
        keys.add(' '.join(tokens))
    for comparison in ('equal_integer', 'less_than', 'greater_than'):
        keys.add('scene parts_role owners count scene parts_role owners count ' + comparison)
    for hops in (3, 4, 5):
        keys.add(' '.join(chain(hops - 1) + ['relate', 'count']))
        for attr in ('color', 'material', 'size', 'shape'):
            keys.add(' '.join(chain(hops) + ['query_' + attr]))
    return keys
