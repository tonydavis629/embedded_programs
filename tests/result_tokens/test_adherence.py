import json

import torch

from scripts.eval.result_tokens.adherence import (
    adherence_metrics, normalize, program_answer, render_report, render_table,
    render_tex, score_run,
)


def record(solver, spoken):
    return {'solver_answer': solver, 'spoken_answer': spoken}


def test_spoken_answer_matches_regardless_of_case_period_and_underscore():
    assert normalize('Rusty Blackbird.') == normalize('Rusty_Blackbird')
    assert normalize(' SAT ') == normalize('sat')


def test_publication_reports_only_adherence():
    rows = [record('a', 'a')] * 95 + [record('b', 'b')] * 24
    rows += [record('b', 'a')] * 4 + [record('b', 'c')] * 5
    result = {'task': 'superclevr', 'family': 'qwen', 'name': 'final',
              'run': '/run/final', 'readback_updates': 6144, 'seconds': 1,
              'metrics': adherence_metrics(rows, 'superclevr')}
    tex = render_tex([result, result])
    assert r'\speakSuperclevrQwenAltAdherence}{0.930}' in tex
    assert all(name not in tex for name in ('Fidelity', 'Estimate', 'EndToEnd', 'Solver'))
    table = render_table([result])
    assert 'Super-CLEVR & Qwen3.5-4B & 0.930' in table
    assert 'Program' not in table and 'Spoken' not in table
    report = render_report({'config_path': 'publication.json'}, [result])
    assert '| 6144 | 128 | 0.930 |' in report
    assert 'solver_accuracy' not in report and 'spoken_accuracy' not in report


def test_adherence_needs_no_reference_answers_and_excludes_missing_results():
    rows = [{'solver_answer': 'UNSAT', 'spoken_answer': 'UNSAT.'},
            {'solver_answer': 'UNSAT', 'spoken_answer': 'SAT'},
            {'solver_answer': None, 'spoken_answer': '0'}]
    metrics = adherence_metrics(rows, 'sat')
    assert metrics['agreement'] == .5
    assert metrics['no_token_count'] == 1 and metrics['n_with_token'] == 2
    assert metrics['n'] == 3


def test_numeric_adherence_accepts_equivalent_numbers_but_not_extra_text():
    rows = [{'solver_answer': '1.2E+3', 'spoken_answer': '1,200.00.'},
            {'solver_answer': '0.25', 'spoken_answer': '.250'},
            {'solver_answer': '0.25', 'spoken_answer': '-.250'},
            {'solver_answer': '12', 'spoken_answer': '12 or 13'}]
    assert adherence_metrics(rows, 'gsm8k')['agreement'] == .5


def test_program_answer_uses_exact_numeric_inputs_and_sat_result_order():
    from embedded_programs.result_tokens.data import result_vocabulary
    vocabulary = result_vocabulary('sat', {})
    assert program_answer('sat', torch.tensor([.9, .1, 0.]), vocabulary) == 'UNSAT'
    assert program_answer('sat', torch.tensor([0., 0., 1.]), vocabulary) == 'UNRESOLVED'
    assert program_answer('gsm8k', torch.tensor([1.]), numeric=(1234567890123456789, -8)) == '12345678901.23456789'
    assert program_answer('gsm8k', torch.tensor([0.]), numeric=(10, 0)) is None


def test_adherence_corpus_does_not_open_reference_answer_files(tmp_path):
    from embedded_programs.result_tokens.data import ReadbackCorpus

    class Tokenizer:
        eos_token_id = 2

        def encode(self, text, **kwargs):
            return [3, 4]

    public = tmp_path / 'public.jsonl'
    public.write_text(json.dumps({'id': 'public', 'input': {'question': 'How many?'}}) + '\n')
    spec = {'inputs': {'path': str(public)}, 'answers': {'path': str(tmp_path / 'absent.jsonl')}}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'splits': {'train': spec, 'validation': spec}}))
    corpus = ReadbackCorpus({'task': 'gsm8k'}, {'manifest': str(manifest)}, None,
                            Tokenizer(), supervision=False)
    assert corpus.splits['validation'] == [{'id': 'public', 'prompts': [[3, 4, 2]]}]


def test_numeric_evaluation_observes_the_result_in_the_generation_pass(monkeypatch):
    import scripts.eval.result_tokens.adherence as evaluation
    from embedded_programs.result_tokens.tasks import NumericFeatures

    class Program(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = NumericFeatures()

        def forward(self):
            digits = self.features(torch.tensor([75]), torch.tensor([-1]))
            return torch.cat([digits, torch.ones(1, 1)], -1)

    class Model:
        program = Program()
        backbone = None

        def generate(self, **inputs):
            self.program()
            return torch.tensor([[2, 3, 4]])

    class Tokenizer:
        pad_token_id = 0

        def decode(self, *args, **kwargs):
            return '7.50.'

    class Corpus:
        splits = {'validation': [{'id': 'one'}]}

        def __init__(self, *args, **kwargs):
            pass

        def batch(self, rows, *, device, answers):
            assert not answers
            return {'input_ids': torch.tensor([[2, 3]])}, None

    training = {'entry': {'task': 'gsm8k', 'family': 'qwen', 'name': 'numeric'}}
    monkeypatch.setattr(evaluation, 'load_trained_readback', lambda *a, **k: (Model(), Tokenizer(), {}, training))
    monkeypatch.setattr(evaluation, 'ReadbackCorpus', Corpus)
    monkeypatch.setattr(evaluation, 'left_pad_readback_inputs', lambda inputs: inputs)
    monkeypatch.setattr(evaluation, 'eos_ids', lambda *args: {1})
    result = score_run('/unused', {'device': 'cpu', 'pool': 1, 'examples': 1, 'seed': 0, 'max_new_tokens': 24})
    assert result['metrics']['n'] == 1 and result['metrics']['agreement'] == 1.
    assert result['metrics']['no_token_count'] == 0
    assert result['records'][0]['solver_answer'] == '7.5'
    assert 'answer' not in result['records'][0]
