"""End-to-end evaluation freezes validation choices and scores identical public rows."""
import json
from pathlib import Path
import pytest


def test_test_corpus_never_reads_reference_files(tmp_path):
    from embedded_programs.result_tokens.data import ReadbackCorpus
    class Tokenizer:
        eos_token_id = 2
        def encode(self, text, **kw): return [3]
    specs = {}
    for split in ('train', 'validation', 'test'):
        path = tmp_path / f'{split}.jsonl'
        path.write_text(json.dumps({'id': split, 'input': {'question': split}})+'\n')
        specs[split] = {'inputs': {'path': str(path)}, 'answers': {'path': '/absent/answers'}}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'splits': specs}))
    corpus = ReadbackCorpus({'task': 'gsm8k'}, {'manifest': str(manifest)}, None, Tokenizer(),
                            supervision=False, evaluation_split='test')
    assert corpus.splits['test'][0]['id'] == 'test'
    assert 'answer' not in corpus.splits['test'][0]
    assert 'validation' not in corpus.splits


def test_public_hash_sample_is_order_independent_and_keeps_small_pools():
    from embedded_programs.result_tokens.end_to_end import sample_public_rows
    rows = [{'id': str(i), 'metadata': {'length': i % 10}} for i in range(3000)]
    selected = sample_public_rows(rows, examples=2000, seed='reader hash', minimum_length=5)
    assert len(selected) == 1500
    assert selected == sample_public_rows(list(reversed(rows)), examples=2000, seed='reader hash', minimum_length=5)
    assert all(r['metadata']['length'] >= 5 for r in selected)
    short = sample_public_rows(rows, examples=2000, seed='reader hash', minimum_length=2, maximum_length=4)
    assert len(short) == 900
    assert all(2 <= r['metadata']['length'] <= 4 for r in short)


def test_paired_bootstrap_flags_product_direct_disagreement():
    from embedded_programs.result_tokens.end_to_end import paired_metrics
    records = [{'id': str(i), 'solver_answer': 'a', 'spoken_answer': 'a'} for i in range(100)]
    result = paired_metrics(records, 'clutrr', .5, [True]*100, replicates=200, seed=4)
    assert result['adherence']['estimate'] == 1
    assert result['audit']['accuracy_product']['estimate'] == .5
    assert result['direct_accuracy']['estimate'] == 1
    assert result['audit']['product_direct_disagreement']
    assert result['audit']['product_minus_direct']['ci95'] == [-.5, -.5]


def test_bootstrap_uses_public_groups_not_individual_rows():
    from embedded_programs.result_tokens.end_to_end import paired_metrics
    rows = [{'id': str(i), 'group': 'same', 'solver_answer': 'a',
             'spoken_answer': 'a' if i % 2 else 'b'} for i in range(10)]
    result = paired_metrics(rows, 'clutrr', .8, [False]*10, replicates=100, seed=2)
    assert result['groups'] == 1
    assert result['adherence']['ci95'] == [.5, .5]


def test_selection_only_uses_validation_and_pins_weights(tmp_path):
    from embedded_programs.result_tokens.end_to_end import select_speaker
    rounds=[]
    for i,score in enumerate((.98,.995)):
        run=tmp_path/f'run{i}';run.mkdir();(run/'readback.pt').write_bytes(bytes([i]))
        val=tmp_path/f'val{i}';val.mkdir()
        records=[{'id':str(j),'solver_answer':'a','spoken_answer':'a' if j<int(score*200) else 'b'} for j in range(200)]
        (val/'summary.json').write_text(json.dumps({'results':[{'run':str(run),'task':'clutrr','records':records,'metrics':{'n':200,'agreement':score}}]}))
        rounds.append({'training_dir':str(run),'validation_dir':str(val)})
    choice=select_speaker({'rounds':rounds, 'test_accuracy':[1.,0.]})
    assert choice['run'] == rounds[1]['training_dir']
    assert choice['validation_adherence'] == .995 and len(choice['speaker_sha256']) == 64


def test_direct_audit_formats_reference_classes_without_changing_generation():
    from scripts.eval.result_tokens.end_to_end_audit import reference_text
    assert reference_text('sat', False, None) == 'UNSAT'
    assert reference_text('cub', 1, ['Bird_a','Bird_b']) == 'Bird_b'
    assert reference_text('gsm8k', 12.0, None) == '12'


def test_empty_superclevr_law_is_an_unresolved_program_not_first_answer():
    import torch
    from scripts.eval.result_tokens.adherence import program_answer
    assert program_answer('superclevr', torch.zeros(2), ['a', 'b']) is None


def test_frozen_audit_checks_receipt_then_scores_same_ids(tmp_path):
    import hashlib
    from scripts.eval.result_tokens.end_to_end_audit import audit_frozen
    def artifact(name, rows):
        p=tmp_path/name
        p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    generated=artifact('generated.jsonl', [
        {'id':'a','solver_answer':'SAT','spoken_answer':'SAT.'},
        {'id':'b','solver_answer':'UNSAT','spoken_answer':'SAT.'}])
    public=artifact('inputs.jsonl',[{'id':i,'metadata':{'group':i}} for i in ['a','b']])
    answers=artifact('answers.jsonl',[{'id':'a','answer':False},{'id':'b','answer':True}])
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'splits':{'test':{'inputs':public,'answers':answers}}}))
    cfg={'manifest':str(manifest),'evaluation_split':'test','task':'sat','published_accuracy':.5,
         'bootstrap_seed':0,'bootstrap_replicates':100}
    result=audit_frozen(cfg,generated)
    assert result['n']==2 and result['adherence']['estimate']==.5
    assert result['direct_accuracy']['estimate']==.5 and result['audit']['accuracy_product']['estimate']==.25
    assert result['reference_diagnostics']['subset_program_accuracy']==0.
    assert result['reference_diagnostics']['speaker_corrects_program_error']==1
    assert result['reference_diagnostics']['speaker_harms_correct_program']==0
    assert result['reference_diagnostics']['adherence_when_program_correct'] is None
    with_program_ci=audit_frozen(cfg | {'program_accuracy_ci':True},generated)
    assert with_program_ci['program_accuracy']=={'estimate':0.,'ci95':[0.,0.]}
    assert with_program_ci['direct_accuracy']==result['direct_accuracy']
    Path(generated['path']).write_text('changed')
    Path(answers['path']).unlink()
    with pytest.raises(ValueError,match='frozen generation checksum'):
        audit_frozen(cfg,generated)


def test_named_unresolved_sat_result_is_counted_even_when_spoken_faithfully():
    from embedded_programs.result_tokens.end_to_end import paired_metrics
    rows=[{'id':'failure','solver_answer':'UNRESOLVED','spoken_answer':'UNRESOLVED.'}]
    result=paired_metrics(rows,'sat',.5,[False],replicates=10)
    assert result['adherence']['estimate'] is None
    assert result['no_token_count']==1 and result['n_with_token']==0
    assert result['audit']['strict_adherence']['estimate']==1.


def test_program_replay_audit_recognizes_matching_failures_without_granting_accuracy():
    from scripts.eval.result_tokens.end_to_end_audit import program_matches_published
    assert program_matches_published('sat','UNRESOLVED',None,None)
    assert program_matches_published('superclevr',None,None,None)
    assert not program_matches_published('superclevr',None,'no',None)
    assert program_matches_published('gsm8k','2E+3','2000',None)


def test_conditional_adherence_keeps_no_token_rows_in_direct_accuracy():
    from embedded_programs.result_tokens.end_to_end import paired_metrics
    from scripts.eval.result_tokens.adherence import adherence_metrics
    rows=[{'id':'a','solver_answer':'SAT','spoken_answer':'SAT'},
          {'id':'b','solver_answer':None,'spoken_answer':'UNSAT'},
          {'id':'c','solver_answer':'UNRESOLVED','spoken_answer':'UNRESOLVED'}]
    result=paired_metrics(rows,'sat',.5,[True,True,False],replicates=100,seed=3)
    assert result['adherence']=={'estimate':1.,'ci95':[1.,1.]}
    assert result['no_token_count']==2 and result['n_with_token']==1 and result['n']==3
    assert result['direct_accuracy']['estimate']==pytest.approx(2/3)
    assert result['audit']['strict_adherence']['estimate']==pytest.approx(2/3)
    assert adherence_metrics(rows,'sat')['agreement']==1.


def test_zero_mass_and_invalid_numeric_results_do_not_create_adherence_tokens():
    from scripts.eval.result_tokens.adherence import adherence_metrics
    records = [
        {'solver_answer': '2', 'spoken_answer': '2', 'solver_total_mass': 0.},
        {'solver_answer': '2', 'spoken_answer': '2', 'solver_valid': False},
        {'solver_answer': '2', 'spoken_answer': '2', 'solver_total_mass': 1.e-12},
    ]
    metrics = adherence_metrics(records, 'gsm8k')
    assert metrics['n_with_token'] == 1 and metrics['no_token_count'] == 2
    assert metrics['agreement'] == 1.


def test_generated_headlines_show_conditional_adherence_no_token_and_direct(tmp_path):
    from scripts.eval.result_tokens.end_to_end_results import main
    from embedded_programs.result_tokens.end_to_end import paired_metrics
    from embedded_programs.evaluation.paper_study.data import file_digest
    records = [{'id': 'a', 'solver_answer': 'SAT', 'spoken_answer': 'SAT'},
               {'id': 'b', 'solver_answer': 'UNRESOLVED', 'spoken_answer': 'UNSAT'}]
    validation = tmp_path/'validation.json'
    validation.write_text(json.dumps({'results': [{'run': '/speaker', 'task': 'sat', 'records': records}]}))
    source = tmp_path/'result.json'
    source.write_text(json.dumps({
        'selection': {'run': '/speaker', 'speaker_sha256': 'speaker-hash',
                      'validation_artifact': str(validation), 'validation_sha256': file_digest(validation)},
        'reader_artifact': {'sha256': 'reader-hash'}, 'language_development': {'perplexity': 12.},
        'metrics': paired_metrics(records, 'sat', .5, [True, True], replicates=100)}))
    main({'output_dir': str(tmp_path/'out'), 'config_path': 'aggregation.json',
          'cells': [{'task': 'sat', 'backbone': 'qwen', 'evaluation_summary': str(source)}]})
    table = (tmp_path/'out/end_to_end_results.tex').read_text()
    macros = (tmp_path/'out/end_to_end_macros.tex').read_text()
    report = (tmp_path/'out/results.md').read_text()
    assert 'No token' in table and 'Direct accuracy' in table
    assert r'\etoeSatQwenNoToken}{1}' in macros
    assert r'\etoeSatQwenN}{2}' in macros
    assert r'\etoeSatQwenDirectAcc}{1.0000}' in macros
    assert r'\etoeSatQwenAdherence}{1.0000}' in macros
    assert all(word not in (table + macros + report).lower() for word in ('strict', 'product'))
