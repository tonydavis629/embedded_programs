"""Only equal-data SPACE Soft markers may change their accuracy readout."""
from scripts.eval.result_tokens.spoken_full_pool_figures import spoken_point


def test_only_matching_final_soft_marker_is_replaced():
    row={'task':'superclevr','backbone':'qwen','metrics':{'n':10355,
         'direct_accuracy':{'estimate':.7,'ci95':[.68,.72]}},'source':{'sha256':'abc'}}
    point={'task':'superclevr','backbone':'qwen','arm':'Soft',
           'checkpoint':{'examples':8192},'original_accuracy':{'ood_accuracy':.71,'minutes':30}}
    value=spoken_point(point,row)
    assert value['ood_accuracy']==.7 and value['minutes']==30
    assert value['low']==.68 and value['n']==10355
    assert spoken_point(point|{'checkpoint':{'examples':4096}},row) is None
    assert spoken_point(point|{'checkpoint':{'examples':32768}},row) is None
    assert spoken_point(point|{'arm':'SFT'},row) is None


def test_missing_baseline_requires_the_exact_existing_checkpoint():
    import pytest
    from scripts.eval.result_tokens.spoken_full_pool_figures import completed_baseline
    checkpoint={'path':'/reader','examples':8192,'seconds':120.}
    point={'original_accuracy':None,'checkpoint':checkpoint,'trajectory':'/run'}
    value={'acc':.48,'low':.47,'high':.49,'n':10355}
    new=completed_baseline(point,{'checkpoint':checkpoint},value,{'sha256':'source'})
    assert new['ood_accuracy']==.48 and new['minutes']==2.
    assert new['readout']=='compiled' and new['n']==10355
    with pytest.raises(ValueError,match='checkpoint'):
        completed_baseline(point,{'checkpoint':checkpoint|{'examples':4096}},value,{})
    with pytest.raises(ValueError,match='already'):
        completed_baseline(point|{'original_accuracy':{'ood_accuracy':.4}},
                           {'checkpoint':checkpoint},value,{})


def test_domains_keep_baselines_and_map_gsm_to_its_spoken_source():
    from scripts.eval.result_tokens.spoken_full_pool_figures import spoken_domains
    baseline={'label':'argument SFT','kind':'json','path':'existing','keys':['acc']}
    cfg={'panels':[{'key':'gsm','groups':[{'backbone':'Qwen3.5-4B','arms':[
        baseline,{'label':'SPACE Soft','kind':'summary','path':'old','color':'green'}]}]}]}
    row={'source':{'path':'new','sha256':'pinned'},'metrics':{
        'direct_accuracy':{'estimate':.025,'ci95':[.02,.03]},'n':1319}}
    out=spoken_domains(cfg,{('gsm8k','qwen'):row})
    arms=out['panels'][0]['groups'][0]['arms']
    assert arms[0]==baseline
    assert arms[1]['kind']=='spoken' and arms[1]['n']==1319 and arms[1]['color']=='green'
    assert arms[1]['source']==row['source']
    assert cfg['panels'][0]['groups'][0]['arms'][1]['kind']=='summary'


def test_domains_can_replace_commit_without_changing_soft_or_text_baselines():
    from scripts.eval.result_tokens.spoken_full_pool_figures import spoken_domains
    arms=[{'label':'SPACE Soft','kind':'spoken','source':'soft'},
          {'label':'SPACE Commit','kind':'summary','path':'program'},
          {'label':'text GRPO','kind':'summary','path':'baseline'}]
    cfg={'panels':[{'key':'cub','groups':[{'backbone':'Gemma','arms':arms}]}]}
    row={'source':{'path':'commit','sha256':'pinned'},'metrics':{
        'direct_accuracy':{'estimate':.8,'ci95':[.79,.81]},'n':5794}}
    actual=spoken_domains(cfg,{('cub','gemma'):row},label='SPACE Commit')['panels'][0]['groups'][0]['arms']
    assert actual[0]==arms[0] and actual[2]==arms[2]
    assert actual[1]['metrics']==row['metrics']['direct_accuracy']
    assert actual[1]['source']==row['source'] and actual[1]['n']==5794
