"""Behavioral checks for the appendix controls."""
import torch
import pytest
from tests.resources import needs_clutrr_rules


def test_vote_keeps_failure_and_uses_predeclared_first_sample_ties():
    from scripts.controls.vote import vote
    assert vote([None,None,'brother']) is None
    assert vote(['sister','brother']) == 'sister'
    assert vote([]) is None


@needs_clutrr_rules
def test_legality_accepts_any_legal_bracketing_without_using_an_answer():
    from scripts.controls.vote import legal_relations
    from embedded_programs.clutrr.algebra import KinshipAlgebra
    from embedded_programs.clutrr.program import hard_answer_set
    algebra=KinshipAlgebra()
    assert legal_relations(['brother','sister'],2,algebra)
    assert not legal_relations(['brother'],2,algebra)
    assert not legal_relations(['invented','sister'],2,algebra)
    for a in algebra.edge_relations:
        for b in algebra.edge_relations:
            expected=bool(hard_answer_set([a,b],algebra)-{'INVALID'})
            assert legal_relations([a,b],2,algebra)==expected


def test_table_controls_preserve_rows_or_binary_sparsity_without_mutating_source():
    from scripts.controls.cub_controls import altered_table
    table=torch.tensor([[0.,2.,3.,0.],[4.,0.,0.,0.],[0.,0.,5.,6.]])
    before=table.clone()
    shuffled,evidence=altered_table(table,'row_shuffle',seed=7)
    assert torch.equal(shuffled,table[evidence['permutation']])
    binary,_=altered_table(table,'random_binary',seed=7)
    assert torch.equal((binary>0).sum(1),(table>0).sum(1))
    assert set(binary.flatten().tolist()) <= {0.,100.}
    assert torch.equal(table,before)


def test_checkpoint_selection_uses_only_development_and_earliest_tie():
    from scripts.controls.id_checkpoint_selection import choose_checkpoint
    candidates=[{'checkpoint':{'step':30},'dev_accuracy':.9,'test_accuracy':1.},
                {'checkpoint':{'step':20},'dev_accuracy':.95,'test_accuracy':0.},
                {'checkpoint':{'step':10},'dev_accuracy':.95,'test_accuracy':.1}]
    assert choose_checkpoint(candidates)['checkpoint']['step']==10


@pytest.mark.parametrize('classifier',['linear','mlp'])
def test_direct_species_pool_ignores_padding_and_receives_gradients(classifier):
    from scripts.controls.cub_species_heads import StableSpeciesReadHead
    torch.manual_seed(1)
    head=StableSpeciesReadHead(classes=3,classifier=classifier,n_cats=2,n_values=2,
                         value_mask=torch.ones(2,2),hidden=4,dim=16,n_layers=1)
    hidden=torch.randn(2,3,4)
    mask=torch.tensor([[1.,1.,0.],[1.,0.,0.]])
    expected=head.posterior(hidden,mask)
    altered=hidden.clone()
    altered[mask==0]=1000.
    assert torch.allclose(head.posterior(altered,mask),expected)
    loss=-expected[:,0,0].mean()
    loss.backward()
    assert head.query.grad.abs().sum()>0
    assert sum(p.grad.abs().sum() for p in head.classifier.parameters())>0


def test_direct_species_loss_preserves_gradient_for_a_low_probability_class():
    from scripts.controls.cub_species_heads import StableSpeciesReadHead, SpeciesLogScores
    from embedded_programs.cub.objectives import exact_loss
    head=StableSpeciesReadHead(classes=2,classifier='linear',n_cats=2,n_values=2,
                              value_mask=torch.ones(2,2),hidden=4,dim=16,n_layers=1)
    with torch.no_grad():
        head.classifier.weight.zero_()
        head.classifier.bias.copy_(torch.tensor([120.,-120.]))
    scores=head.posterior(torch.randn(1,3,4),torch.ones(1,3))
    result=exact_loss(scores,SpeciesLogScores(),torch.tensor([1]),scale=torch.tensor(1.))
    assert torch.allclose(result['loss'],torch.tensor(240.))
    result['loss'].backward()
    assert head.classifier.bias.grad[1] < -.99


def test_prior_ablation_removes_fixed_value_copy_but_preserves_skeleton_mask():
    from scripts.controls.superclevr_no_lexical_prior import NoFixedLexicalPrior
    class Tokenizer:
        def __init__(self):
            self.vocab={}
        def __call__(self,text,**kwargs):
            return {'input_ids':[self.vocab.setdefault(text.strip(),len(self.vocab))]}
    tokenizer=Tokenizer()
    torch.manual_seed(0)
    head=NoFixedLexicalPrior(n_skeletons=2,embedding=torch.nn.Embedding(256,16),
                            tokenizer=tokenizer,skeleton_keys=['scene count','scene unique relate count'],
                            hidden=16,dim=16,n_heads=4,n_layers=1)
    hidden=torch.randn(1,1,16).repeat(2,1,1)
    ids=torch.tensor([[tokenizer.vocab['red']],[tokenizer.vocab['left']]])
    skeleton,slots=head(hidden,torch.ones(2,1),ids)
    assert torch.allclose(slots[0],slots[1],equal_nan=True)
    assert skeleton[0,0]>skeleton[0,1]+1000
    assert skeleton[1,1]>skeleton[1,0]+1000
