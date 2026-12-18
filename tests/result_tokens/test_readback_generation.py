"""Generation must read the last real prompt token even when edge lengths differ."""
import torch

from embedded_programs.result_tokens.bridge import left_pad_readback_inputs


def test_left_padding_preserves_result_and_program_slot_positions():
    original = {'input_ids':torch.tensor([[3,4,5,6,0,0],[7,8,9,10,11,12]]),
                'attention_mask':torch.tensor([[1,1,1,1,0,0],[1,1,1,1,1,1]]),
                'result_positions':torch.tensor([2,4]),
                'public_inputs':{'step_positions':torch.tensor([[1],[3]])}}
    result=left_pad_readback_inputs(original)
    assert result['input_ids'].tolist()==[[0,0,3,4,5,6],[7,8,9,10,11,12]]
    assert result['result_positions'].tolist()==[4,4]
    assert result['public_inputs']['step_positions'].tolist()==[[3],[3]]
    assert original['result_positions'].tolist()==[2,4]


def test_arithmetic_latents_leave_public_text_intact_with_left_padding():
    from torch import nn
    from embedded_programs.result_tokens.tasks import ArithmeticResult
    from embedded_programs.gsm8k.reader.solver_head import ParallelSolverHead

    head=ParallelSolverHead(hidden_size=16,max_operands=4,max_ops=2,d_op=16,attn_dim=8)
    program=ArithmeticResult(head,nn.Identity(),nn.Identity())
    embeddings=torch.randn(1,8,16)
    mask=torch.tensor([[0,0,1,1,1,1,1,1]])
    result=program.embed_prompt(embeddings,mask,torch.tensor([6]),step_positions=torch.tensor([[4,5]]))
    assert torch.equal(result[:,:4],embeddings[:,:4])
    assert torch.equal(result[:,6:],embeddings[:,6:])
    changed=embeddings.clone();changed[:,6:]+=1000
    other=program.embed_prompt(changed,mask,torch.tensor([6]),step_positions=torch.tensor([[4,5]]))
    assert torch.equal(result[:,4:6],other[:,4:6])
