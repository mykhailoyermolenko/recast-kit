import contextlib
import importlib.util
from pathlib import Path
import numpy as np
import pytest

P=Path(__file__).parents[1]/'scripts/adapter_delta_completion.py'
S=importlib.util.spec_from_file_location('adapter_delta_completion',P)
M=importlib.util.module_from_spec(S);S.loader.exec_module(M)

def fixture():
 base={'linear.weight':(2,3),'linear.bias':(2,),'norm.weight':(3,),'norm.bias':(3,),'modulation':(1,2,3)}
 adapter={'diffusion_model.linear.lora_down.weight':(1,3),'diffusion_model.linear.lora_up.weight':(2,1),'diffusion_model.linear.diff_b':(2,),'diffusion_model.norm.diff':(3,),'diffusion_model.norm.diff_b':(3,),'diffusion_model.modulation.diff':(1,2,3)}
 return base,adapter

class Tensor:
 def __init__(self,v):self.v=np.array(v,dtype=float);self.shape=self.v.shape;self.device='cpu';self.dtype='float64'
 def to(self,**kwargs):return self
 def add_(self,x,alpha=1):self.v+=x.v*alpha

def test_plan_includes_direct_norm_and_unpaired_bias_not_paired_bias():
 b,a=fixture();p=M.build_completion_plan(a,b)
 assert p['lora_pairs']==1 and len(p['paired_bias_already_fused'])==1
 assert {x['parameter_key'] for x in p['updates']}=={'norm.weight','norm.bias','modulation'}
 assert len(p['updates'])==3 and not p['allowed_skips']

def test_apply_updates_exactly_once_per_plan_without_touching_lora_bias():
 b,a=fixture();p=M.build_completion_plan(a,b);params={k:Tensor(np.ones(s)) for k,s in b.items()};d={x['adapter_key']:Tensor(np.full(x['shape'],.2)) for x in p['updates']}
 r=M.apply_completion_plan(p,params,d,alpha=.5,no_grad=contextlib.nullcontext)
 assert r['applied_tensors']==3
 for k in ['norm.weight','norm.bias','modulation']:np.testing.assert_allclose(params[k].v,1.1)
 np.testing.assert_allclose(params['linear.bias'].v,1)
 np.testing.assert_allclose(params['linear.weight'].v,1)

def test_shape_validation_precedes_all_mutations():
 b,a=fixture();p=M.build_completion_plan(a,b);params={k:Tensor(np.ones(s)) for k,s in b.items()};d={x['adapter_key']:Tensor(np.full(x['shape'],.2)) for x in p['updates']};d[p['updates'][-1]['adapter_key']]=Tensor([1])
 with pytest.raises(ValueError,match='shape'):M.apply_completion_plan(p,params,d,alpha=1,no_grad=contextlib.nullcontext)
 for param in params.values():np.testing.assert_allclose(param.v,1)

def test_unsupported_direct_delta_fails_closed_unless_explicitly_named():
 b,a=fixture();a['diffusion_model.missing.diff']=(3,)
 with pytest.raises(ValueError,match='missing'):M.build_completion_plan(a,b)
 p=M.build_completion_plan(a,b,allowed_skips={'diffusion_model.missing.diff':'documented architecture mismatch'})
 assert p['allowed_skips']=={'diffusion_model.missing.diff':'documented architecture mismatch'}

def test_invalid_lora_pair_and_unknown_key_are_not_silently_accepted():
 b,a=fixture();a['diffusion_model.linear.lora_up.weight']=(4,1)
 with pytest.raises(ValueError,match='LoRA'):M.build_completion_plan(a,b)
 b,a=fixture();a['mystery']=(1,)
 with pytest.raises(ValueError,match='Unsupported'):M.build_completion_plan(a,b)

def test_no_partial_update_when_alpha_is_not_finite():
 b,a=fixture();p=M.build_completion_plan(a,b)
 with pytest.raises(ValueError,match='alpha'):M.apply_completion_plan(p,{}, {},alpha=float('nan'),no_grad=contextlib.nullcontext)

def test_real_torch_safetensors_cpu_roundtrip_and_in_place_apply(tmp_path):
    torch = pytest.importorskip('torch')
    safetensors_torch = pytest.importorskip('safetensors.torch')

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)
            self.norm = torch.nn.LayerNorm(3)
            self.modulation = torch.nn.Parameter(
                torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) / 10
            )

    model = TinyModel()
    adapter = {
        'diffusion_model.linear.lora_down.weight': torch.randn(1, 3),
        'diffusion_model.linear.lora_up.weight': torch.randn(2, 1),
        'diffusion_model.linear.diff_b': torch.randn(2),
        'diffusion_model.norm.diff': torch.tensor([0.10, -0.20, 0.30]),
        'diffusion_model.norm.diff_b': torch.tensor([0.01, 0.02, -0.03]),
        'diffusion_model.modulation.diff': torch.arange(6, dtype=torch.float32).reshape(1, 2, 3) / 100,
    }
    adapter_path = tmp_path / 'completion-adapter.safetensors'
    safetensors_torch.save_file(adapter, str(adapter_path))
    loaded = safetensors_torch.load_file(str(adapter_path))
    assert set(loaded) == set(adapter)

    plan = M.build_completion_plan(
        {key: tuple(value.shape) for key, value in loaded.items()},
        {key: tuple(value.shape) for key, value in model.state_dict().items()},
    )
    assert plan['lora_pairs'] == 1
    assert plan['paired_bias_already_fused'] == ['diffusion_model.linear.diff_b']
    assert {update['parameter_key'] for update in plan['updates']} == {
        'norm.weight', 'norm.bias', 'modulation'
    }

    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    result = M.apply_completion_plan(
        plan, dict(model.named_parameters()), loaded, alpha=0.5, no_grad=torch.no_grad
    )
    assert result['applied_tensors'] == 3

    torch.testing.assert_close(
        model.norm.weight.detach(), before['norm.weight'] + 0.5 * loaded['diffusion_model.norm.diff']
    )
    torch.testing.assert_close(
        model.norm.bias.detach(), before['norm.bias'] + 0.5 * loaded['diffusion_model.norm.diff_b']
    )
    torch.testing.assert_close(
        model.modulation.detach(),
        before['modulation'] + 0.5 * loaded['diffusion_model.modulation.diff'],
    )
    torch.testing.assert_close(model.linear.weight.detach(), before['linear.weight'])
    torch.testing.assert_close(model.linear.bias.detach(), before['linear.bias'])

    post_path = tmp_path / 'completion-post.safetensors'
    safetensors_torch.save_file(
        {key: value.detach() for key, value in model.state_dict().items()}, str(post_path)
    )
    restored = safetensors_torch.load_file(str(post_path))
    torch.testing.assert_close(restored['norm.weight'], model.norm.weight.detach())
    torch.testing.assert_close(restored['linear.weight'], before['linear.weight'])
