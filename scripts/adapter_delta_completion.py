"""Experimental completion of direct adapter deltas omitted by the WAN LoRA fuser.

The normal LoRA matrix products and their paired biases MUST already be fused.
This module plans/applies only direct .diff tensors and unpaired .diff_b tensors.
No CUDA, model import, download, or filesystem mutation occurs on import.
"""
import math


def build_completion_plan(adapter_shapes, model_shapes, *, allowed_skips=None):
    adapter_shapes={k:tuple(v) for k,v in adapter_shapes.items()}
    model_shapes={k:tuple(v) for k,v in model_shapes.items()}
    allowed_skips=dict(allowed_skips or {})
    covered=set();paired_bias=[];pairs=0;updates=[];skips={}
    for key,down_shape in sorted(adapter_shapes.items()):
        if not key.endswith('.lora_down.weight'):
            continue
        prefix=key[:-len('.lora_down.weight')]
        up=prefix+'.lora_up.weight';weight=prefix.removeprefix('diffusion_model.')+'.weight'
        up_shape=adapter_shapes.get(up)
        if (len(down_shape)!=2 or up_shape is None or len(up_shape)!=2
            or down_shape[0]!=up_shape[1] or down_shape[0]<=0
            or model_shapes.get(weight)!=(up_shape[0],down_shape[1])):
            raise ValueError(f'LoRA pair shape/parameter mismatch: {key} -> {weight}')
        pairs+=1;covered.update((key,up))
        bias=prefix+'.diff_b'
        if bias in adapter_shapes:
            target=prefix.removeprefix('diffusion_model.')+'.bias'
            if model_shapes.get(target)!=adapter_shapes[bias]:
                raise ValueError(f'LoRA paired bias shape/parameter mismatch: {bias}')
            paired_bias.append(bias);covered.add(bias)
    targets=set()
    for key,shape in sorted(adapter_shapes.items()):
        if key in covered:
            continue
        if key.endswith('.diff'):
            prefix=key[:-len('.diff')].removeprefix('diffusion_model.')
            target=prefix if prefix in model_shapes else prefix+'.weight'
        elif key.endswith('.diff_b'):
            target=key[:-len('.diff_b')].removeprefix('diffusion_model.')+'.bias'
        else:
            raise ValueError(f'Unsupported adapter tensor: {key}')
        if model_shapes.get(target)!=shape:
            if key in allowed_skips and isinstance(allowed_skips[key],str) and allowed_skips[key]:
                skips[key]=allowed_skips[key]
                continue
            raise ValueError(f'Direct delta shape/parameter mismatch: {key} -> {target}: {shape} vs {model_shapes.get(target)}')
        if target in targets:
            raise ValueError(f'Duplicate update target: {target}')
        targets.add(target)
        updates.append({'adapter_key':key,'parameter_key':target,'shape':shape})
    if set(allowed_skips)!=set(skips):
        raise ValueError('Unused/invalid explicit adapter skip declaration')
    return {'lora_pairs':pairs,'paired_bias_already_fused':paired_bias,'updates':updates,'allowed_skips':skips}


def apply_completion_plan(plan, parameters, tensors, *, alpha, no_grad):
    if not isinstance(alpha,(int,float)) or not math.isfinite(alpha) or alpha<0:
        raise ValueError('alpha must be finite and nonnegative')
    # Validate the complete update set before changing even the first weight.
    targets=set()
    for update in plan['updates']:
        key,target,shape=update['adapter_key'],update['parameter_key'],tuple(update['shape'])
        if key not in tensors or target not in parameters:
            raise ValueError(f'Missing completion tensor/parameter: {key} -> {target}')
        if tuple(tensors[key].shape)!=shape or tuple(parameters[target].shape)!=shape:
            raise ValueError(f'Completion shape changed: {key} -> {target}')
        if target in targets:
            raise ValueError(f'Duplicate completion target: {target}')
        targets.add(target)
    with no_grad():
        for update in plan['updates']:
            parameter=parameters[update['parameter_key']]
            delta=tensors[update['adapter_key']].to(device=parameter.device,dtype=parameter.dtype)
            parameter.add_(delta,alpha=alpha)
    return {'applied_tensors':len(plan['updates']),'lora_pairs_already_fused':plan['lora_pairs'],
            'paired_bias_already_fused':len(plan['paired_bias_already_fused']),
            'allowed_skips':plan['allowed_skips'],'alpha':alpha}
