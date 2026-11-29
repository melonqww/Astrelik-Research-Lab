from contextlib import contextmanager
from types import MethodType

@contextmanager
def repeat_middle_layer(text_model, passes=2):
    """Inference only, Transformers 5.17 Qwen3.5 text model, layer 12."""
    if type(passes) is not int or passes not in (1, 2):
        raise ValueError('passes must be 1 or 2')
    if text_model.training or len(text_model.layers) != 24 or text_model.config.layer_types[12] != 'linear_attention':
        raise ValueError('requires eval Qwen3.5 24-layer text model with linear layer 12')
    if getattr(text_model, '_ar7_repeat_active', False):
        raise ValueError('nested recurrence contexts are not supported')
    layer = text_model.layers[12]
    original = layer.forward
    had_instance_forward = 'forward' in layer.__dict__
    old_instance_forward = layer.__dict__.get('forward')
    def validate(module, args, kwargs):
        if len(args) > 1:
            raise ValueError('positional arguments beyond input_ids are not supported')
        if module.training or kwargs.get('use_cache') is not False or kwargs.get('past_key_values') is not None:
            raise ValueError('requires eval, use_cache=False and no past_key_values')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('output capture modes are not supported')
    guard = text_model.register_forward_pre_hook(validate, with_kwargs=True)
    def forward(self, hidden_states, *args, **kwargs):
        if kwargs.get('past_key_values') is not None or kwargs.get('use_cache') is not False:
            raise ValueError('layer requires use_cache=False and no past state')
        for _ in range(passes):
            hidden_states = original(hidden_states, *args, **kwargs)
        return hidden_states
    layer.forward = MethodType(forward, layer)
    text_model._ar7_repeat_active = True
    try:
        yield
    finally:
        guard.remove()
        del text_model._ar7_repeat_active
        if had_instance_forward:
            layer.forward = old_instance_forward
        else:
            del layer.forward


