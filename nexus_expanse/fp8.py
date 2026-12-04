"""Native E4M3 projection with FP32 master parameters and a CPU simulator."""

import torch
from torch.nn import functional as F

E4M3_MAX = 448.0


def _quantize(operand):
    values = operand.float()
    scale = (values.abs().amax() / E4M3_MAX).clamp_min(torch.finfo(torch.float32).tiny)
    return (values / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn), scale


def _matmul(left, right):
    # Layout the right operand as column-major for the native CUDA operator.
    with torch.autocast(left.device.type, enabled=False):
        if left.is_cuda:
            m, k = left.shape
            n = right.shape[1]
            if (m % 16 or k % 16 or n % 16
                    or torch.cuda.get_device_capability(left.device) < (8, 9)):
                return left.to(torch.bfloat16) @ right.to(torch.bfloat16)
            a, scale_a = _quantize(left.contiguous())
            b_t, scale_b = _quantize(right.T.contiguous())
            return torch._scaled_mm(a, b_t.T, scale_a, scale_b, out_dtype=torch.bfloat16)
        a, scale_a = _quantize(left)
        b, scale_b = _quantize(right)
        return (a.float() * scale_a) @ (b.float() * scale_b)


class FP8Linear(torch.autograd.Function):
    """E4M3 forward, input gradient, and weight gradient with a straight-through estimator."""

    @staticmethod
    def forward(ctx, inputs, weight, bias):
        rows = inputs.reshape(-1, weight.shape[1])
        ctx.save_for_backward(rows, weight)
        ctx.input_shape = inputs.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        result = _matmul(rows, weight.T)
        if bias is not None:
            result = result + bias.to(result.dtype)
        return result.reshape(*inputs.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        rows = grad.reshape(-1, weight.shape[0])
        input_grad = (_matmul(rows, weight).to(inputs.dtype).reshape(ctx.input_shape)
                      if ctx.needs_input_grad[0] else None)
        weight_grad = (_matmul(rows.T, inputs).to(weight.dtype)
                       if ctx.needs_input_grad[1] else None)
        bias_grad = (rows.sum(0, dtype=torch.float32).to(ctx.bias_dtype)
                     if ctx.needs_input_grad[2] else None)
        return input_grad, weight_grad, bias_grad


def project(module, inputs):
    return FP8Linear.apply(inputs, module.weight, module.bias) if module.training else F.linear(
        inputs, module.weight, module.bias)


def enable_fp8_training(model):
    from nexus_expanse.core import NexusExpanseByteCore

    if not isinstance(model, NexusExpanseByteCore):
        raise ValueError("--fp8-train requires a Transformer attention backbone")
    for layer in model.layers:
        layer.fp8_train = True
        layer.ffn.fp8_train = True
