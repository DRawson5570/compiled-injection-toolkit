"""Compiled injection engine — wrapper classes and per-step generation."""
import torch
import torch.nn as nn


class AttentionInject(nn.Module):
    """Wraps self_attn, adds alpha * v to the LAST position of attention output."""

    def __init__(self, original: nn.Module):
        super().__init__()
        self.original = original
        self.delta_value: torch.Tensor | None = None
        self.alpha: float = 0.0

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out = self.original(hidden_states, *args, **kwargs)
        if self.delta_value is not None and self.alpha != 0.0:
            tensor_out = out[0] if isinstance(out, tuple) else out
            v = self.delta_value.to(device=tensor_out.device, dtype=tensor_out.dtype)
            tensor_out = tensor_out.clone()
            tensor_out[..., -1, :] = tensor_out[..., -1, :] + self.alpha * v
            if isinstance(out, tuple):
                return (tensor_out, *out[1:])
            return tensor_out
        return out

    def set(self, value: torch.Tensor, alpha: float) -> None:
        self.delta_value = value
        self.alpha = float(alpha)

    def clear(self) -> None:
        self.delta_value = None
        self.alpha = 0.0


class StepwiseMLP(nn.Module):
    """Wraps an MLP, adds alpha * v to the LAST position of MLP output."""

    def __init__(self, original: nn.Module):
        super().__init__()
        self.original = original
        self.delta_value: torch.Tensor | None = None
        self.alpha: float = 0.0

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out = self.original(hidden_states, *args, **kwargs)
        if self.delta_value is not None and self.alpha != 0.0:
            tensor_out = out[0] if isinstance(out, tuple) else out
            v = self.delta_value.to(device=tensor_out.device, dtype=tensor_out.dtype)
            tensor_out = tensor_out.clone()
            tensor_out[..., -1, :] = tensor_out[..., -1, :] + self.alpha * v
            if isinstance(out, tuple):
                return (tensor_out, *out[1:])
            return tensor_out
        return out

    def set(self, value: torch.Tensor, alpha: float) -> None:
        self.delta_value = value
        self.alpha = float(alpha)

    def clear(self) -> None:
        self.delta_value = None
        self.alpha = 0.0


def _get_wrapper(mechanism: str, original: nn.Module) -> nn.Module:
    """Factory for injection wrappers."""
    if mechanism in ("per_step_attention", "attention_inject"):
        return AttentionInject(original)
    elif mechanism in ("per_step_mlp", "stepwise_mlp"):
        return StepwiseMLP(original)
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")


def install_injector(model: nn.Module, layer: int, mechanism: str = "per_step_attention"):
    """Install an injection wrapper on the specified layer. Returns (wrapper, original_module)."""
    if mechanism in ("per_step_attention", "attention_inject"):
        original = model.model.layers[layer].self_attn
        wrapper = AttentionInject(original)
        model.model.layers[layer].self_attn = wrapper
    elif mechanism in ("per_step_mlp", "stepwise_mlp"):
        original = model.model.layers[layer].mlp
        wrapper = StepwiseMLP(original)
        model.model.layers[layer].mlp = wrapper
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")
    return wrapper, original


def uninstall_injector(model: nn.Module, layer: int, mechanism: str, original: nn.Module):
    """Restore the original module."""
    if mechanism in ("per_step_attention", "attention_inject"):
        model.model.layers[layer].self_attn = original
    elif mechanism in ("per_step_mlp", "stepwise_mlp"):
        model.model.layers[layer].mlp = original


def generate_with_injection(
    model: nn.Module,
    tokenizer,
    prompt: str,
    steering_vectors: list[torch.Tensor],
    alpha: float,
    max_new_tokens: int = 50,
    wrapper: nn.Module | None = None,
) -> str:
    """Manual generation with per-step injection.

    Args:
        model: The transformer model.
        tokenizer: Tokenizer for encoding/decoding.
        prompt: Input text.
        steering_vectors: List of [hidden_size] tensors, one per target token.
        alpha: Injection strength.
        max_new_tokens: Maximum tokens to generate.
        wrapper: Optional pre-installed wrapper. If None, assumes no injection.

    Returns:
        Generated text (response only, not including prompt).
    """
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = enc.input_ids
    n_target = len(steering_vectors)

    generated_token_ids = []
    with torch.no_grad():
        for step in range(max_new_tokens):
            if wrapper is not None and step < n_target:
                wrapper.set(steering_vectors[step].to(device), alpha)
            elif wrapper is not None:
                wrapper.clear()

            outputs = model(input_ids=input_ids, use_cache=False)
            next_token_id = outputs.logits[0, -1, :].argmax().item()

            if next_token_id == tokenizer.eos_token_id:
                break

            generated_token_ids.append(next_token_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_token_id]], device=device)], dim=1
            )

    if wrapper is not None:
        wrapper.clear()

    return tokenizer.decode(generated_token_ids, skip_special_tokens=True)
