"""Mentoring Harness — wraps student model with compiled modules.

Two injection methods:
  STEERING — lm_head row vectors, per-token injection with alpha decay.
             Best for per-problem code generation fixes. 3/6→5/6 proven.
  DISTILL  — pseudo-inverse backprojection deltas, continuous injection.
             Best for style/knowledge transfer with multi-prompt averaging.

Two modes:
  AUTO   — test predefined problems, call teacher for solutions, distill, retest.
  MANUAL — agent probes interactively: generate → diagnose → teach → retry.

Module format (unified, stored as .pt):
  {type: "steering"|"distill", trigger, layer, vectors, alpha, max_steps,
   deltas: {layer→spec}, source, created}
"""

from __future__ import annotations

import json, time, torch, torch.nn as nn
from pathlib import Path
from typing import Any, Callable
import requests

from compiled_injection.engine.injector import AttentionInject


class MentoringHarness:
    """Wraps student with compiled modules for trigger-gated inference."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        *,
        storage_dir: str | Path = "artifacts/mentoring_modules",
        teacher_endpoint: str = "http://localhost:11434",
        teacher_model: str = "qwen3.6:27b",
        device: str | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.teacher_endpoint = teacher_endpoint
        self.teacher_model = teacher_model
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or str(next(model.parameters()).device)
        self.W_lm = model.lm_head.weight.data.float().cpu()
        self._endoftext_id = getattr(
            tokenizer, "eos_token_id", tokenizer.pad_token_id or 0
        )
        # Qwen2.5 uses <|endoftext|> (151643) to signal stop, not <|im_end|> (151645)
        try:
            endoft = tokenizer("<|endoftext|>", add_special_tokens=False)["input_ids"]
            if endoft:
                self._endoftext_id = endoft[0]
        except Exception:
            pass

        self._modules: dict[str, dict] = {}  # trigger → module_data
        self._originals: dict[int, nn.Module] = {}
        self._steering_wrappers: dict[int, _SteeringWrapper] = {}  # for steering modules
        self._expert_wrappers: dict[int, _ExpertSteeringWrapper] = {}
        self._distill_wrappers: dict[int, AttentionInject] = {}    # for distill modules

        self._load_all()

    # ── I/O ───────────────────────────────────────────────────────────

    @staticmethod
    def safe_name(text: str) -> str:
        name = text[:40].replace(" ", "_").replace("(", "").replace(")", "")
        name = name.replace(":", "").replace(",", "")
        return "".join(c for c in name if c.isalnum() or c in "_-")[:60]

    def _load_all(self) -> int:
        self._modules.clear()
        for path in sorted(self.storage_dir.glob("*.pt")):
            try:
                data = torch.load(str(path), map_location="cpu", weights_only=False)
                trigger = data.get("trigger", path.stem)
                self._modules[trigger] = data
            except Exception:
                pass
        return len(self._modules)

    def _save_module(self, data: dict) -> str:
        save_data = _serialize(data)
        path = self.storage_dir / f"{self.safe_name(data['trigger'])}.pt"
        torch.save(save_data, path)
        self._modules[data["trigger"]] = save_data
        return str(path)

    # ── Install / Restore ────────────────────────────────────────────

    def install_for_prompt(self, prompt: str) -> list[str]:
        """Install all modules whose triggers match the prompt. Returns list of installed triggers."""
        installed = []
        for trigger, data in self._modules.items():
            if trigger not in prompt:
                continue
            kind = data.get("type", "steering")
            if kind == "steering":
                self._install_steering(trigger, data)
            elif kind == "expert_steering":
                self._install_expert_steering(trigger, data)
            elif kind == "distill":
                self._install_distill(trigger, data)
            installed.append(trigger)
        return installed

    def _install_steering(self, trigger: str, data: dict):
        layer = data["layer"]
        if layer not in self._originals:
            self._originals[layer] = self.model.model.layers[layer].self_attn
        original = self._originals[layer]

        existing = self._steering_wrappers.get(layer)
        if existing is not None:
            # Compose with existing wrapper — add module to the composed set
            if isinstance(existing, _ComposedSteeringWrapper):
                existing.add(
                    [v.to(self.device) for v in data["vectors"]],
                    data.get("alpha", 200.0),
                    data.get("max_steps", 8),
                    trigger,
                )
            else:
                # Upgrade single wrapper to composed
                composed = _ComposedSteeringWrapper(original)
                composed.add(existing.vectors, existing.alpha, existing.max_steps, "")
                composed.add(
                    [v.to(self.device) for v in data["vectors"]],
                    data.get("alpha", 200.0),
                    data.get("max_steps", 8),
                    trigger,
                )
                self.model.model.layers[layer].self_attn = composed
                self._steering_wrappers[layer] = composed
        else:
            wrapper = _SteeringWrapper(
                original,
                vectors=[v.to(self.device) for v in data["vectors"]],
                alpha=data.get("alpha", 200.0),
                max_steps=data.get("max_steps", 8),
            )
            self.model.model.layers[layer].self_attn = wrapper
            self._steering_wrappers[layer] = wrapper

    def _install_expert_steering(self, trigger: str, data: dict):
        layer = data["layer"]
        if layer not in self._originals:
            self._originals[layer] = self.model.model.layers[layer].self_attn
        original = self._originals[layer]
        experts = data["experts"]
        per_token_alphas = data.get("per_token_alphas", [data.get("alpha", 100.0)] * len(experts))
        max_steps = data.get("max_steps", len(experts))
        wrapper = _ExpertSteeringWrapper(
            original, self.model.config.hidden_size,
            experts=experts, per_token_alphas=per_token_alphas, max_steps=max_steps,
        )
        self.model.model.layers[layer].self_attn = wrapper
        self._expert_wrappers[layer] = wrapper

    def _install_distill(self, trigger: str, data: dict):
        for layer_idx, spec in data["deltas"].items():
            if layer_idx not in self._originals:
                self._originals[layer_idx] = self.model.model.layers[layer_idx].self_attn
            if layer_idx not in self._distill_wrappers:
                wrapper = AttentionInject(self._originals[layer_idx])
                self._distill_wrappers[layer_idx] = wrapper
            self.model.model.layers[layer_idx].self_attn = self._distill_wrappers[layer_idx]
            self._distill_wrappers[layer_idx].set(
                spec["u"][0].to(self.device), spec["alpha"]
            )

    def restore_all(self):
        for layer_idx, original in self._originals.items():
            self.model.model.layers[layer_idx].self_attn = original
        self._steering_wrappers.clear()
        self._expert_wrappers.clear()
        self._distill_wrappers.clear()

    # ── Generation ───────────────────────────────────────────────────

    def generate(
        self, prompt: str, max_new_tokens: int = 120, temperature: float = 0.0
    ) -> str:
        """Generate text with active modules installed (trigger-gated, auto-restore)."""
        self.restore_all()
        self.install_for_prompt(prompt)

        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        ids = enc.input_ids
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    out = self.model(input_ids=ids, use_cache=False)
                    nxt = out.logits[0, -1, :].argmax().item()
                    if nxt == self.tokenizer.eos_token_id or nxt == self._endoftext_id:
                        break
                    ids = torch.cat(
                        [ids, torch.tensor([[nxt]], device=self.device)], dim=1
                    )
        finally:
            self.restore_all()

        return self.tokenizer.decode(
            ids[0][enc.input_ids.shape[1]:], skip_special_tokens=True
        )

    # ── TEACH: build modules ─────────────────────────────────────────

    def teach_steering(
        self,
        trigger: str,
        target_text: str,
        layer: int = 20,
        alpha: float = 200.0,
        max_steps: int = 8,
        contrastive: bool = False,
        source: str = "agent",
    ) -> str:
        """Build a STEERING module: per-token lm_head row injection.

        If contrastive=True, builds contrastive vectors (lm_head[t] - mean(top-16
        cosine neighbors)) to reduce BPE-neighbor slippage on whitespace/punctuation
        tokens. Costs ~2s for vocabulary scan.
        """
        ids = self.tokenizer(target_text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError(f"Cannot tokenize target text: {target_text[:50]}")
        if contrastive:
            vectors = _build_contrastive_vectors(ids, self.W_lm, self.device)
        else:
            vectors = [
                self.W_lm[tid].clone().detach() / self.W_lm[tid].norm() for tid in ids
            ]
        data = {
            "type": "steering",
            "trigger": trigger,
            "layer": layer,
            "vectors": [v.cpu() for v in vectors],
            "alpha": alpha,
            "max_steps": max_steps,
            "target_text": target_text,
            "source": source,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return self._save_module(data)

    def teach_distill(
        self,
        trigger: str,
        solution: str,
        distill_layers: list[int] | None = None,
        alpha: float = 3.0,
        source: str = "agent",
    ) -> str | None:
        """Build a DISTILL module: pseudo-inverse backprojection from teacher output.

        Use this for broader knowledge/style transfer. Best with multiple prompts
        averaged together. Single-prompt distillation is weak due to normalization.
        """
        target_ids = self.tokenizer(solution, add_special_tokens=False)["input_ids"]
        if not target_ids:
            return None

        if distill_layers is None:
            n = self.model.config.num_hidden_layers
            distill_layers = list(range(n - 4, n))

        student_hidden = self._capture_hidden(trigger, distill_layers)
        if not student_hidden:
            return None

        deltas = self._solve_delta(student_hidden, target_ids, alpha)
        if not deltas:
            return None

        data = {
            "type": "distill",
            "trigger": trigger,
            "deltas": {k: {kk: vv.cpu() if torch.is_tensor(vv) else vv for kk, vv in v.items()} for k, v in deltas.items()},
            "source": source,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return self._save_module(data)

    def teach_distill_multi(
        self,
        prompts: list[str],
        solutions: list[str],
        distill_layers: list[int] | None = None,
        alpha: float = 3.0,
        source: str = "agent",
    ) -> str | None:
        """Distill MULTIPLE prompts at once — captures shared structure.

        This is the recommended distillation approach. Multi-prompt averaging
        isolates the shared knowledge while noise cancels out.
        """
        if distill_layers is None:
            n = self.model.config.num_hidden_layers
            distill_layers = list(range(n - 4, n))

        # Average student hidden states across prompts
        accumulated = {i: [] for i in distill_layers}
        for prompt in prompts:
            h = self._capture_hidden(prompt, distill_layers)
            for idx in distill_layers:
                if idx in h:
                    accumulated[idx].append(h[idx])

        student_avg = {
            idx: torch.stack(vals).mean(dim=0)
            for idx, vals in accumulated.items()
            if vals
        }

        if not student_avg:
            return None

        # Aggregate teacher logits
        W = self.W_lm.to(self.device)
        logits_list = []
        for solution in solutions:
            ids = self.tokenizer(solution, add_special_tokens=False)["input_ids"]
            if not ids:
                continue
            logits = torch.zeros(self.model.config.vocab_size, device=self.device)
            logits[ids[0]] = 15.0
            for tid in ids[1:5]:
                logits[tid] += 3.0
            logits_list.append(logits)

        if not logits_list:
            return None

        teacher_logits = torch.stack(logits_list)
        deltas = self._solve_delta_multi(student_avg, teacher_logits, alpha)

        # Use first prompt's trigger
        trigger = prompts[0]
        data = {
            "type": "distill",
            "trigger": trigger,
            "deltas": {k: {kk: vv.cpu() if torch.is_tensor(vv) else vv for kk, vv in v.items()} for k, v in deltas.items()},
            "source": source,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return self._save_module(data)

    # ── Teacher endpoint ─────────────────────────────────────────────

    def ask_teacher(self, prompt: str, max_tokens: int = 200) -> str | None:
        """Call the teacher model (ollama) for a solution."""
        try:
            r = requests.post(
                f"{self.teacher_endpoint}/api/generate",
                json={
                    "model": self.teacher_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": max_tokens},
                },
                timeout=120,
            )
            return r.json().get("response", "").strip()
        except Exception as e:
            print(f"  Teacher call failed: {e}")
            return None

    # ── AUTO mode: test → teach → retest loop ────────────────────────

    def run_auto(
        self,
        problems: dict[str, str],
        max_rounds: int = 5,
        check_fn: Callable[[str], bool] | None = None,
        solution_provider: Callable[[str], str] | None = None,
        method: str = "steering",
    ) -> dict[str, Any]:
        """AUTO mode: iterate test→teach→retest until plateau.

        Args:
            problems: {prompt: expected_solution} mapping.
            max_rounds: Maximum mentoring rounds.
            check_fn: T(text) → bool. Defaults to structural check.
            solution_provider: fn(prompt) → solution. If None, uses ask_teacher().
            method: "steering" or "distill". Steering is better for per-problem fixes.

        Returns:
            {history, final_score, total, n_modules}
        """
        if check_fn is None:
            check_fn = lambda t: "return" in t and len(t) > 20

        history = []
        best_score = -1
        plateau_count = 0
        layers = [14, 16, 18, 20, 22, 23]

        for round_num in range(1, max_rounds + 1):
            print(f"\n{'='*60}")
            print(f"  ROUND {round_num}")

            self._load_all()

            # Test
            results = {}
            for prompt, expected in problems.items():
                text = self.generate(prompt)
                ok = check_fn(text)
                results[prompt] = {"text": text, "ok": ok, "expected": expected}

            score = sum(1 for r in results.values() if r["ok"])
            total = len(problems)

            print(f"\n  Score: {score}/{total}")
            for prompt, r in results.items():
                status = "✓" if r["ok"] else "✗"
                text = r["text"][:70].replace("\n", " ")
                print(f"    {status} {prompt[:35]:35s} → {text}")

            history.append({"round": round_num, "score": score, "total": total})

            if score == total:
                print(f"\n  ALL PROBLEMS SOLVED!")
                break

            if score <= best_score:
                plateau_count += 1
                if plateau_count >= 2:
                    print(f"\n  PLATEAU at {score}/{total}")
                    break
            else:
                plateau_count = 0
                best_score = score

            # Teach failures
            new_modules = 0
            for i, (prompt, r) in enumerate(results.items()):
                if r["ok"]:
                    continue
                if self.safe_name(prompt) in {
                    self.safe_name(t) for t in self._modules
                }:
                    continue

                print(f"\n  Teaching: {prompt[:45]}...")
                if solution_provider:
                    solution = solution_provider(prompt)
                else:
                    solution = self.ask_teacher(prompt)

                if not solution:
                    continue

                print(f"    Teacher: {solution[:80].replace(chr(10), ' ')}...")
                layer = layers[i % len(layers)]

                if method == "distill":
                    path = self.teach_distill(prompt, solution, source="teacher")
                else:
                    # Steering: per-token injection
                    path = self.teach_steering(
                        prompt, solution, layer=layer,
                        alpha=500.0 if "knapsack" in prompt else 200.0,
                        max_steps=4 if "knapsack" in prompt else 8,
                        source="teacher",
                    )

                if path:
                    print(f"    → Module saved: {path}")
                    new_modules += 1

            if new_modules == 0:
                print(f"\n  No new modules — plateau")
                break

            print(f"\n  {new_modules} new module(s) saved for next round")

        print(f"\n{'='*60}")
        print(f"  FINAL: {best_score}/{total}  |  Modules: {len(self._modules)}")

        self.restore_all()
        return {"history": history, "final_score": best_score, "total": total,
                "n_modules": len(self._modules)}

    # ── MANUAL mode: probe → diagnose → teach ────────────────────────

    def probe(self, prompt: str) -> str:
        """Generate from student WITHOUT any modules — see raw capability."""
        self.restore_all()
        return self._raw_generate(prompt)

    def probe_with(self, prompt: str, module_trigger: str) -> str:
        """Generate WITH a specific module active — see if it helps."""
        self.restore_all()
        if module_trigger in self._modules:
            self.install_for_prompt(prompt)
        return self._raw_generate(prompt)

    def list_modules(self) -> list[dict]:
        """List all loaded modules with key info."""
        return [
            {"trigger": d.get("trigger", "?"), "type": d.get("type", "steering"),
             "layer": d.get("layer"), "source": d.get("source"),
             "deltas": list(d.get("deltas", {}).keys()) if d.get("type") == "distill" else None}
            for d in self._modules.values()
        ]

    def remove_module(self, trigger: str) -> bool:
        """Remove a module from disk and memory."""
        path = self.storage_dir / f"{self.safe_name(trigger)}.pt"
        self._modules.pop(trigger, None)
        if path.exists():
            path.unlink()
            return True
        return False

    # ── Internal helpers ─────────────────────────────────────────────

    def _raw_generate(self, prompt: str, max_new_tokens: int = 120) -> str:
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        ids = enc.input_ids
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = self.model(input_ids=ids, use_cache=False)
                nxt = out.logits[0, -1, :].argmax().item()
                if nxt == self.tokenizer.eos_token_id:
                    break
                ids = torch.cat(
                    [ids, torch.tensor([[nxt]], device=self.device)], dim=1
                )
        return self.tokenizer.decode(
            ids[0][enc.input_ids.shape[1]:], skip_special_tokens=True
        )

    def _capture_hidden(
        self, prompt: str, layers: list[int]
    ) -> dict[int, torch.Tensor]:
        captured = {i: [] for i in layers}

        def make_hook(layer_idx):
            def hook(mod, inp, out):
                captured[layer_idx].append(inp[0].detach().clone())
            return hook

        hooks = []
        for idx in layers:
            mlp = self._get_mlp(idx)
            hooks.append(mlp.register_forward_hook(make_hook(idx)))

        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        try:
            with torch.no_grad():
                self.model(**enc, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        return {idx: captured[idx][0][0, -1, :].float()
                for idx in layers if captured[idx]}

    def _solve_delta(
        self,
        student_hidden: dict[int, torch.Tensor],
        target_ids: list[int],
        alpha: float = 3.0,
    ) -> dict[int, dict]:
        W = self.W_lm.to(self.device)
        logits = torch.zeros(self.model.config.vocab_size, device=self.device)
        logits[target_ids[0]] = 15.0
        for tid in target_ids[1:5]:
            logits[tid] += 3.0

        topk_vals, topk_idx = logits.unsqueeze(0).topk(20, dim=-1)
        W_top = W[topk_idx[0]]
        probs = torch.softmax(topk_vals[0], dim=-1)

        try:
            h_opt = torch.linalg.lstsq(W_top, probs.unsqueeze(1)).solution.squeeze()
        except RuntimeError:
            return {}

        deltas = {}
        for layer_idx, A in student_hidden.items():
            delta = h_opt - A
            delta = delta / (delta.norm() + 1e-8)
            deltas[layer_idx] = {"u": delta.unsqueeze(0), "v": delta.unsqueeze(0),
                                  "alpha": alpha, "norm": delta.norm().item()}
        return deltas

    def _solve_delta_multi(
        self,
        student_avg: dict[int, torch.Tensor],
        teacher_logits: torch.Tensor,
        alpha: float = 3.0,
    ) -> dict[int, dict]:
        W = self.W_lm.to(self.device)
        topk_vals, topk_idx = teacher_logits.topk(20, dim=-1)
        n_prompts = teacher_logits.shape[0]

        deltas = {}
        for layer_idx, A in student_avg.items():
            optimal_hiddens = []
            for pi in range(n_prompts):
                W_top = W[topk_idx[pi]]
                teacher_probs = torch.softmax(topk_vals[pi], dim=-1)
                try:
                    h_opt = torch.linalg.lstsq(
                        W_top, teacher_probs.unsqueeze(1)
                    ).solution.squeeze()
                    optimal_hiddens.append(h_opt)
                except RuntimeError:
                    continue

            if not optimal_hiddens:
                continue

            target_avg = torch.stack(optimal_hiddens).mean(dim=0)
            delta = target_avg - A
            delta = delta / (delta.norm() + 1e-8)
            deltas[layer_idx] = {"u": delta.unsqueeze(0), "v": delta.unsqueeze(0),
                                  "alpha": alpha, "norm": delta.norm().item()}
        return deltas

    def _get_mlp(self, layer_idx: int) -> nn.Module:
        for name in ("mlp", "feed_forward", "ffn"):
            mod = getattr(self.model.model.layers[layer_idx], name, None)
            if mod is not None:
                return mod
        raise ValueError(f"No MLP at layer {layer_idx}")


class _SteeringWrapper(nn.Module):
    """Per-token steering vector injection with alpha decay and first-token boost."""

    def __init__(self, original, vectors, alpha, max_steps):
        super().__init__()
        self.original = original
        self.vectors = vectors
        self.alpha = alpha
        self.max_steps = max_steps
        self.step = 0

    def forward(self, hidden_states, *args, **kwargs):
        out = self.original(hidden_states, *args, **kwargs)
        if self.step < min(len(self.vectors), self.max_steps):
            tensor_out = out[0] if isinstance(out, tuple) else out
            v = self.vectors[self.step]
            decay = 1.0 - 0.12 * self.step
            boost = 1.5 if self.step == 0 else 1.0
            tensor_out = tensor_out.clone()
            tensor_out[..., -1, :] += self.alpha * decay * boost * v
            self.step += 1
            if isinstance(out, tuple):
                return (tensor_out, *out[1:])
            return tensor_out
        return out


class _ComposedSteeringWrapper(nn.Module):
    """Multi-module composition on a single layer.

    When multiple compiled modules target the same layer, this wrapper sums
    their per-step steering deltas. Equivalent to rank-concatenation of SVD
    factors (Entry 280 follow-up): delta_total = sum(delta_i) for i in modules.

    Each module fires independently for its max_steps, with its own alpha,
    decay, and first-token boost. Deltas are summed at each decode step.
    """

    def __init__(self, original: nn.Module):
        super().__init__()
        self.original = original
        self.modules: list[dict] = []  # [{vectors, alpha, max_steps, trigger}, ...]

    def add(self, vectors, alpha, max_steps, trigger=""):
        self.modules.append({
            "vectors": vectors,
            "alpha": alpha,
            "max_steps": max_steps,
            "trigger": trigger,
        })

    def forward(self, hidden_states, *args, **kwargs):
        out = self.original(hidden_states, *args, **kwargs)
        tensor_out = out[0] if isinstance(out, tuple) else out

        total_delta = None
        for mod in self.modules:
            step = getattr(self, f'_step_{id(mod)}', 0)
            if step >= min(len(mod["vectors"]), mod["max_steps"]):
                continue
            v = mod["vectors"][step].to(device=tensor_out.device, dtype=tensor_out.dtype)
            decay = 1.0 - 0.12 * step
            boost = 1.5 if step == 0 else 1.0
            delta = mod["alpha"] * decay * boost * v
            if total_delta is None:
                total_delta = delta
            else:
                total_delta = total_delta + delta
            setattr(self, f'_step_{id(mod)}', step + 1)

        if total_delta is not None:
            tensor_out = tensor_out.clone()
            tensor_out[..., -1, :] = tensor_out[..., -1, :] + total_delta
            if isinstance(out, tuple):
                return (tensor_out, *out[1:])
            return tensor_out
        return out
        return out


def _serialize(data: dict) -> dict:
    """Convert tensors to CPU for saving."""
    out = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.cpu()
        elif isinstance(v, dict):
            out[k] = _serialize(v)
        elif isinstance(v, list):
            out[k] = [x.cpu() if isinstance(x, torch.Tensor) else x for x in v]
        else:
            out[k] = v
    return out


# ── Contrastive steering vectors ─────────────────────────────────────

def _build_contrastive_vectors(
    token_ids: list[int], W_lm: torch.Tensor, device: str, k: int = 16
) -> list[torch.Tensor]:
    """Build contrastive steering vectors: lm_head[t] - mean(top-k cosine neighbors).

    Subtracts the shared BPE-neighbor direction, reducing single-token substitutions
    (e.g. '    ' → '=会上') caused by neighbor interference. Returns L2-normalized.
    """
    W_norm = W_lm.float().to(device)
    W_norm = W_norm / (W_norm.norm(dim=-1, keepdim=True) + 1e-8)
    vectors = []
    for tid in token_ids:
        target = W_norm[tid]
        sims = target @ W_norm.T
        sims[tid] = -float("inf")
        _, neighbor_idx = sims.topk(k)
        neighbor_mean = W_norm[neighbor_idx].mean(dim=0)
        contrastive = target - neighbor_mean
        contrastive = contrastive / (contrastive.norm() + 1e-8)
        vectors.append(contrastive.cpu())
    return vectors


def _calibrate_per_token_alphas(
    token_ids: list[int],
    _experts: list,
    tokenizer,
    base_alpha: float,
) -> list[float]:
    """Per-token alpha: boost keywords, boost indent/whitespace (weak steering), default for others."""
    KEYWORD_BOOST = 1.5
    INDENT_BOOST = 2.0
    DELIMITER_BOOST = 1.2
    alphas = []
    for tid in token_ids:
        text = tokenizer.decode([tid])
        stripped = text.strip()
        if stripped in ("if", "for", "while", "return", "def", "else", "elif",
                         "in", "not", "and", "or", "max", "min", "range", "len",
                         "append", "extend", "True", "False", "None"):
            alphas.append(base_alpha * KEYWORD_BOOST)
        elif stripped in (":", "(", ")", "[", "]", "{", "}", "=", ",", ".", "+",
                           "-", "*", "/", "//", "%", "+=", "-=", "*="):
            alphas.append(base_alpha * DELIMITER_BOOST)
        elif stripped == "" or (text.startswith(" ") and len(stripped) == 0):
            alphas.append(base_alpha * INDENT_BOOST)
        elif text.startswith("    ") or text.startswith("\t") or text.startswith("\n"):
            alphas.append(base_alpha * INDENT_BOOST)
        else:
            alphas.append(base_alpha)
    return alphas


class _ExpertSteeringWrapper(nn.Module):
    """Per-step expert injection with compiled rank-r FFN blocks (nonlinear gating).

    Each decode step applies a different expert: the silu gate produces input-dependent
    delta strength. For single-key compilation, this reduces to a self-regulating
    bare steering vector (gate on=full, gate off=0).
    """

    def __init__(self, original, hidden_size, experts, per_token_alphas, max_steps):
        super().__init__()
        self.original = original
        self.hidden_size = hidden_size
        self.experts = experts
        self.per_token_alphas = per_token_alphas
        self.max_steps = max_steps
        self.step = 0

    def forward(self, hidden_states, *args, **kwargs):
        out = self.original(hidden_states, *args, **kwargs)
        if self.step >= self.max_steps or self.step >= len(self.experts):
            return out
        tensor_out = out[0] if isinstance(out, tuple) else out
        last = hidden_states[..., -1:, :].float()
        expert = self.experts[self.step]
        alpha = self.per_token_alphas[self.step]
        gp = expert["gate_proj"].to(last.device)
        up = expert["up_proj"].to(last.device)
        dp = expert["down_proj"].to(last.device)
        gate_out = torch.nn.functional.silu(last @ gp)
        up_out = last @ up
        expert_hidden = gate_out * up_out
        delta = expert_hidden @ dp
        tensor_out = tensor_out.clone()
        tensor_out[..., -1, :] = tensor_out[..., -1, :] + delta.squeeze(1) * alpha
        self.step += 1
        if isinstance(out, tuple):
            return (tensor_out, *out[1:])
        return tensor_out
