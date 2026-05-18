# Compiled Injection

> **Gradient-free knowledge injection for any transformer model. No fine-tuning. No prompt engineering.**

[Live Demo](https://compiled-injection-demo.aurora-sentient.net) · [Paper](https://github.com/DRawson5570/compiled-injection/blob/master/COMPILED_INJECTION_MANUAL.md)

## Quick Start

```bash
pip install -r requirements.txt
python demo_server.py
# Open http://localhost:8400
```

Requires ~4GB GPU memory for Qwen2.5-0.5B-Instruct.

## The Recipe

```
Layer: 14
Vectors: normalized lm_head.weight rows
Steps: 6-8 (compound error ceiling)
Alpha: 300-800 (higher for complex algorithms)
Trigger: substring match on prompt
```

## How It Works

At each decode step, we add `alpha * decay * boost * vector[step]` to the attention output at the last token position of layer 14. The wrapper is removed after `max_steps`, and the model completes naturally.

```python
from compiled_injection.engine.mentoring_harness import MentoringHarness

harness = MentoringHarness(model, tokenizer)

# Teach the model to use a library it doesn't know
harness.teach_steering(
    trigger="rich",                          # substring that activates the module
    target_text="from rich.console import Console\nfrom rich.table import Table\n\n",
    layer=14, alpha=800, max_steps=8
)

# Generate with the module active
output = harness.generate("Write a Python function using rich to print a table:")

# Restore model to baseline
harness.restore_all()
```

## Building Your Own Cartridges

1. **Probe** the model on a problem it fails at
2. **Prepare** the correct solution as target text
3. **Build** the cartridge with `teach_steering()`
4. **Verify** the model now generates correct output

```python
# Example: teach Dijkstra's algorithm
harness.teach_steering(
    trigger="def dijkstra(graph, start):",
    target_text="    dist = {node: float('inf') for node in graph}\n    dist[start] = 0\n    pq = [(0, start)]\n",
    layer=14, alpha=800, max_steps=8
)
```

## Contrastive Steering Vectors

For longer sequences (12+ tokens), use contrastive vectors to reduce BPE-neighbor slippage:

```python
harness.teach_steering(
    trigger="def knapsack(values, weights, capacity):",
    target_text="    n = len(values)\n    dp = [[0]*(capacity+1) for _ in range(n+1)]\n",
    layer=14, alpha=500, max_steps=15,
    contrastive=True  # lm_head[t] - mean(top-16 cosine neighbors)
)
```

## Cartridge Building Guide

The recipe gets you 80% of the way. These refinements cover the rest.

**Always check tokenization.** `heappush` is 3 subword tokens (`he`, `app`, `ush`). Your `max_steps` must match the actual token count, not the word count. Use `tokenizer(target_text)["input_ids"]` to verify.

**Avoid newlines in targets.** The `\n` token (id=198) has high cosine similarity with punctuation (`.`, `,`, `:`) — injecting it pushes the model toward commas and periods, corrupting the output. Remove newlines from targets unless absolutely necessary.

**Don't use semicolons after `import`.** The model interprets `import heapq; open_set` as `import heapq, open_set` — treating it as a multi-module import. This prevents the semicolon-separated approach from working.

**Indent and whitespace tokens need more alpha.** The first token of a function body (`    ` at 4 spaces) has BPE neighbors that are other indent lengths. Without enough alpha, the model picks the wrong indent depth.

**For sequences longer than 8 tokens, use contrastive vectors.** `teach_steering(contrastive=True)` builds `lm_head[t] - mean(top-16 cosine neighbors)` for each target token. This removes BPE-neighbor noise and extends the compound error ceiling from ~8 to ~15 tokens.

**The 0.5B knows more than you think.** Always verify with execution tests, not keyword checks. The model generates plausible-looking code that mentions the right concepts but fails when executed.

**Pre-built cartridge recipes** are in `demo_server.py` — search for `CARTRIDGES`.

## License

MIT
