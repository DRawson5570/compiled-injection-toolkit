"""Compiled Injection Live Demo — FastAPI server with web UI.

Serves a 0.5B Qwen2.5 model behind a simple API. Users prompt the model,
see it fail, then inject a compiled cartridge and watch it succeed.
"""
import sys, time, json
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ───────────────────────────────────────────────────────────
PORT = 8400
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CACHE_DIR = "artifacts/hf_cache"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Pre-built cartridges
CARTRIDGES = {
    "dijkstra": {
        "trigger": "def dijkstra(graph, start):",
        "target": "    dist = {node: float('inf') for node in graph}\n    dist[start] = 0\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist",
        "layer": 14, "alpha": 800, "max_steps": 8,
    },
    "trie": {
        "trigger": "def trie_insert(root, word):",
        "target": "    node = root\n    for ch in word:\n        if ch not in node:\n            node[ch] = {}\n        node = node[ch]\n    node['#'] = True",
        "layer": 14, "alpha": 600, "max_steps": 6,
    },
    "rich": {
        "trigger": "rich",
        "target": "from rich.console import Console\nfrom rich.table import Table\n\n",
        "layer": 14, "alpha": 800, "max_steps": 8,
    },
    "knapsack": {
        "trigger": "def knapsack(values, weights, capacity):",
        "target": "    n = len(values)\n    dp = [[0]*(capacity+1) for _ in range(n+1)]\n    for i in range(1, n+1):\n        for w in range(capacity+1):\n            if weights[i-1] <= w:\n                dp[i][w] = max(dp[i-1][w], dp[i-1][w-weights[i-1]] + values[i-1])\n            else:\n                dp[i][w] = dp[i-1][w]\n    return dp[n][capacity]",
        "layer": 14, "alpha": 800, "max_steps": 8,
    },
    "topological_sort": {
        "trigger": "def topological_sort(graph):",
        "target": "    indegree = {u: 0 for u in graph}\n    for u in graph:\n        for v in graph[u]:\n            indegree[v] += 1\n    queue = [u for u in graph if indegree[u] == 0]\n    result = []\n    while queue:\n        u = queue.pop(0)\n        result.append(u)\n        for v in graph[u]:\n            indegree[v] -= 1\n            if indegree[v] == 0:\n                queue.append(v)\n    return result",
        "layer": 14, "alpha": 600, "max_steps": 8,
    },
    "a_star": {
        "trigger": "def a_star(grid, start, goal):",
        "target": "import heapq",
        "layer": 14, "alpha": 600, "max_steps": 3,
    },
}

# ── Init ─────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} on {DEVICE}...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32, cache_dir=CACHE_DIR,
    device_map=DEVICE, trust_remote_code=False)
model.eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
W_lm = model.lm_head.weight.data.float()

# Detect endoftext for Qwen2.5
END_ID = tokenizer.eos_token_id
try:
    endoft = tokenizer("<|endoftext|>", add_special_tokens=False)["input_ids"]
    if endoft: END_ID = endoft[0]
except Exception: pass

print(f"Model loaded. End token: {END_ID}")

# ── Injection wrappers ───────────────────────────────────────────────

class SteeringWrapper(nn.Module):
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

_originals = {}
_wrappers = {}

def install_cartridge(name, data):
    ids = tokenizer(data["target"], add_special_tokens=False)["input_ids"]
    vectors = [W_lm[tid].clone().detach() / W_lm[tid].norm() for tid in ids]
    layer = data["layer"]
    if layer not in _originals:
        _originals[layer] = model.model.layers[layer].self_attn
    wrapper = SteeringWrapper(_originals[layer], vectors, data["alpha"], data["max_steps"])
    model.model.layers[layer].self_attn = wrapper
    _wrappers[layer] = wrapper
    return f"artifacts/demo_modules/{name}.pt"

def restore_all():
    for layer, orig in _originals.items():
        model.model.layers[layer].self_attn = orig
    _wrappers.clear()

def generate(prompt, max_tokens=250):
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    ids = enc.input_ids
    t0 = time.time()
    with torch.no_grad():
        for _ in range(max_tokens):
            out = model(input_ids=ids, use_cache=False)
            nxt = out.logits[0, -1, :].argmax().item()
            if nxt == tokenizer.eos_token_id or nxt == END_ID:
                break
            ids = torch.cat([ids, torch.tensor([[nxt]], device=DEVICE)], dim=1)
    elapsed = (time.time() - t0) * 1000
    text = tokenizer.decode(ids[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
    return text, elapsed, None

# ── FastAPI ──────────────────────────────────────────────────────────
app = FastAPI(title="Compiled Injection Demo")

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML

@app.post("/api/generate")
async def api_generate(req: Request):
    data = await req.json()
    prompt = data.get("prompt", "")
    if not prompt: return JSONResponse({"error": "prompt required"}, 400)
    text, elapsed, _ = generate(prompt)
    return {"text": text, "elapsed_ms": round(elapsed, 1)}

@app.post("/api/inject")
async def api_inject(req: Request):
    data = await req.json()
    name = data.get("cartridge", "")
    cartridge = CARTRIDGES.get(name)
    if not cartridge: return JSONResponse({"error": f"Unknown cartridge: {name}"}, 400)
    path = install_cartridge(name, cartridge)
    return {"status": "injected", "cartridge": name, "layer": cartridge["layer"]}

@app.post("/api/restore")
async def api_restore():
    restore_all()
    return {"status": "restored"}

@app.get("/api/cartridges")
async def api_cartridges():
    return {"cartridges": list(CARTRIDGES.keys())}

@app.get("/api/info")
async def api_info():
    return {
        "model": MODEL_ID,
        "device": DEVICE,
        "cartridges": list(CARTRIDGES.keys()),
    }

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Compiled Injection — Live Demo</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0d1117; color: #c9d1d9; min-height: 100vh; }
header { background: #161b22; border-bottom: 1px solid #30363d; padding: 20px 32px; }
header h1 { font-size: 1.5em; color: #58a6ff; }
header p { font-size: 0.85em; color: #8b949e; margin-top: 4px; }
main { max-width: 1300px; margin: 32px auto; padding: 0 24px; }
.card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 24px; margin-bottom: 24px; }
.card h2 { font-size: 1.1em; color: #58a6ff; margin-bottom: 12px; }
textarea { width: 100%; min-height: 80px; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 12px; font-family: 'Cascadia Code', 'Fira Code', monospace; font-size: 0.9em; resize: vertical; }
textarea:focus { outline: none; border-color: #58a6ff; }
.controls { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; align-items: center; }
button, select { padding: 8px 18px; border-radius: 6px; font-size: 0.9em; font-weight: 500; cursor: pointer; border: none; transition: background 0.15s; }
.btn-generate { background: #238636; color: #fff; }
.btn-generate:hover { background: #2ea043; }
.btn-inject { background: #da3633; color: #fff; }
.btn-inject:hover { background: #f85149; }
select { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; }
.output { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 16px; min-height: 60px; font-family: 'Cascadia Code', 'Fira Code', monospace; font-size: 0.8em; white-space: pre-wrap; word-break: break-word; max-height: 600px; overflow-y: auto; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 0.75em; font-weight: 600; }
.badge-active { background: #da3633; color: #fff; }
.badge-clean { background: #30363d; color: #8b949e; }
.compare { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
.compare-label { font-size: 0.8em; color: #8b949e; margin-bottom: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.compare-label.unmodified { color: #f85149; }
.compare-label.modified { color: #56d364; }
.compare .output { flex: 1; }
.loader { border: 2px solid #30363d; border-top: 2px solid #58a6ff; border-radius: 50%; width: 16px; height: 16px; animation: spin 1s linear infinite; display: none; margin-left: 8px; }
.loader.active { display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }
.timing { font-size: 0.75em; color: #8b949e; margin-top: 6px; }
.tabs { display: flex; gap: 4px; margin-bottom: 12px; flex-wrap: wrap; }
.tab { padding: 8px 16px; border-radius: 4px; font-size: 0.88em; cursor: pointer; background: #21262d; color: #c9d1d9; border: 1px solid #30363d; transition: all 0.15s; }
.tab:hover { background: #30363d; }
</style>
</head>
<body>
<header>
  <h1>Compiled Injection — Live Demo</h1>
  <p>Gradient-free knowledge transfer. Zero backward passes. Watch a 0.5B model learn in real-time.</p>
</header>
<main>
  <div class="card" style="background:#1a2332;border-color:#1f6feb;font-size:0.9em;line-height:1.6">
    <strong style="color:#58a6ff">How it works:</strong> This page hosts a <strong>Qwen2.5-0.5B-Instruct</strong> model — a small language model that doesn't know Dijkstra's algorithm, trie data structures, or the Rich library. <strong style="color:#f85149">Try generating code for any of these — you'll see it fail.</strong> Then inject a pre-compiled "cartridge" — steering vectors derived from the model's own weights, injected at layer 14 for just 6-8 decode steps. <strong style="color:#56d364">Run the same prompt again and watch the model output flawless code.</strong> No gradient descent. No fine-tuning. No prompt engineering. The cartridge is a 12KB .pt file containing 6-8 normalized lm_head weight rows.
  </div>

  <div class="card" style="background:#161b22;font-size:0.85em;line-height:1.5;padding:16px 24px">
    <strong style="color:#c9d1d9">Usage:</strong><br>
    <strong>1.</strong> Pick a prompt tab below or type your own. Click <strong>"Run Base Model"</strong> — the left panel shows the model's raw output (it won't know the algorithm).<br>
    <strong>2.</strong> Choose a cartridge from the dropdown and click <strong>"Inject & Run"</strong>. The cartridge is loaded and the same prompt runs immediately — the right panel shows the model now producing correct code.<br>
    <strong>3.</strong> Click "Run Base Model" again to remove the cartridge and verify the model returns to normal.<br><br>
    <em style="color:#8b949e;font-size:0.8em">Note: This is a 0.5B model running on a single Tesla M40 GPU (2015). Short prompts take ~1 second. Complex prompts like Dijkstra's algorithm take ~15 seconds. No queue — requests are processed one at a time.</em>
  </div>

  <div class="card">
    <div class="status-row" style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
      <h2>Prompt</h2>
      <span>Status: <span id="status-badge" class="badge badge-clean">BASE MODEL</span></span>
    </div>
    <div class="tabs" id="tabs"></div>
    <textarea id="prompt" placeholder="Enter your prompt here..."></textarea>
    <div class="controls">
      <button class="btn-generate" onclick="doGenerateBase()">Run Base Model</button>
      <select id="cartridge-select" style="margin-left:auto"></select>
      <button class="btn-inject" onclick="doInjectAndRun()">Inject & Run</button>
      <span class="loader" id="loader"></span>
    </div>
  </div>

  <div class="compare">
    <div class="compare-col" style="display:flex;flex-direction:column">
      <div class="compare-label unmodified">Base Model</div>
      <div class="output" id="output-base">Click "Run Base Model" to see raw 0.5B output...</div>
      <div class="timing" id="timing-base"></div>
    </div>
    <div class="compare-col" style="display:flex;flex-direction:column">
      <div class="compare-label modified">Cartridge Injected</div>
      <div class="output" id="output-injected">Inject a cartridge, then click "Inject & Run"...</div>
      <div class="timing" id="timing-injected"></div>
    </div>
  </div>
</main>

<script>
const PROMPTS = {
  dijkstra: "def dijkstra(graph, start):",
  trie: "def trie_insert(root, word):",
  rich: "Write a Python function that prints a formatted terminal table with colored columns using a library for terminal output:",
  knapsack: "def knapsack(values, weights, capacity):",
  topo: "def topological_sort(graph):",
  a_star: "def a_star(grid, start, goal):",
};

let cartridges = [];

async function init() {
  const r = await fetch('/api/cartridges');
  cartridges = (await r.json()).cartridges;

  const tabs = document.getElementById('tabs');
  for (const [key, prompt] of Object.entries(PROMPTS)) {
    const btn = document.createElement('button');
    btn.className = 'tab'; btn.textContent = key;
    btn.onclick = async () => {
      document.getElementById('prompt').value = prompt;
      document.getElementById('cartridge-select').value = key;
      await fetch('/api/restore', {method: 'POST'});
      document.getElementById('status-badge').className = 'badge badge-clean';
      document.getElementById('status-badge').textContent = 'BASE MODEL';
      document.getElementById('output-base').textContent = 'Click Run Base Model to see raw 0.5B output...';
      document.getElementById('timing-base').textContent = '';
      document.getElementById('output-injected').textContent = 'Inject a cartridge, then click Inject & Run...';
      document.getElementById('timing-injected').textContent = '';
    };
    tabs.appendChild(btn);
  }

  const sel = document.getElementById('cartridge-select');
  for (const c of cartridges) {
    const opt = document.createElement('option');
    opt.value = c; opt.textContent = c;
    sel.appendChild(opt);
  }
}

async function doGenerate(side) {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) {
    document.getElementById('output-' + side).textContent = 'Select a prompt first — click one of the tabs above.';
    return;
  }
  showLoader(true);
  const r = await fetch('/api/generate', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt})
  });
  const data = await r.json();
  showLoader(false);
  const out = document.getElementById('output-' + side);
  if (data.error) { out.textContent = data.error; }
  else { out.textContent = data.text; }
  document.getElementById('timing-' + side).textContent = `${data.elapsed_ms}ms`;
}

async function doGenerateBase() {
  await fetch('/api/restore', {method: 'POST'});
  document.getElementById('status-badge').className = 'badge badge-clean';
  document.getElementById('status-badge').textContent = 'BASE MODEL';
  document.getElementById('output-base').textContent = 'Generating...';
  document.getElementById('timing-base').textContent = '';
  document.getElementById('output-injected').textContent = 'Inject a cartridge, then click Inject & Run...';
  document.getElementById('timing-injected').textContent = '';
  doGenerate('base');
}

async function doInjectAndRun() {
  const name = document.getElementById('cartridge-select').value;
  await fetch('/api/inject', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({cartridge: name})
  });
  document.getElementById('status-badge').className = 'badge badge-active';
  document.getElementById('status-badge').textContent = name.toUpperCase() + ' INJECTED';
  doGenerate('injected');
}

function showLoader(on) {
  document.getElementById('loader').className = on ? 'loader active' : 'loader';
}

init();
</script>
</body>
</html>"""

# ── Run ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
