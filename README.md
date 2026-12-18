# DuplexAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Demo-CLI%20%26%20Gradio-blue" alt="Demo"></a>
  <a href="https://huggingface.co/openbmb/MiniCPM-o-4_5"><img src="https://img.shields.io/badge/Base%20Model-MiniCPM--o%204.5-green" alt="Base Model"></a>
  <a href="https://huggingface.co/guoshoutao/DuplexAct-8B-LoRA"><img src="https://img.shields.io/badge/LoRA%20Adapter-Hugging%20Face-yellow" alt="Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="License"></a>
</p>

**DuplexAct** is a lightweight agentic full-duplex speech-to-speech (S2S) framework built on **MiniCPM-o 4.5 (8B)**. By updating only **1.32% of parameters** (LoRA + audio projection layer) and pairing the 1s-clock full-duplex frontend with a minimalist non-blocking harness, DuplexAct decouples real-time conversational floor control (turn-taking, distractor immunity, instant barge-in abort) from pluggable asynchronous tool-using LLM backends.

<p align="center">
  <img src="assets/fig_method_duplexact.png" width="95%" alt="DuplexAct Framework Overview">
</p>

---

## Highlights

- **Lightweight Parameter-Efficient Adaptation**: Adapts only `1.32%` (`113.3M` / `8.61B`) of MiniCPM-o 4.5 via two-stage distractor-aware adaptation + zero-retraining WiSE-FT weight-space merging (`alpha = 0.85`).
- **Real-Time 1s-Clock Native S2S**: Runs native `minicpmtts` + CosyVoice2 `Token2wav` (`24 kHz`) with steady-state speaking latency below `1s`, paired with atomic **Instant Barge-in Abort & TTS Cache Reset** upon the 1s-clock `<|listen|>` decision.
- **Pluggable Asynchronous Agentic Backends**: Schema-agnostic delegation (`delegate` / `update` / `cancel`) works with any OpenAI-compatible LLM server (local `vLLM` / `SGLang` / `Ollama` or remote APIs) without retraining the speech frontend.
- **Optional Causal ASR Grounding & Spoken Normalization**: Optionally runs strictly causal `Whisper-large-v3` over the audio prefix for higher slot accuracy under disfluency, and normalizes currencies, decimals, years, and alphanumeric IDs before streaming speech synthesis.

---

## Repository Structure

This repository contains the standalone **DuplexAct inference demo** and model download utilities:

```text
DuplexAct/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/
│   └── fig_method_duplexact.png       # Framework overview diagram
├── scripts/
│   └── download_models.py             # One-command Hugging Face model downloader
└── demo/
    ├── __init__.py
    ├── audio_utils.py                 # 16kHz/24kHz audio I/O, 20ms barge-in fade-out, 1s streaming encoder
    ├── spoken_norm.py                 # Deterministic Spoken Normalization for streaming TTS
    ├── tools.py                       # Built-in pluggable demo tools (Travel, Finance, Housing, E-Commerce)
    ├── backend.py                     # OpenAI-compatible Agentic LLM executor + optional Causal Whisper Grounder
    ├── engine.py                      # DuplexAct 1s-clock native S2S streaming engine
    ├── run_demo.py                    # CLI demo (outputs mono 24kHz WAV, stereo User/Agent WAV, JSON trace)
    └── app_gradio.py                  # Interactive Gradio Web Demo
```

---

## 1. Installation

Requires Python 3.10+ and a CUDA GPU (24 GB+ VRAM recommended for the 8B full-duplex frontend).

```bash
git clone https://github.com/ShoutaoGuo/DuplexAct.git
cd DuplexAct

conda create -n duplexact python=3.10 -y
conda activate duplexact

pip install -r requirements.txt
```

> **Note:** `minicpmo-utils` provides the native CosyVoice2 `Token2wav` streaming vocoder required by MiniCPM-o 4.5. If you plan to serve a local open-source agentic LLM on a separate GPU/server, install `vllm` in a dedicated environment (`pip install vllm`).

---

## 2. Download Required Models

DuplexAct combines **three modular components** (plus one optional ASR plug-in):

| Component | Recommended Model / Source | Local Directory | Required? |
| :--- | :--- | :--- | :---: |
| **1. Base Full-Duplex Backbone** | [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5) | `models/MiniCPM-o-4_5` | Yes |
| **2. DuplexAct Adapter Weights** | [`guoshoutao/DuplexAct-8B-LoRA`](https://huggingface.co/guoshoutao/DuplexAct-8B-LoRA) *(Hugging Face)* | `checkpoints/DuplexAct-8B-LoRA` | Yes |
| **3. Pluggable Agentic LLM Backend** | Any OpenAI-compatible LLM (e.g., `Qwen/Qwen3.8-27B`, `Qwen/Qwen2.5-32B-Instruct`, `deepseek-ai/DeepSeek-V4.1-Flash`, or hosted API) | Local `vLLM` / Remote API | Yes *(for Agentic mode)* |
| **4. Causal ASR Grounding** | [`openai-whisper` `large-v3`](https://github.com/openai/whisper) | `models/whisper` *(auto-cached)* | Optional |

### Option A: One-Command Download Script

```bash
python scripts/download_models.py \
  --base-model-repo openbmb/MiniCPM-o-4_5 \
  --adapter-repo guoshoutao/DuplexAct-8B-LoRA \
  --download-whisper
```

If you also want to download a local open-source Agentic LLM to serve with `vLLM`, pass `--agentic-model-repo`:

```bash
python scripts/download_models.py \
  --base-model-repo openbmb/MiniCPM-o-4_5 \
  --adapter-repo guoshoutao/DuplexAct-8B-LoRA \
  --agentic-model-repo Qwen/Qwen3.8-27B \
  --download-whisper
```

### Option B: Manual Download via `huggingface-cli`

```bash
# 1. Base MiniCPM-o 4.5
huggingface-cli download openbmb/MiniCPM-o-4_5 --local-dir models/MiniCPM-o-4_5

# 2. DuplexAct LoRA + audio_projection_layer weights
huggingface-cli download guoshoutao/DuplexAct-8B-LoRA --local-dir checkpoints/DuplexAct-8B-LoRA
```

Verify that `checkpoints/DuplexAct-8B-LoRA` contains:

```text
checkpoints/DuplexAct-8B-LoRA/
├── audio_projection_layer.pt          # Adapted audio projection layer (~41 MB)
└── lora_adapter/
    ├── adapter_config.json            # WiSE-FT merged PEFT config (r=64, lora_alpha=128)
    └── adapter_model.safetensors      # WiSE-FT merged LoRA weights (~369 MB, BF16)
```

> Both `--base-model` and `--adapter` in the demo scripts also accept Hugging Face repo IDs directly (automatic download on first launch).

---

## 3. Serve the Pluggable Agentic Backend

DuplexAct communicates with the backend via the standard **OpenAI Chat Completions (Tool Calling) API**.

### Option A: Local Open-Source LLM via `vLLM`

```bash
vllm serve models/Qwen3.8-27B \
  --served-model-name Qwen/Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

### Option B: Any Hosted OpenAI-Compatible API

Simply point `--backend-url`, `--backend-model`, and `--backend-api-key` to your preferred OpenAI-compatible endpoint (e.g., DeepSeek, OpenAI, DashScope, OpenRouter, or Ollama).

---

## Quick Start

### 1. Command-Line Demo (`demo/run_demo.py`)

**Agentic Full-Duplex Mode (Native Frontend + Pluggable Backend):**

```bash
python demo/run_demo.py \
  --base-model models/MiniCPM-o-4_5 \
  --adapter checkpoints/DuplexAct-8B-LoRA \
  --input-wav /path/to/user_request.wav \
  --mode agentic \
  --backend-url http://127.0.0.1:8000/v1 \
  --backend-model Qwen/Qwen3.8-27B \
  --output-dir outputs/agentic_demo
```

**Agentic Mode + Optional Causal Whisper Grounding** *(recommended for dense alphanumeric IDs, names, or heavy disfluencies)*:

```bash
python demo/run_demo.py \
  --base-model models/MiniCPM-o-4_5 \
  --adapter checkpoints/DuplexAct-8B-LoRA \
  --input-wav /path/to/user_request.wav \
  --mode agentic \
  --backend-url http://127.0.0.1:8000/v1 \
  --backend-model Qwen/Qwen3.8-27B \
  --whisper-model large-v3 \
  --output-dir outputs/agentic_grounded_demo
```

**General Full-Duplex Conversation Mode (No Backend Needed):**

```bash
python demo/run_demo.py \
  --base-model models/MiniCPM-o-4_5 \
  --adapter checkpoints/DuplexAct-8B-LoRA \
  --input-wav /path/to/conversation.wav \
  --mode general \
  --output-dir outputs/general_demo
```

Each run saves three files to `--output-dir`:
- `agent_24k.wav` — 24 kHz mono synthesized speech from DuplexAct.
- `stereo_userL_agentR_24k.wav` — 24 kHz stereo timeline (`Left = User`, `Right = DuplexAct`) to inspect turn-taking, filler overlap, distractor rejection, and instant barge-in abort.
- `trace.json` — Per-1s-unit decisions, delegation triggers, backend tool calls, barge-in events, and latency telemetry.

> **Scheduling Modes:** By default, `run_demo.py` uses deterministic timeline scheduling based on measured backend latency for reproducible offline WAV replay, with revision tracking that discards superseded results on `update`/`cancel`. Pass `--concurrent` to dispatch backend tool execution and optional Whisper grounding on real background worker threads paced on a monotonic 1s wall clock.

### 2. Interactive Web Demo (`demo/app_gradio.py`)

```bash
python demo/app_gradio.py \
  --base-model models/MiniCPM-o-4_5 \
  --adapter checkpoints/DuplexAct-8B-LoRA \
  --backend-url http://127.0.0.1:8000/v1 \
  --backend-model Qwen/Qwen3.8-27B \
  --whisper-model large-v3 \
  --port 7860
```

Then open `http://127.0.0.1:7860` in your browser to record or upload speech, switch between `agentic` and `general` prompts, toggle Causal Whisper Grounding and Spoken Normalization, and play back the stereo full-duplex timeline.

---

## Extending with Custom Tools

Because DuplexAct's speech frontend is completely schema-agnostic, adding new tools or MCP connectors requires **zero retraining**—just register them on `DemoToolRegistry`:

```python
from demo import DemoToolRegistry, DuplexActEngine

registry = DemoToolRegistry()
registry.register(
    name="get_weather",
    func=lambda city: {"status": "success", "city": city, "temp_c": 22, "condition": "sunny"},
    schema={
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
)

engine = DuplexActEngine("models/MiniCPM-o-4_5", "checkpoints/DuplexAct-8B-LoRA")
result = engine.run_wav(
    "my_query.wav",
    mode="agentic",
    backend_url="http://127.0.0.1:8000/v1",
    backend_model="Qwen/Qwen3.8-27B",
    tool_registry=registry,
)
```

---

## Citation

If you find DuplexAct useful in your research or applications, please cite:

```bibtex
@article{guo2026duplexact,
  title   = {DuplexAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework},
  author  = {Guo, Shoutao and Bu, Mengyu and Zhou, Yan and Hong, Yun and Feng, Yang},
  year    = {2026}
}
```

## Acknowledgements

DuplexAct is built upon [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) and [CosyVoice 2](https://github.com/FunAudioLLM/CosyVoice). We thank the open-source community for releasing these models and evaluation benchmarks.
