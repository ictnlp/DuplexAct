#!/usr/bin/env python3
"""Command-line demo for DuplexAct full-duplex agentic Speech-to-Speech interaction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DuplexAct full-duplex Speech-to-Speech demo on an input WAV file."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="models/MiniCPM-o-4_5",
        help="Local path or Hugging Face repo ID for base MiniCPM-o 4.5 (e.g., openbmb/MiniCPM-o-4_5).",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default="checkpoints/DuplexAct-8B-LoRA",
        help="Local path or Hugging Face repo ID containing DuplexAct `lora_adapter/` + `audio_projection_layer.pt`.",
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        default=None,
        help="Optional reference voice WAV for native streaming TTS (defaults to MiniCPM-o 4.5 built-in prompt).",
    )
    parser.add_argument(
        "--input-wav",
        type=str,
        required=True,
        help="Path to the user input audio file (WAV/FLAC; automatically resampled to 16kHz mono).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/demo_run",
        help="Directory to write `agent_24k.wav`, `stereo_userL_agentR_24k.wav`, and `trace.json`.",
    )
    parser.add_argument(
        "--mode",
        choices=["agentic", "general"],
        default="agentic",
        help="Dual System Prompt mode: `agentic` (async tool delegation) or `general` (distractor-robust dialogue).",
    )
    parser.add_argument(
        "--backend-url",
        type=str,
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL for the pluggable Agentic LLM (e.g., local vLLM or hosted API).",
    )
    parser.add_argument(
        "--backend-model",
        type=str,
        default="Qwen/Qwen3.8-27B",
        help="Model name served at `--backend-url`.",
    )
    parser.add_argument(
        "--backend-api-key",
        type=str,
        default="EMPTY",
        help="API key for `--backend-url` (use `EMPTY` for local vLLM/SGLang).",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=None,
        help="Optional Whisper model name or local `.pt` path (e.g., `large-v3`) for Causal ASR Grounding.",
    )
    parser.add_argument(
        "--no-spoken-norm",
        action="store_true",
        help="Disable Spoken Normalization before injecting `<tool_response>` into streaming TTS.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device (default: cuda:0).")
    parser.add_argument(
        "--extra-tail-s",
        type=float,
        default=10.0,
        help="Extra trailing silence seconds appended after user audio for backend completion & spoken delivery.",
    )
    parser.add_argument(
        "--concurrent",
        action="store_true",
        help="Run backend tool execution on background worker threads paced on a monotonic 1s wall clock "
        "(default: deterministic offline timeline scheduling for reproducible WAV replay).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    from demo.engine import DuplexActEngine

    engine = DuplexActEngine(
        base_model_path=args.base_model,
        adapter_path=args.adapter,
        ref_audio_path=args.ref_audio,
        device=args.device,
        whisper_model=args.whisper_model,
    )

    result = engine.run_wav(
        input_wav_path=args.input_wav,
        mode=args.mode,
        backend_url=args.backend_url if args.mode == "agentic" else None,
        backend_model=args.backend_model,
        backend_api_key=args.backend_api_key,
        spoken_norm=not args.no_spoken_norm,
        use_whisper_grounding=args.whisper_model is not None,
        extra_tail_s=args.extra_tail_s,
        concurrent=args.concurrent,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent_wav = out_dir / "agent_24k.wav"
    stereo_wav = out_dir / "stereo_userL_agentR_24k.wav"
    trace_json = out_dir / "trace.json"

    sf.write(str(agent_wav), result.agent_audio_24k, result.sample_rate, subtype="PCM_16")
    sf.write(str(stereo_wav), result.stereo_audio_24k, result.sample_rate, subtype="PCM_16")
    trace_json.write_text(json.dumps(result.to_metadata_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ DuplexAct Demo Summary ================")
    print(f"Spoken Response : {result.transcript}")
    print(f"Tool Calls      : {len(result.tool_calls)}")
    for tc in result.tool_calls:
        print(f"  - {tc['function']}({tc['args']}) -> {tc['result']}")
    print(f"Barge-in Events : {len(result.barge_in_events)}")
    print(f"Latency Summary : {result.latency_summary}")
    print(f"Saved Agent WAV : {agent_wav}")
    print(f"Saved Stereo WAV: {stereo_wav} (Left=User, Right=Agent)")
    print(f"Saved Trace JSON: {trace_json}")


if __name__ == "__main__":
    main()
