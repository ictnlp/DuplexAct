#!/usr/bin/env python3
"""Download open-source models required to run the DuplexAct demo.

Downloads:
  1. Base full-duplex backbone: openbmb/MiniCPM-o-4_5
  2. DuplexAct LoRA + audio_projection_layer checkpoint from Hugging Face
  3. (Optional) Local Agentic LLM backend (e.g., Qwen/Qwen3.8-27B or any OpenAI-compatible model)
  4. (Optional) Whisper-large-v3 weights for Causal ASR Grounding
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def download_repo(repo_id: str, local_dir: Path, token: str | None = None) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Download] {repo_id} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=token,
    )
    print(f"[Done] {repo_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download required models for the DuplexAct demo.")
    parser.add_argument(
        "--base-model-repo",
        type=str,
        default="openbmb/MiniCPM-o-4_5",
        help="Hugging Face repo ID for the base MiniCPM-o 4.5 model.",
    )
    parser.add_argument(
        "--adapter-repo",
        type=str,
        default="guoshoutao/DuplexAct-8B-LoRA",
        help="Hugging Face repo ID for the released DuplexAct LoRA + audio_projection_layer weights.",
    )
    parser.add_argument(
        "--agentic-model-repo",
        type=str,
        default=None,
        help="Optional Hugging Face repo ID for a local Agentic LLM (e.g., Qwen/Qwen3.8-27B). "
        "Skip if you use a remote OpenAI-compatible API.",
    )
    parser.add_argument(
        "--download-whisper",
        action="store_true",
        help="Also download `openai-whisper` large-v3 weights for optional Causal ASR Grounding.",
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--skip-base", action="store_true", help="Skip downloading base MiniCPM-o 4.5.")
    parser.add_argument("--skip-adapter", action="store_true", help="Skip downloading DuplexAct LoRA adapter.")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional Hugging Face access token.")
    args = parser.parse_args()

    if not args.skip_base:
        download_repo(args.base_model_repo, args.models_dir / "MiniCPM-o-4_5", token=args.hf_token)

    if not args.skip_adapter:
        download_repo(args.adapter_repo, args.checkpoints_dir / "DuplexAct-8B-LoRA", token=args.hf_token)

    if args.agentic_model_repo:
        model_folder = args.agentic_model_repo.split("/")[-1]
        download_repo(args.agentic_model_repo, args.models_dir / model_folder, token=args.hf_token)

    if args.download_whisper:
        import whisper

        whisper_dir = args.models_dir / "whisper"
        whisper_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Download] openai-whisper large-v3 -> {whisper_dir}", flush=True)
        whisper.load_model("large-v3", device="cpu", download_root=str(whisper_dir))
        print("[Done] whisper large-v3", flush=True)


if __name__ == "__main__":
    main()
