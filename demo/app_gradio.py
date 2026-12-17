#!/usr/bin/env python3
"""Interactive Gradio Web Demo for DuplexAct."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch DuplexAct Gradio Web Demo.")
    parser.add_argument("--base-model", type=str, default="models/MiniCPM-o-4_5")
    parser.add_argument("--adapter", type=str, default="checkpoints/DuplexAct-8B-LoRA")
    parser.add_argument("--ref-audio", type=str, default=None)
    parser.add_argument("--backend-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--backend-model", type=str, default="Qwen/Qwen3.8-27B")
    parser.add_argument("--backend-api-key", type=str, default="EMPTY")
    parser.add_argument("--whisper-model", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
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

    def run_inference(
        audio_path: str,
        mode: str,
        backend_url: str,
        backend_model: str,
        backend_api_key: str,
        spoken_norm: bool,
        use_whisper: bool,
    ):
        if not audio_path:
            raise gr.Error("Please upload or record an input audio clip first.")

        res = engine.run_wav(
            input_wav_path=audio_path,
            mode=mode,
            backend_url=backend_url.strip() if mode == "agentic" else None,
            backend_model=backend_model.strip(),
            backend_api_key=backend_api_key.strip() or "EMPTY",
            spoken_norm=spoken_norm,
            use_whisper_grounding=use_whisper and (engine.grounder is not None),
        )

        agent_int16 = (np.clip(res.agent_audio_24k, -1.0, 1.0) * 32767.0).astype(np.int16)
        stereo_int16 = (np.clip(res.stereo_audio_24k, -1.0, 1.0) * 32767.0).astype(np.int16)
        trace_pretty = json.dumps(res.to_metadata_dict(), indent=2, ensure_ascii=False)
        return (
            (res.sample_rate, agent_int16),
            (res.sample_rate, stereo_int16),
            res.transcript,
            trace_pretty,
        )

    with gr.Blocks(title="DuplexAct Demo") as demo:
        gr.Markdown(
            "# DuplexAct: Lightweight Agentic Full-Duplex Speech-to-Speech Demo\n"
            "Upload or record a spoken request (e.g., *\"Track order ABC123\"*, *\"Search flights to London on August 20th\"*, "
            "or speech with disfluencies / backchannels / mid-turn barge-ins) to hear real-time 1s-clock full-duplex delegation."
        )

        with gr.Row():
            with gr.Column(scale=1):
                in_audio = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="User Input Speech (auto-resampled to 16kHz)",
                )
                mode = gr.Radio(
                    choices=["agentic", "general"],
                    value="agentic",
                    label="Prompt Mode (Dual System Prompts)",
                )
                backend_url = gr.Textbox(value=args.backend_url, label="Agentic Backend URL (OpenAI-compatible)")
                backend_model = gr.Textbox(value=args.backend_model, label="Agentic Backend Model")
                backend_api_key = gr.Textbox(value=args.backend_api_key, type="password", label="Backend API Key")
                with gr.Row():
                    spoken_norm = gr.Checkbox(value=True, label="Spoken Normalization")
                    use_whisper = gr.Checkbox(
                        value=engine.grounder is not None,
                        interactive=engine.grounder is not None,
                        label="Causal Whisper Grounding (launch with --whisper-model to enable)",
                    )
                run_btn = gr.Button("Run DuplexAct Streaming S2S", variant="primary")

            with gr.Column(scale=1):
                out_agent = gr.Audio(label="DuplexAct Agent Audio (24kHz Mono)", type="numpy")
                out_stereo = gr.Audio(label="Full-Duplex Stereo Timeline (Left=User, Right=Agent)", type="numpy")
                out_text = gr.Textbox(label="Spoken Response Transcript", lines=3)
                out_trace = gr.Code(label="1s Unit Trace, Tool Calls & Latency Summary", language="json")

        run_btn.click(
            fn=run_inference,
            inputs=[in_audio, mode, backend_url, backend_model, backend_api_key, spoken_norm, use_whisper],
            outputs=[out_agent, out_stereo, out_text, out_trace],
        )

    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
