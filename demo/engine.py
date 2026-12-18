#!/usr/bin/env python3
"""DuplexAct 1s-clock Native Streaming Speech-to-Speech Engine.

Loads:
  1. Base open-source MiniCPM-o 4.5 (`openbmb/MiniCPM-o-4_5` or local path)
  2. DuplexAct WiSE-FT LoRA adapter + `audio_projection_layer.pt` (from Hugging Face or local dir)
  3. Native streaming TTS (`minicpmtts` + CosyVoice2 `Token2wav`)
  4. Optional pluggable Agentic LLM backend + optional Causal Whisper ASR Grounder

Note on checkpoint control tokens:
  The released DuplexAct checkpoint serializes schema-agnostic delegation triggers
  (`delegate`, `update`, `cancel`) and returned results using MiniCPM-o 4.5's native
  `<tool_call>` and `<tool_response>` delimiter tokens.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import queue
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
from transformers.cache_utils import DynamicCache

from .audio_utils import (
    FIRST_CHUNK_S,
    IN_SR,
    OUT_SR,
    STEP_CHUNK_S,
    encode_streaming_audio_units,
    fade_out_tail,
    first_unit_at_or_after_s,
    load_mono_16k,
    resample_audio,
    unit_end_s,
)
from .backend import AgenticBackendSession, CausalWhisperGrounder
from .spoken_norm import normalize_spoken_text
from .tools import DemoToolRegistry

if not hasattr(DynamicCache, "get_usable_length"):
    def _dynamic_cache_get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    DynamicCache.get_usable_length = _dynamic_cache_get_usable_length

# Dual System Prompts matching the released DuplexAct checkpoint
AGENTIC_SYSTEM_PROMPT = (
    "Streaming Omni Conversation. Respond naturally in real time. "
    "Use <tool_call> when external backend actions or lookups are required, "
    "and ground spoken updates in <tool_response> events when they arrive."
)

GENERAL_SYSTEM_PROMPT = (
    "Streaming Omni Conversation. Respond naturally in real time to the user addressing you. "
    "Continue speaking through brief user backchannels, and ignore background speech or side conversations "
    "directed at other people."
)

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def parse_delegation_calls(text: str) -> List[Dict[str, Any]]:
    """Extract JSON control triggers from `<tool_call>...</tool_call>` blocks."""
    calls: List[Dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                calls.append(obj)
        except Exception:
            pass
    return calls


def clean_spoken_text(gen_text: str) -> str:
    """Remove delegation tags and duplex control tokens to recover speakable text."""
    cleaned = _TOOL_CALL_RE.sub("", gen_text)
    for tok in ("<|speak|>", "<|listen|>", "<|chunk_eos|>", "<|turn_eos|>", "<|turn_bos|>", "</unit>", "<unit>"):
        cleaned = cleaned.replace(tok, "")
    return " ".join(cleaned.split()).strip()


def resolve_local_or_hf_path(path_or_repo: str | Path, allow_patterns: Optional[List[str]] = None) -> Path:
    """Return local Path if it exists on disk, otherwise download from Hugging Face Hub."""
    local = Path(path_or_repo)
    if local.exists():
        return local
    downloaded = snapshot_download(repo_id=str(path_or_repo), allow_patterns=allow_patterns)
    return Path(downloaded)


@dataclasses.dataclass
class DuplexActResult:
    """Outputs of a single full-duplex streaming run."""

    transcript: str
    agent_audio_24k: np.ndarray
    stereo_audio_24k: np.ndarray
    sample_rate: int
    delegations: List[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    barge_in_events: List[Dict[str, Any]]
    unit_trace: List[Dict[str, Any]]
    latency_summary: Dict[str, Any]

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "transcript": self.transcript,
            "sample_rate": self.sample_rate,
            "delegations": self.delegations,
            "tool_calls": self.tool_calls,
            "barge_in_events": self.barge_in_events,
            "latency_summary": self.latency_summary,
            "unit_trace": self.unit_trace,
        }


class DuplexActEngine:
    """End-to-end 1s-clock native S2S streaming engine for DuplexAct."""

    def __init__(
        self,
        base_model_path: str | Path = "openbmb/MiniCPM-o-4_5",
        adapter_path: str | Path = "checkpoints/DuplexAct-8B-LoRA",
        ref_audio_path: Optional[str | Path] = None,
        device: str = "cuda:0",
        whisper_model: Optional[str] = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        base_dir = resolve_local_or_hf_path(base_model_path)
        adapter_dir = resolve_local_or_hf_path(adapter_path)

        # Resolve voice reference prompt audio (defaults to MiniCPM-o 4.5 built-in ref audio)
        if ref_audio_path is not None:
            self.ref_audio_path = Path(ref_audio_path)
        else:
            candidates = [
                base_dir / "assets/system_ref_audio.wav",
                base_dir / "assets/ref_audios/default.wav",
            ]
            found = next((p for p in candidates if p.exists()), None)
            if found is None:
                raise FileNotFoundError(
                    "Could not locate a reference voice prompt WAV inside MiniCPM-o 4.5. "
                    "Please pass `--ref-audio /path/to/ref_voice.wav`."
                )
            self.ref_audio_path = found

        print(f"[DuplexAct] Loading base MiniCPM-o 4.5 from: {base_dir}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(str(base_dir), trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(str(base_dir), trust_remote_code=True)
        cfg.init_vision = False
        cfg.init_audio = True
        cfg.init_tts = True

        self.model = AutoModel.from_pretrained(
            str(base_dir),
            config=cfg,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.processor = self.processor
        self.model.tokenizer = self.tokenizer

        self.processor.set_streaming_mode(
            mode="exact",
            chunk_ms=self.model.CHUNK_MS,
            first_chunk_ms=self.model.FIRST_CHUNK_MS,
            cnn_redundancy_ms=self.model.CNN_REDUNDANCY_MS,
            enable_sliding_window=True,
            slide_trigger_seconds=30.0,
            slide_stride_seconds=10.0,
        )

        # Load & fold DuplexAct LoRA weights + audio_projection_layer.pt
        lora_dir = adapter_dir / "lora_adapter" if (adapter_dir / "lora_adapter").exists() else adapter_dir
        proj_path = adapter_dir / "audio_projection_layer.pt"
        if not (lora_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"Missing LoRA adapter_config.json under {lora_dir}")
        if not proj_path.exists():
            raise FileNotFoundError(f"Missing audio_projection_layer.pt under {adapter_dir}")

        print(f"[DuplexAct] Loading & merging LoRA + audio projection from: {adapter_dir}", flush=True)
        self.model.llm = PeftModel.from_pretrained(self.model.llm, str(lora_dir), is_trainable=False)
        self.model.llm = self.model.llm.merge_and_unload()
        proj_sd = torch.load(proj_path, map_location=self.device, weights_only=True)
        self.model.audio_projection_layer.load_state_dict(proj_sd, strict=True)

        print("[DuplexAct] Initializing native streaming TTS (minicpmtts + Token2wav)...", flush=True)
        self.model.init_tts()
        self.model.eval()
        self.duplex = self.model.as_duplex()
        self.duplex._init_token2wav_cache(str(self.ref_audio_path))
        self.duplex._reset_token2wav_for_new_turn()

        self.grounder: Optional[CausalWhisperGrounder] = None
        if whisper_model:
            print(f"[DuplexAct] Loading optional Causal Whisper Grounder: {whisper_model}", flush=True)
            self.grounder = CausalWhisperGrounder(whisper_model, device=str(self.device))

        print("[DuplexAct] Ready.", flush=True)

    @torch.inference_mode()
    def run_wav(
        self,
        input_wav_path: str | Path,
        mode: str = "agentic",
        backend_url: Optional[str] = "http://127.0.0.1:8000/v1",
        backend_model: str = "Qwen/Qwen3.8-27B",
        backend_api_key: str = "EMPTY",
        spoken_norm: bool = True,
        use_whisper_grounding: bool = False,
        extra_tail_s: float = 10.0,
        max_units: int = 90,
        max_new_tokens: int = 96,
        force_listen_units: int = 1,
        tool_registry: Optional[DemoToolRegistry] = None,
        concurrent: bool = False,
    ) -> DuplexActResult:
        """Stream an input audio file unit-by-unit on the 1s clock and synthesize 24kHz S2S audio.

        Args:
            concurrent: When False (default), runs deterministic offline timeline scheduling using
                measured backend latency for reproducible WAV demos. When True, executes optional
                Whisper grounding and backend tool calls on background worker threads while pacing
                the 1s frontend loop on a monotonic wall clock with revision-checked result delivery.
        """
        llm = self.model.llm
        embed_fn = llm.get_input_embeddings()
        tok = self.tokenizer

        unit_start_id = tok.convert_tokens_to_ids("<unit>")
        unit_end_id = tok.convert_tokens_to_ids("</unit>")
        listen_id = tok.convert_tokens_to_ids("<|listen|>")
        speak_id = tok.convert_tokens_to_ids("<|speak|>")
        chunk_eos_id = tok.convert_tokens_to_ids("<|chunk_eos|>")
        turn_eos_id = tok.convert_tokens_to_ids("<|turn_eos|>")
        tool_call_id = tok.convert_tokens_to_ids("<tool_call>")
        tool_call_end_id = tok.convert_tokens_to_ids("</tool_call>")
        eos_id = tok.eos_token_id

        stop_ids = {listen_id, chunk_eos_id, unit_end_id}
        non_tts_ids = {listen_id, speak_id, chunk_eos_id, unit_start_id, unit_end_id, tool_call_id, tool_call_end_id}
        if eos_id is not None:
            stop_ids.add(eos_id)
            non_tts_ids.add(eos_id)

        raw_wav_16k = load_mono_16k(input_wav_path)
        wav_dur_s = len(raw_wav_16k) / float(IN_SR)
        tail_s = extra_tail_s if mode == "agentic" else min(extra_tail_s, 4.0)
        target_dur_s = wav_dur_s + tail_s
        total_units = min(max_units, 1 + max(0, int(math.ceil((target_dur_s - FIRST_CHUNK_S) / STEP_CHUNK_S))))

        padded_wav = raw_wav_16k
        need_samples = int(math.ceil(target_dur_s * IN_SR))
        if len(padded_wav) < need_samples:
            padded_wav = np.concatenate([padded_wav, np.zeros(need_samples - len(padded_wav), dtype=np.float32)])

        t_enc0 = time.time()
        audio_embeds = encode_streaming_audio_units(self.model, self.processor, padded_wav, total_units, self.device)
        avg_enc_s = (time.time() - t_enc0) / max(len(audio_embeds), 1)
        n_units = len(audio_embeds)

        # Reset native streaming TTS & Token2wav state
        self.duplex.tts_text_start_pos = 0
        self.duplex.tts_past_key_values = None
        self.duplex.tts_current_turn_start_time = None
        self.duplex._reset_token2wav_for_new_turn()
        tts_in_turn = False
        audio_bos_emb = self.model.tts.emb_text(
            torch.tensor([self.model.tts.audio_bos_token_id], device=self.device, dtype=torch.long)
        ).unsqueeze(0)

        # Prefill Dual System Prompt
        sys_prompt = AGENTIC_SYSTEM_PROMPT if mode == "agentic" else GENERAL_SYSTEM_PROMPT
        sys_ids = tok.encode(f"<|im_start|>system\n{sys_prompt}<|im_end|>", add_special_tokens=False)
        sys_emb = embed_fn(torch.tensor(sys_ids, dtype=torch.long, device=self.device)).unsqueeze(0)
        out = llm(inputs_embeds=sys_emb, use_cache=True)
        past_kv = out.past_key_values

        unit_start_emb = embed_fn(torch.tensor([[unit_start_id]], dtype=torch.long, device=self.device))
        unit_end_emb = embed_fn(torch.tensor([[unit_end_id]], dtype=torch.long, device=self.device))

        backend = (
            AgenticBackendSession(
                api_url=backend_url,
                model_name=backend_model,
                api_key=backend_api_key,
                registry=tool_registry,
            )
            if (mode == "agentic" and backend_url)
            else None
        )

        pending_events: Dict[int, List[Tuple[int, str]]] = collections.defaultdict(list)
        async_inbox: queue.Queue[Tuple[int, str, Dict[str, Any]]] = queue.Queue()
        active_workers: List[threading.Thread] = []
        active_worker_count = 0
        worker_lock = threading.Lock()
        backend_lock = threading.Lock()
        control_counter = 0
        revision = 0
        delegations: List[Dict[str, Any]] = []
        spoken_pieces: List[str] = []
        unit_trace: List[Dict[str, Any]] = []
        barge_in_events: List[Dict[str, Any]] = []
        listen_ms_list: List[float] = []
        steady_speak_ms_list: List[float] = []
        all_speak_ms_list: List[float] = []

        has_completed_result = False
        result_delivered = False
        spoke_after_result = False
        quiet_after_done = 0

        model_canvas_24k = np.zeros((n_units + 10) * OUT_SR, dtype=np.float32)
        play_cursor = 0
        wall_t0 = time.monotonic()

        try:
            for u_idx in range(n_units):
                t_u = unit_end_s(u_idx)
                if concurrent:
                    target_wall = wall_t0 + t_u
                    sleep_s = target_wall - time.monotonic()
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                # Drain completed background workers into revision-checked pending_events
                if concurrent:
                    while True:
                        try:
                            ev_rev, ev_payload, rec = async_inbox.get_nowait()
                        except queue.Empty:
                            break
                        delegations.append(rec)
                        if ev_rev == revision:
                            pending_events[u_idx].append((ev_rev, ev_payload))
                            has_completed_result = True
                            quiet_after_done = 0

                # Poll inbox for ready events belonging to the current revision (discard superseded revisions)
                ev_texts: List[str] = []
                for k_u in sorted(list(pending_events.keys())):
                    if k_u <= u_idx:
                        for ev_rev, ev_payload in pending_events.pop(k_u):
                            if ev_rev == revision:
                                ev_texts.append(ev_payload)
                ev_str = "".join(ev_texts)
                if '"status":"completed"' in ev_str:
                    result_delivered = True

                a_emb = audio_embeds[u_idx].to(sys_emb.dtype).unsqueeze(0)
                parts = [unit_start_emb, a_emb]
                if ev_str:
                    ev_ids = tok.encode(ev_str, add_special_tokens=False)
                    if ev_ids:
                        parts.append(embed_fn(torch.tensor([ev_ids], dtype=torch.long, device=self.device)))
                step_embeds = torch.cat(parts, dim=1)

                t_dec0 = time.time()
                out = llm(inputs_embeds=step_embeds, past_key_values=past_kv, use_cache=True, output_hidden_states=True)
                past_kv = out.past_key_values

                gen_ids: List[int] = []
                tts_hidden_in_unit = []
                in_tool_call = False
                end_of_turn = False

                if u_idx < force_listen_units and not ev_str:
                    gen_ids = [listen_id]
                    tok_emb = embed_fn(torch.tensor([[listen_id]], dtype=torch.long, device=self.device))
                    out = llm(inputs_embeds=tok_emb, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                else:
                    next_tok = int(out.logits[0, -1, :].argmax().item())
                    for _ in range(max_new_tokens):
                        gen_ids.append(next_tok)
                        if next_tok == tool_call_id:
                            in_tool_call = True

                        tok_emb = embed_fn(torch.tensor([[next_tok]], dtype=torch.long, device=self.device))
                        need_hidden = (next_tok not in stop_ids) and (next_tok != listen_id)
                        out = llm(
                            inputs_embeds=tok_emb,
                            past_key_values=past_kv,
                            use_cache=True,
                            output_hidden_states=need_hidden,
                        )
                        past_kv = out.past_key_values

                        if next_tok == turn_eos_id:
                            end_of_turn = True
                        if need_hidden and (not in_tool_call) and (next_tok not in non_tts_ids):
                            tts_hidden_in_unit.append([next_tok, out.hidden_states[-1], next_tok == turn_eos_id])
                        if next_tok == tool_call_end_id:
                            in_tool_call = False
                        if next_tok in stop_ids:
                            break
                        next_tok = int(out.logits[0, -1, :].argmax().item())

                if not gen_ids or gen_ids[-1] != unit_end_id:
                    out = llm(inputs_embeds=unit_end_emb, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                dt_front = time.time() - t_dec0

                gen_text = tok.decode(gen_ids, skip_special_tokens=False)
                is_speak = speak_id in gen_ids
                is_listen = (listen_id in gen_ids) and (not is_speak)
                has_delegation = (tool_call_id in gen_ids) or ("<tool_call>" in gen_text)

                # 1. Dispatch backend execution (or invalidate pending revisions on cancel)
                if has_delegation and backend is not None:
                    for ctrl in parse_delegation_calls(gen_text):
                        c_name = ctrl.get("name", "delegate")
                        c_args = ctrl.get("arguments") if isinstance(ctrl.get("arguments"), dict) else {}
                        ctrl_id = f"control_{control_counter}"
                        revision += 1
                        cur_rev = revision
                        control_counter += 1
                        t_call_stream = round(t_u + dt_front, 3)

                        # Invalidate queued results from superseded revisions
                        for k_u in list(pending_events.keys()):
                            pending_events[k_u] = [(r, p) for (r, p) in pending_events[k_u] if r >= cur_rev]
                            if not pending_events[k_u]:
                                del pending_events[k_u]

                        if c_name == "cancel":
                            cancel_unit = u_idx + 1
                            cancel_ev = {
                                "event_id": f"cancelled_{control_counter - 1}",
                                "task_id": "task_1",
                                "revision": cur_rev,
                                "status": "cancelled",
                                "caused_by": ctrl_id,
                                "available_at_ms": round(t_call_stream * 1000.0, 2),
                                "delivered_unit": cancel_unit,
                                "delivered_at_ms": round(unit_end_s(cancel_unit) * 1000.0, 2),
                                "text": "Pending request cancelled.",
                            }
                            pending_events[cancel_unit].append(
                                (
                                    cur_rev,
                                    f"<tool_response>{json.dumps(cancel_ev, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                                )
                            )
                            delegations.append(
                                {
                                    "unit_index": u_idx,
                                    "stream_time_s": t_call_stream,
                                    "revision": cur_rev,
                                    "control_name": c_name,
                                    "control_args": c_args,
                                    "backend_latency_s": 0.0,
                                    "deliver_unit": cancel_unit,
                                    "backend_summary": "Pending request cancelled.",
                                    "spoken_summary": "Pending request cancelled.",
                                    "api_calls": [],
                                }
                            )
                            continue

                        acc_unit = u_idx + 1
                        acc_ev = {
                            "event_id": f"accepted_{control_counter - 1}",
                            "task_id": "task_1",
                            "revision": cur_rev,
                            "status": "accepted",
                            "caused_by": ctrl_id,
                            "available_at_ms": round(t_call_stream * 1000.0, 2),
                            "delivered_unit": acc_unit,
                            "delivered_at_ms": round(unit_end_s(acc_unit) * 1000.0, 2),
                        }
                        pending_events[acc_unit].append(
                            (
                                cur_rev,
                                f"<tool_response>{json.dumps(acc_ev, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                            )
                        )

                        causal_end = min(
                            len(raw_wav_16k),
                            int(round(FIRST_CHUNK_S * IN_SR)) + u_idx * int(round(STEP_CHUNK_S * IN_SR)),
                        )
                        prefix_snapshot = raw_wav_16k[:causal_end].copy() if (use_whisper_grounding and self.grounder is not None) else None
                        ev_num = control_counter - 1

                        if concurrent:
                            def _run_worker(
                                _rev: int = cur_rev,
                                _u: int = u_idx,
                                _ctrl_id: str = ctrl_id,
                                _ev_num: int = ev_num,
                                _name: str = c_name,
                                _args: Dict[str, Any] = dict(c_args),
                                _t_call: float = t_call_stream,
                                _prefix: Optional[np.ndarray] = prefix_snapshot,
                            ) -> None:
                                nonlocal active_worker_count
                                try:
                                    w_txt: Optional[str] = None
                                    dt_w = 0.0
                                    if _prefix is not None and self.grounder is not None:
                                        w_txt, dt_w = self.grounder.transcribe_prefix(_prefix)
                                    with backend_lock:
                                        s_txt, dt_b, n_calls = backend.execute_control(
                                            _name,
                                            _args,
                                            _t_call,
                                            whisper_transcript=w_txt,
                                            whisper_latency_s=dt_w,
                                        )
                                    spk_sum = normalize_spoken_text(s_txt) if spoken_norm else s_txt
                                    t_done = round(time.monotonic() - wall_t0, 3)
                                    r_ev = {
                                        "event_id": f"result_{_ev_num}",
                                        "task_id": "task_1",
                                        "revision": _rev,
                                        "status": "completed",
                                        "caused_by": _ctrl_id,
                                        "available_at_ms": round(t_done * 1000.0, 2),
                                        "text": spk_sum,
                                    }
                                    payload = f"<tool_response>{json.dumps(r_ev, ensure_ascii=False, separators=(',', ':'))}</tool_response>"
                                    w_rec: Dict[str, Any] = {
                                        "unit_index": _u,
                                        "stream_time_s": _t_call,
                                        "revision": _rev,
                                        "control_name": _name,
                                        "control_args": _args,
                                        "backend_latency_s": round(dt_b, 3),
                                        "wall_complete_s": t_done,
                                        "backend_summary": s_txt,
                                        "spoken_summary": spk_sum,
                                        "api_calls": [{"function": c["function"], "args": c["args"]} for c in n_calls],
                                    }
                                    if w_txt is not None:
                                        w_rec["whisper_latency_s"] = round(dt_w, 3)
                                        w_rec["whisper_transcript"] = w_txt
                                    async_inbox.put((_rev, payload, w_rec))
                                finally:
                                    with worker_lock:
                                        active_worker_count -= 1

                            with worker_lock:
                                active_worker_count += 1
                            th = threading.Thread(target=_run_worker, daemon=True)
                            th.start()
                            active_workers.append(th)
                        else:
                            whisper_txt: Optional[str] = None
                            dt_whisper = 0.0
                            if prefix_snapshot is not None and self.grounder is not None:
                                whisper_txt, dt_whisper = self.grounder.transcribe_prefix(prefix_snapshot)

                            summary_text, dt_backend, new_calls = backend.execute_control(
                                c_name,
                                c_args,
                                t_call_stream,
                                whisper_transcript=whisper_txt,
                                whisper_latency_s=dt_whisper,
                            )
                            spoken_summary = normalize_spoken_text(summary_text) if spoken_norm else summary_text
                            t_avail = t_call_stream + dt_whisper + dt_backend
                            deliver_u = max(u_idx + 1, first_unit_at_or_after_s(t_avail))

                            res_ev = {
                                "event_id": f"result_{ev_num}",
                                "task_id": "task_1",
                                "revision": cur_rev,
                                "status": "completed",
                                "caused_by": ctrl_id,
                                "available_at_ms": round(t_avail * 1000.0, 2),
                                "delivered_unit": deliver_u,
                                "delivered_at_ms": round(unit_end_s(deliver_u) * 1000.0, 2),
                                "text": spoken_summary,
                            }
                            pending_events[deliver_u].append(
                                (
                                    cur_rev,
                                    f"<tool_response>{json.dumps(res_ev, ensure_ascii=False, separators=(',', ':'))}</tool_response>",
                                )
                            )
                            has_completed_result = True
                            quiet_after_done = 0

                            rec: Dict[str, Any] = {
                                "unit_index": u_idx,
                                "stream_time_s": t_call_stream,
                                "revision": cur_rev,
                                "control_name": c_name,
                                "control_args": c_args,
                                "backend_latency_s": round(dt_backend, 3),
                                "deliver_unit": deliver_u,
                                "backend_summary": summary_text,
                                "spoken_summary": spoken_summary,
                                "api_calls": [{"function": c["function"], "args": c["args"]} for c in new_calls],
                            }
                            if whisper_txt is not None:
                                rec["whisper_latency_s"] = round(dt_whisper, 3)
                                rec["whisper_transcript"] = whisper_txt
                            delegations.append(rec)

                # 2. Native Streaming TTS + Atomic Instant Barge-in Abort & TTS Cache Reset
                was_new_turn = not tts_in_turn
                n_tts_toks = 0

                if is_listen or not tts_hidden_in_unit:
                    if tts_in_turn and is_listen:
                        cut_pos = min(int(round((t_u + dt_front) * OUT_SR)), len(model_canvas_24k))
                        if play_cursor > cut_pos:
                            model_canvas_24k[cut_pos:play_cursor] = 0.0
                            play_cursor = cut_pos
                        if cut_pos > 0:
                            fade_n = min(cut_pos, int(OUT_SR * 0.02))
                            model_canvas_24k[cut_pos - fade_n : cut_pos] = fade_out_tail(
                                model_canvas_24k[cut_pos - fade_n : cut_pos], fade_ms=20.0, sr=OUT_SR
                            )
                        self.duplex.tts_text_start_pos = 0
                        self.duplex.tts_past_key_values = None
                        self.duplex.tts_current_turn_start_time = None
                        self.duplex._reset_token2wav_for_new_turn()
                        tts_in_turn = False
                        barge_in_events.append({"unit_index": u_idx, "time_s": round(t_u, 2)})
                    elif end_of_turn and tts_in_turn:
                        self.duplex.tts_text_start_pos = 0
                        self.duplex.tts_past_key_values = None
                        self.duplex.tts_current_turn_start_time = None
                        self.duplex._reset_token2wav_for_new_turn()
                        tts_in_turn = False
                    listen_ms_list.append((avg_enc_s + dt_front) * 1000.0)
                else:
                    tts_in_turn = True
                    t_tts0 = time.time()
                    tts_cond = self.duplex._convert_results_to_tts_input(tts_hidden_in_unit)
                    max_tok = 75 if end_of_turn else 26
                    min_tok = 0 if (end_of_turn or self.duplex.tts_text_start_pos == 0) else 26
                    force_flush = self.duplex.tts_text_start_pos == 0

                    new_tokens, old_kv = self.model.tts.generate_chunk(
                        inputs_embeds=tts_cond,
                        temperature=self.duplex.tts_temperature,
                        repetition_penalty=self.duplex.tts_repetition_penalty,
                        eos_token=self.duplex.tts_eos_token,
                        force_no_stop=False,
                        max_new_token=max_tok,
                        min_new_tokens=min_tok,
                        past_key_values=self.duplex.tts_past_key_values,
                        logits_processors=self.duplex.tts_logits_processors,
                        text_start_pos=self.duplex.tts_text_start_pos,
                    )
                    self.duplex.tts_past_key_values = old_kv
                    self.duplex.tts_text_start_pos += tts_cond.shape[1] + new_tokens.shape[1]
                    all_new_toks = [new_tokens[new_tokens != self.duplex.tts_eos_token].reshape(-1)]

                    # Clean interruptible End-of-Turn drain (<25 tokens)
                    if end_of_turn and int(new_tokens.numel()) >= 25:
                        for _ in range(6):
                            drain_toks, drain_kv = self.model.tts.generate_chunk(
                                inputs_embeds=audio_bos_emb,
                                temperature=self.duplex.tts_temperature,
                                repetition_penalty=self.duplex.tts_repetition_penalty,
                                eos_token=self.duplex.tts_eos_token,
                                force_no_stop=False,
                                max_new_token=26,
                                min_new_tokens=0,
                                past_key_values=self.duplex.tts_past_key_values,
                                logits_processors=self.duplex.tts_logits_processors,
                                text_start_pos=self.duplex.tts_text_start_pos,
                            )
                            n_d = int(drain_toks.numel())
                            self.duplex.tts_past_key_values = drain_kv
                            self.duplex.tts_text_start_pos += audio_bos_emb.shape[1] + drain_toks.shape[1]
                            if n_d > 0:
                                all_new_toks.append(drain_toks[drain_toks != self.duplex.tts_eos_token].reshape(-1))
                            if n_d < 25:
                                break

                    cost_tts = time.time() - t_tts0
                    valid_toks = (
                        torch.cat(all_new_toks, dim=0)
                        if all_new_toks
                        else torch.empty(0, dtype=torch.long, device=self.device)
                    )
                    n_tts_toks = int(valid_toks.numel())

                    if end_of_turn:
                        self.duplex.tts_text_start_pos = 0
                        self.duplex.tts_past_key_values = None
                        self.duplex.tts_current_turn_start_time = None
                        tts_in_turn = False

                    t_t2w0 = time.time()
                    chunk_wav = self.duplex._generate_waveform_from_tokens(
                        valid_toks, str(self.ref_audio_path), is_last_chunk=end_of_turn, force_flush=force_flush
                    )
                    cost_t2w = time.time() - t_t2w0

                    if end_of_turn:
                        self.duplex._reset_token2wav_for_new_turn()

                    tot_ms = (avg_enc_s + dt_front + cost_tts + cost_t2w) * 1000.0
                    all_speak_ms_list.append(tot_ms)
                    if not end_of_turn:
                        steady_speak_ms_list.append(tot_ms)

                    if chunk_wav is not None and len(chunk_wav) > 0:
                        chunk_wav = np.asarray(chunk_wav, dtype=np.float32)
                        if was_new_turn:
                            start_s = t_u + dt_front + (0.35 if end_of_turn else cost_tts) + (0.25 if end_of_turn else cost_t2w)
                            write_pos = max(play_cursor, int(round(start_s * OUT_SR)))
                        else:
                            write_pos = max(play_cursor, int(round(t_u * OUT_SR)))
                        need_len = write_pos + len(chunk_wav)
                        if need_len > len(model_canvas_24k):
                            model_canvas_24k = np.pad(model_canvas_24k, (0, need_len - len(model_canvas_24k) + OUT_SR))
                        model_canvas_24k[write_pos : write_pos + len(chunk_wav)] = chunk_wav
                        play_cursor = write_pos + len(chunk_wav)

                spoken = clean_spoken_text(gen_text) if is_speak else ""
                with worker_lock:
                    workers_busy = active_worker_count > 0
                if spoken:
                    spoken_pieces.append(spoken)
                    if result_delivered:
                        spoke_after_result = True
                    quiet_after_done = 0
                elif t_u > wav_dur_s + 1.5 and (not pending_events) and (not workers_busy) and async_inbox.empty():
                    if (has_completed_result and spoke_after_result) or (mode != "agentic") or (t_u > wav_dur_s + 6.0):
                        quiet_after_done += 1

                if spoken or has_delegation or ev_str:
                    unit_trace.append(
                        {
                            "unit": u_idx,
                            "time_s": round(t_u, 2),
                            "decision": "speak" if is_speak else "listen",
                            "tts_tokens": n_tts_toks,
                            "end_of_turn": end_of_turn,
                            "injected_event": ev_str[:160] if ev_str else "",
                            "output": gen_text[:240],
                        }
                    )

                if quiet_after_done >= 3:
                    break
        finally:
            for th in active_workers:
                th.join(timeout=2.0)

        user_wav_24k = resample_audio(raw_wav_16k, IN_SR, OUT_SR)
        final_len = max(len(user_wav_24k), play_cursor + int(0.5 * OUT_SR))
        if len(model_canvas_24k) < final_len:
            model_canvas_24k = np.pad(model_canvas_24k, (0, final_len - len(model_canvas_24k)))
        if len(user_wav_24k) < final_len:
            user_wav_24k = np.pad(user_wav_24k, (0, final_len - len(user_wav_24k)))

        agent_audio = np.clip(model_canvas_24k[:final_len], -0.99, 0.99)
        stereo_audio = np.stack([np.clip(user_wav_24k[:final_len], -0.99, 0.99), agent_audio], axis=-1)

        latency_summary = {
            "listen_mean_ms": round(float(np.mean(listen_ms_list)), 1) if listen_ms_list else 0.0,
            "steady_speak_mean_ms": round(float(np.mean(steady_speak_ms_list)), 1) if steady_speak_ms_list else 0.0,
            "all_speak_mean_ms": round(float(np.mean(all_speak_ms_list)), 1) if all_speak_ms_list else 0.0,
            "num_speak_units": len(all_speak_ms_list),
        }

        return DuplexActResult(
            transcript=" ".join(spoken_pieces).strip(),
            agent_audio_24k=agent_audio,
            stereo_audio_24k=stereo_audio,
            sample_rate=OUT_SR,
            delegations=delegations,
            tool_calls=list(backend.all_tool_calls) if backend is not None else [],
            barge_in_events=barge_in_events,
            unit_trace=unit_trace,
            latency_summary=latency_summary,
        )
