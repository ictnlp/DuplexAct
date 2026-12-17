#!/usr/bin/env python3
"""Pluggable OpenAI-compatible Agentic Backend and Optional Causal Whisper Grounder."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
from openai import OpenAI

from .tools import DemoToolRegistry

BACKEND_SYSTEM_PROMPT = (
    "You are the backend tool-execution agent for a real-time full-duplex voice assistant. "
    "You receive delegated tasks or updates from the speech frontend based on spoken user requests.\n"
    "1. Execute all requested tools immediately and unconditionally, including multi-step chains.\n"
    "2. If the user self-corrected or abandoned an earlier request, execute only the final intended actions "
    "with the corrected parameters.\n"
    "3. After calling the required tools, reply with a concise, natural 1-2 sentence factual summary "
    "containing all key returned values (prices, booking references, statuses, durations, totals, IDs) "
    "so the full-duplex voice frontend can speak it directly to the user."
)


class CausalWhisperGrounder:
    """Optional strictly causal Whisper ASR plug-in over the audio prefix x[0:tau_t)."""

    def __init__(self, model_name_or_path: str = "large-v3", device: str = "cuda:0", language: Optional[str] = "en"):
        import whisper

        self.language = language
        self.model = whisper.load_model(model_name_or_path, device=device)
        # Warm up kernels once so latency stays predictable
        self.model.transcribe(
            np.zeros(16000, dtype=np.float32),
            language=self.language,
            fp16=device.startswith("cuda"),
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        self._fp16 = device.startswith("cuda")

    def transcribe_prefix(self, causal_wav_16k: np.ndarray) -> Tuple[str, float]:
        """Transcribe strictly causal 16kHz audio prefix without future lookahead."""
        t0 = time.time()
        if len(causal_wav_16k) < 1600:
            return "", 0.0
        res = self.model.transcribe(
            np.ascontiguousarray(causal_wav_16k, dtype=np.float32),
            language=self.language,
            fp16=self._fp16,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
        )
        return (res.get("text") or "").strip(), time.time() - t0


class AgenticBackendSession:
    """Stateful multi-step backend agent powered by any OpenAI-compatible LLM endpoint.

    Works seamlessly with local vLLM / SGLang / Ollama servers (e.g., Qwen3.8-27B,
    Qwen2.5-32B-Instruct, DeepSeek-V4.1-Flash) or hosted OpenAI-compatible APIs.
    """

    def __init__(
        self,
        api_url: str,
        model_name: str,
        api_key: str = "EMPTY",
        registry: Optional[DemoToolRegistry] = None,
        max_tool_rounds: int = 6,
        temperature: float = 0.0,
        max_tokens: int = 512,
        disable_thinking: bool = True,
        timeout_s: float = 120.0,
    ):
        self.model_name = model_name
        self.registry = registry if registry is not None else DemoToolRegistry()
        self.max_tool_rounds = max_tool_rounds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": BACKEND_SYSTEM_PROMPT}]
        self.all_tool_calls: List[Dict[str, Any]] = []
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_url.rstrip("/"),
            timeout=timeout_s,
            max_retries=3,
            http_client=httpx.Client(trust_env=False, timeout=timeout_s),
        )

    def _chat_completion(self):
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self.messages,
            "tools": self.registry.schemas,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.disable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception:
            # Fallback for servers that do not accept `chat_template_kwargs`
            kwargs.pop("extra_body", None)
            return self.client.chat.completions.create(**kwargs)

    def execute_control(
        self,
        control_name: str,
        control_args: Dict[str, Any],
        stream_call_time_s: float,
        whisper_transcript: Optional[str] = None,
        whisper_latency_s: float = 0.0,
    ) -> Tuple[str, float, List[Dict[str, Any]]]:
        """Run the multi-step tool loop and return (summary_text, elapsed_s, new_tool_calls)."""
        if control_name == "cancel":
            self.messages.append(
                {"role": "user", "content": f"[FRONTEND CANCEL] {json.dumps(control_args, ensure_ascii=False)}"}
            )
            return "Okay, I have cancelled that request.", 0.05, []

        if control_name == "delegate":
            task_text = control_args.get("task") or json.dumps(control_args, ensure_ascii=False)
            user_msg = f"[DELEGATED TASK] {task_text}"
        elif control_name == "update":
            instr = (
                control_args.get("instruction")
                or control_args.get("task")
                or json.dumps(control_args, ensure_ascii=False)
            )
            user_msg = (
                f"[TASK UPDATE / CORRECTION] {instr}\n"
                "Apply this update or correction immediately using the appropriate tools."
            )
        else:
            user_msg = f"[FRONTEND REQUEST: {control_name}] {json.dumps(control_args, ensure_ascii=False)}"

        if whisper_transcript:
            user_msg = (
                f"[USER SPOKEN TRANSCRIPT UP TO NOW (Causal ASR)]\n{whisper_transcript}\n\n"
                f"{user_msg}\n\n"
                "Use both the verbatim spoken transcript (especially for exact IDs, names, dates, "
                "prices, and self-corrections) and the delegated task to execute all required tools."
            )

        self.messages.append({"role": "user", "content": user_msg})
        t0 = time.time()
        new_calls: List[Dict[str, Any]] = []
        final_text = ""

        for _ in range(self.max_tool_rounds):
            resp = self._chat_completion()
            msg = resp.choices[0].message
            tool_calls = msg.tool_calls or []
            content = (msg.content or "").strip()

            assistant_entry: Dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_entry["tool_calls"] = [tc.model_dump() for tc in tool_calls]
            self.messages.append(assistant_entry)

            if not tool_calls:
                final_text = content
                break

            for tc in tool_calls:
                fn = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}

                t_rel_start = round(stream_call_time_s + whisper_latency_s + (time.time() - t0), 3)
                api_res = self.registry.call(fn, **parsed_args)
                t_rel_end = round(stream_call_time_s + whisper_latency_s + (time.time() - t0), 3)

                call_record = {
                    "function": fn,
                    "args": parsed_args,
                    "result": api_res,
                    "timestamp_start": t_rel_start,
                    "timestamp_end": t_rel_end,
                }
                new_calls.append(call_record)
                self.all_tool_calls.append(call_record)

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn,
                        "content": json.dumps(api_res, ensure_ascii=False),
                    }
                )

        if not final_text:
            final_text = "Done. I have completed your request."
        return final_text, time.time() - t0, new_calls
