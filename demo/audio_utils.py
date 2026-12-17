#!/usr/bin/env python3
"""Audio I/O, resampling, cosine barge-in fade-out, and 1s-unit streaming encoder utilities."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

IN_SR = 16000
OUT_SR = 24000
FIRST_CHUNK_S = 1.035
STEP_CHUNK_S = 1.000


def unit_end_s(unit_index: int) -> float:
    """Return stream end timestamp (in seconds) of streaming unit `unit_index`."""
    return FIRST_CHUNK_S if unit_index == 0 else FIRST_CHUNK_S + unit_index * STEP_CHUNK_S


def first_unit_at_or_after_s(t_s: float) -> int:
    """Return the earliest 1s streaming unit index whose boundary is >= `t_s`."""
    if t_s <= FIRST_CHUNK_S:
        return 0
    return int(math.ceil((t_s - FIRST_CHUNK_S - 1e-6) / STEP_CHUNK_S))


def resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Convert waveform to mono float32 and resample cleanly via polyphase filtering."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if src_sr == dst_sr:
        return np.ascontiguousarray(wav, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    return np.ascontiguousarray(resample_poly(wav, dst_sr // g, src_sr // g), dtype=np.float32)


def load_mono_16k(audio_path: str | Path) -> np.ndarray:
    """Load any soundfile-supported audio file as mono 16kHz float32 waveform."""
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    return resample_audio(wav, int(sr), IN_SR)


def fade_out_tail(wav: np.ndarray, fade_ms: float = 20.0, sr: int = OUT_SR) -> np.ndarray:
    """Apply a smooth cosine fade-out on the last `fade_ms` milliseconds for click-free barge-in."""
    n = min(len(wav), int(sr * fade_ms / 1000.0))
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32)))
    out[-n:] *= ramp
    return out


@torch.inference_mode()
def encode_streaming_audio_units(
    model,
    processor,
    waveform_16k: np.ndarray,
    num_units: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Extract consecutive 1s streaming audio embeddings matching MiniCPM-o 4.5 streaming prefill.

    Each unit runs the frozen streaming Whisper-medium encoder (`model.apm`) with recurrent
    KV-cache followed by the adapted `model.audio_projection_layer` and `model.audio_avg_pooler`.
    """
    processor.reset_streaming()
    model.audio_past_key_values = None
    cfg = processor._streaming_mel_processor.get_config()
    first_consumed = int(int(cfg.get("effective_first_chunk_ms", model.FIRST_CHUNK_MS)) * model.SAMPLE_RATE / 1000)
    regular_consumed = int(model.CHUNK_MS * model.SAMPLE_RATE / 1000)

    buf = np.asarray(waveform_16k, dtype=np.float32)
    unit_audio_embeds: List[torch.Tensor] = []
    apm_dtype = model.apm.conv1.weight.dtype
    proj_dtype = next(model.audio_projection_layer.parameters()).dtype

    for u in range(num_units):
        need_samples = processor.get_streaming_chunk_size()
        if len(buf) < need_samples:
            pad = np.zeros(need_samples - len(buf), dtype=np.float32)
            buf = np.concatenate([buf, pad])
        audio_chunk = buf[:need_samples]
        batch_feature = processor.process_audio_streaming(
            audio_chunk,
            reset=False,
            return_batch_feature=True,
        )
        if batch_feature is None or batch_feature.audio_features.shape[-1] == 0:
            break

        prefix_extra = 0 if u == 0 else 2
        suffix_extra = 2
        wavforms = batch_feature["audio_features"].to(device=device, dtype=apm_dtype)
        audio_feature_lens = torch.hstack(batch_feature["audio_feature_lens"]).to(device=device)

        batch_size, _, max_mel_seq_len = wavforms.shape
        max_seq_len = (max_mel_seq_len - 1) // 2 + 1
        if model.audio_past_key_values is not None:
            if hasattr(model.audio_past_key_values, "get_seq_length"):
                cache_length = model.audio_past_key_values.get_seq_length()
            else:
                cache_length = model.audio_past_key_values[0][0].shape[2]
            apm_max_len = model.apm.embed_positions.weight.shape[0]
            if cache_length + max_seq_len >= apm_max_len:
                model.audio_past_key_values = None

        prefix_to_remove = (prefix_extra + 1) // 2 if prefix_extra > 0 else 0
        suffix_to_remove = (suffix_extra + 1) // 2 if suffix_extra > 0 else 0
        current_seq_len = max_seq_len - prefix_to_remove - suffix_to_remove
        if model.audio_past_key_values is None:
            past_len = 0
        elif hasattr(model.audio_past_key_values, "get_seq_length"):
            past_len = model.audio_past_key_values.get_seq_length()
        else:
            past_len = model.audio_past_key_values[0][0].shape[2]

        audio_attention_mask = torch.zeros(
            (batch_size, 1, current_seq_len, past_len + current_seq_len),
            dtype=apm_dtype,
            device=device,
        )
        audio_outputs = model.apm(
            wavforms,
            past_key_values=model.audio_past_key_values,
            use_cache=True,
            output_hidden_states=True,
            attention_mask=audio_attention_mask,
            use_extra_context=True,
            prefix_extra_frames=prefix_extra,
            suffix_extra_frames=suffix_extra,
        )
        if hasattr(model, "audio_encoder_layer"):
            audio_states = audio_outputs.hidden_states[model.audio_encoder_layer]
        else:
            audio_states = audio_outputs.last_hidden_state
        model.audio_past_key_values = audio_outputs.past_key_values
        _, feature_lens_after_pooling = model._get_feat_extract_output_lengths(audio_feature_lens)
        n_toks = int(feature_lens_after_pooling[0].item())

        projected = model.audio_projection_layer(audio_states.to(proj_dtype))
        pooled = model.audio_avg_pooler(projected.transpose(1, 2)).transpose(1, 2)
        unit_audio_embeds.append(pooled[0, :n_toks, :])

        consumed = first_consumed if u == 0 else regular_consumed
        buf = buf[consumed:]

    model.audio_past_key_values = None
    return unit_audio_embeds
