"""
PrimeraZonaKaraoke - Motor de Letras Sincronizadas
- Transcripción automática con timestamps por palabra (faster-whisper)
- Alineación automática de letras pegadas sobre segmentos vocales
- Importación y exportación LRC (estándar y mejorado palabra por palabra) y SRT
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional

_WHISPER_MODELS: Dict[str, object] = {}


def _get_whisper_model(model_size: str):
    from faster_whisper import WhisperModel

    if model_size not in _WHISPER_MODELS:
        _WHISPER_MODELS[model_size] = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
        )
    return _WHISPER_MODELS[model_size]


def _load_audio_16k_mono(audio_path: Path):
    import numpy as np
    import soundfile as sf
    from scipy import signal

    data, sr = sf.read(str(audio_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        g = np.gcd(sr, 16000)
        data = signal.resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    return data


def transcribe_lyrics(
    audio_path: Path,
    model_size: str = "base",
    language: Optional[str] = None,
) -> Dict:
    """
    Transcribe el audio y devuelve líneas con marcas de tiempo por línea y por palabra.
    """
    if model_size not in ("tiny", "base", "small"):
        model_size = "base"

    model = _get_whisper_model(model_size)
    audio_16k = _load_audio_16k_mono(audio_path)
    kwargs = {
        "word_timestamps": True,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 350},
    }
    if language and language != "auto":
        kwargs["language"] = language

    segments, info = model.transcribe(audio_16k, **kwargs)

    lines: List[Dict] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        words = []
        if seg.words:
            for w in seg.words:
                w_text = w.word.strip()
                if not w_text:
                    continue
                words.append({
                    "word": w_text,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                })

        if not words:
            # Fallback si no vinieron palabras individuales
            parts = text.split()
            dur = max(0.2, float(seg.end) - float(seg.start))
            step = dur / max(1, len(parts))
            for idx, p in enumerate(parts):
                words.append({
                    "word": p,
                    "start": round(float(seg.start) + idx * step, 3),
                    "end": round(float(seg.start) + (idx + 1) * step, 3),
                })

        lines.append({
            "id": uuid.uuid4().hex[:8],
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": text,
            "words": words,
        })

    return {
        "language": getattr(info, "language", language or "es"),
        "lines": lines,
    }


def align_plain_lyrics(
    raw_text: str,
    duration: float,
    vocal_segments: List[Dict[str, float]],
) -> List[Dict]:
    """
    Convierte texto plano de letra (una línea por verso) en líneas sincronizadas,
    distribuyéndolas sobre los segmentos vocales detectados.
    """
    text_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not text_lines:
        return []

    n = len(text_lines)
    if vocal_segments:
        # Construir timeline continuo de los segmentos vocales
        total_vocal = sum(max(0.5, s["end"] - s["start"]) for s in vocal_segments)
        slots: List[tuple[float, float]] = []
        # Mapear cada línea proporcionalmente
        seg_idx = 0
        seg_cursor = vocal_segments[0]["start"]
        avg_dur = total_vocal / n

        for _ in range(n):
            if seg_idx >= len(vocal_segments):
                last_end = slots[-1][1] if slots else 0.0
                slots.append((last_end, min(duration, last_end + avg_dur)))
                continue

            s_start = seg_cursor
            seg_end = vocal_segments[seg_idx]["end"]
            remaining_in_seg = seg_end - s_start
            if remaining_in_seg >= avg_dur * 0.6:
                e_time = min(seg_end, s_start + avg_dur)
                slots.append((s_start, e_time))
                seg_cursor = e_time
                if seg_end - seg_cursor < 0.35:
                    seg_idx += 1
                    if seg_idx < len(vocal_segments):
                        seg_cursor = vocal_segments[seg_idx]["start"]
            else:
                seg_idx += 1
                if seg_idx < len(vocal_segments):
                    s_start = vocal_segments[seg_idx]["start"]
                    e_time = min(vocal_segments[seg_idx]["end"], s_start + avg_dur)
                    slots.append((s_start, e_time))
                    seg_cursor = e_time
                else:
                    slots.append((s_start, min(duration, s_start + avg_dur)))
    else:
        usable_start = min(5.0, duration * 0.05)
        usable_end = max(usable_start + 1.0, duration * 0.95)
        step = (usable_end - usable_start) / n
        slots = [(usable_start + i * step, usable_start + (i + 1) * step - 0.1) for i in range(n)]

    result: List[Dict] = []
    for text, (start, end) in zip(text_lines, slots):
        start = round(max(0.0, start), 3)
        end = round(max(start + 0.4, end), 3)
        parts = text.split()
        w_step = (end - start) / max(1, len(parts))
        words = [
            {
                "word": w,
                "start": round(start + i * w_step, 3),
                "end": round(start + (i + 1) * w_step, 3),
            }
            for i, w in enumerate(parts)
        ]
        result.append({
            "id": uuid.uuid4().hex[:8],
            "start": start,
            "end": end,
            "text": text,
            "words": words,
        })

    return result


_LRC_LINE_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\](.*)$")
_LRC_WORD_RE = re.compile(r"<(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?>([^<]*)")


def _parse_ts(m: str, s: str, frac: Optional[str]) -> float:
    minutes = int(m)
    seconds = int(s)
    ms = 0.0
    if frac:
        if len(frac) == 1:
            ms = int(frac) * 0.1
        elif len(frac) == 2:
            ms = int(frac) * 0.01
        else:
            ms = int(frac[:3]) * 0.001
    return round(minutes * 60.0 + seconds + ms, 3)


def parse_lrc(lrc_text: str, default_duration: float = 240.0) -> List[Dict]:
    """Parsea un archivo .LRC (estándar o mejorado) a la estructura interna."""
    raw_entries: List[Dict] = []
    for raw_line in lrc_text.splitlines():
        raw_line = raw_line.strip()
        m = _LRC_LINE_RE.match(raw_line)
        if not m:
            continue
        start = _parse_ts(m.group(1), m.group(2), m.group(3))
        rest = m.group(4).strip()
        if not rest:
            continue

        word_matches = list(_LRC_WORD_RE.finditer(rest))
        if word_matches:
            words = []
            clean_parts = []
            for idx, wm in enumerate(word_matches):
                w_start = _parse_ts(wm.group(1), wm.group(2), wm.group(3))
                w_txt = wm.group(4).strip()
                if not w_txt:
                    continue
                clean_parts.append(w_txt)
                words.append({"word": w_txt, "start": w_start, "end": w_start + 0.35})
            for idx in range(len(words) - 1):
                words[idx]["end"] = max(words[idx]["start"] + 0.05, words[idx + 1]["start"])
            text = " ".join(clean_parts)
        else:
            text = re.sub(r"<[^>]+>", "", rest).strip()
            words = []

        raw_entries.append({
            "id": uuid.uuid4().hex[:8],
            "start": start,
            "end": start + 3.0,
            "text": text,
            "words": words,
        })

    raw_entries.sort(key=lambda x: x["start"])
    for i in range(len(raw_entries)):
        if i + 1 < len(raw_entries):
            raw_entries[i]["end"] = round(max(raw_entries[i]["start"] + 0.4, raw_entries[i + 1]["start"] - 0.08), 3)
        else:
            raw_entries[i]["end"] = round(min(default_duration, raw_entries[i]["start"] + 4.0), 3)

        if not raw_entries[i]["words"]:
            parts = raw_entries[i]["text"].split()
            dur = raw_entries[i]["end"] - raw_entries[i]["start"]
            step = dur / max(1, len(parts))
            raw_entries[i]["words"] = [
                {
                    "word": w,
                    "start": round(raw_entries[i]["start"] + idx * step, 3),
                    "end": round(raw_entries[i]["start"] + (idx + 1) * step, 3),
                }
                for idx, w in enumerate(parts)
            ]

    return raw_entries


def _fmt_lrc_ts(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:05.2f}"


def export_lrc(lines: List[Dict], enhanced: bool = True) -> str:
    out = ["[ti:PrimeraZonaKaraoke]", "[by:PrimeraZonaKaraoke Studio]"]
    for ln in lines:
        ts = _fmt_lrc_ts(float(ln["start"]))
        words = ln.get("words") or []
        if enhanced and words:
            w_str = " ".join(f"<{_fmt_lrc_ts(float(w['start']))}>{w['word']}" for w in words)
            out.append(f"[{ts}]{w_str}")
        else:
            out.append(f"[{ts}]{ln['text']}")
    return "\n".join(out) + "\n"


def _fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        ms = 999
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def export_srt(lines: List[Dict]) -> str:
    blocks = []
    for idx, ln in enumerate(lines, start=1):
        blocks.append(
            f"{idx}\n{_fmt_srt_ts(float(ln['start']))} --> {_fmt_srt_ts(float(ln['end']))}\n{ln['text']}\n"
        )
    return "\n".join(blocks)
