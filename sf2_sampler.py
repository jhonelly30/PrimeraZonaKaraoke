"""
PrimeraZonaKaraoke - Sampler de Instrumentos Reales SoundFont (.SF2)
Extrae y reproduce muestras PCM reales grabadas en estudio desde TimGM6mb.sf2:
- Acordeón real (preset 21)
- Trompeta / Metales reales (preset 56 / 61)
- Tuba real (preset 58)
- Guitarra Nylon / Steel / Overdrive reales (presets 24, 25, 29)
- Bajo Acústico / Eléctrico reales (presets 32, 33)
- Piano de Cola y Cuerdas reales (presets 0, 48)
- Baterías y Percusiones Latinas reales (bank 128: Kick, Snare, Hi-Hat, Conga, Güiro, Cowbell, Timbal)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from sf2utils.sf2parse import Sf2File

SF2_PATH = Path(__file__).resolve().parent / "models" / "TimGM6mb.sf2"

_SF2_INSTANCE: Optional[Sf2File] = None
_PRESET_MAP: Dict[Tuple[int, int], object] = {}
_NOTE_CACHE: Dict[Tuple[int, int, int, int], np.ndarray] = {}


def _get_sf2() -> Sf2File:
    global _SF2_INSTANCE
    if _SF2_INSTANCE is None:
        if not SF2_PATH.exists():
            raise FileNotFoundError(f"SoundFont no encontrado en {SF2_PATH}")
        f = open(SF2_PATH, "rb")
        _SF2_INSTANCE = Sf2File(f)
        for p in _SF2_INSTANCE.presets:
            if hasattr(p, "preset") and hasattr(p, "bank"):
                _PRESET_MAP[(int(p.bank), int(p.preset))] = p
    return _SF2_INSTANCE


def _find_sample_for_note(bank: int, preset: int, midi_note: int):
    _get_sf2()
    pr = _PRESET_MAP.get((bank, preset)) or _PRESET_MAP.get((0, preset))
    if pr is None:
        return None, 0

    for bag in pr.bags:
        kr = getattr(bag, "key_range", None)
        if kr is not None and not (kr[0] <= midi_note <= kr[1]):
            continue
        inst = getattr(bag, "instrument", None)
        if inst is None:
            continue
        for ibag in inst.bags:
            ikr = getattr(ibag, "key_range", None)
            if ikr is not None and not (ikr[0] <= midi_note <= ikr[1]):
                continue
            smp = getattr(ibag, "sample", None)
            if smp is not None:
                fine_tune = getattr(ibag, "fine_tuning", 0) or 0
                coarse_tune = getattr(ibag, "coarse_tuning", 0) or 0
                root_override = getattr(ibag, "overriding_root_key", None)
                root_key = root_override if (root_override is not None and root_override >= 0) else smp.original_pitch
                pitch_offset = (midi_note - root_key) + coarse_tune + (fine_tune / 100.0)
                return smp, pitch_offset
    return None, 0


def render_sf2_note(
    bank: int,
    preset: int,
    midi_note: int,
    duration_sec: float,
    target_sr: int = 44100,
    velocity: float = 0.85,
) -> np.ndarray:
    """
    Renderiza una nota real desde el SoundFont SF2 a mono float32 @ target_sr.
    """
    dur_q = max(50, int(round(duration_sec * 1000 / 25) * 25))  # cuantizar a 25ms para caché eficiente
    cache_key = (bank, preset, midi_note, dur_q)

    if cache_key not in _NOTE_CACHE:
        smp, pitch_offset = _find_sample_for_note(bank, preset, midi_note)
        n_out = max(64, int((dur_q / 1000.0) * target_sr))
        if smp is None:
            _NOTE_CACHE[cache_key] = np.zeros(n_out, dtype=np.float32)
        else:
            pcm = np.frombuffer(smp.raw_sample_data, dtype=np.int16).astype(np.float32) / 32768.0
            src_sr = float(smp.sample_rate or 44100)
            ratio = (src_sr / float(target_sr)) * (2.0 ** (pitch_offset / 12.0))

            s_loop = int(smp.start_loop or 0)
            e_loop = int(smp.end_loop or 0)
            has_loop = (bank != 128) and (e_loop > s_loop + 32) and (e_loop <= len(pcm))

            # Generar índices fuente con bucle limpio si es instrumento sostenido
            src_pos = np.arange(n_out, dtype=np.float64) * ratio
            if has_loop:
                loop_len = float(e_loop - s_loop)
                mask = src_pos >= e_loop
                src_pos[mask] = s_loop + np.mod(src_pos[mask] - s_loop, loop_len)
            else:
                src_pos = np.clip(src_pos, 0, len(pcm) - 1)

            wave = np.interp(src_pos, np.arange(len(pcm), dtype=np.float64), pcm).astype(np.float32)

            if not has_loop:
                max_valid = int((len(pcm) - 1) / max(1e-6, ratio))
                if max_valid < n_out:
                    wave[max_valid:] = 0.0

            # Envolvente suave de ataque y liberación para evitar clics
            att = min(int(target_sr * 0.008), n_out // 4)
            rel = min(int(target_sr * 0.045), n_out // 3)
            if att > 1:
                wave[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
            if rel > 1:
                wave[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)

            _NOTE_CACHE[cache_key] = wave

    return (_NOTE_CACHE[cache_key] * velocity).astype(np.float32)


def freq_to_midi(freq: float) -> int:
    if freq <= 20.0:
        return 36
    return int(round(69.0 + 12.0 * np.log2(freq / 440.0)))
