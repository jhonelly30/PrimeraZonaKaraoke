"""
PrimeraZonaKaraoke - Motor Musical de Covers con Instrumentación Real (SoundFont SF2)
Características:
1. Cuadratura (Beat-Grid Sync): detecta el primer tiempo fuerte para alinear
   toda la banda con la voz original.
2. Afinación (Key & Scale Quantization): detecta la tonalidad (Mayor/Menor) y
   cuantiza bajo y melodía a la escala exacta de la canción.
3. Instrumentos Reales (TimGM6mb.sf2): Acordeón real, Trompeta real, Metales reales,
   Tuba real, Guitarra Nylon/Steel/Overdrive reales, Piano de Cola, Cuerdas y Baterías reales.
4. Fraseo Legato: agrupa notas melódicas consecutivas iguales para que suenen naturales
   y expresivas (sin repetición robótica).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

import audio_engine
import sf2_sampler

GENRE_STYLES = {
    "original": {"label": "Original", "default_bpm": None},
    "cumbia_nortena": {"label": "Cumbia Norteña", "default_bpm": 96.0},
    "cumbia_texana": {"label": "Cumbia Texana", "default_bpm": 100.0},
    "cumbia_sonora": {"label": "Cumbia Sonora", "default_bpm": 98.0},
    "cumbia": {"label": "Cumbia Tropical", "default_bpm": 98.0},
    "banda": {"label": "Banda Sinaloense", "default_bpm": 112.0},
    "mariachi": {"label": "Mariachi / Ranchera", "default_bpm": 104.0},
    "latin_pop": {"label": "Latin Pop", "default_bpm": 108.0},
    "balada_pop": {"label": "Balada Pop", "default_bpm": 76.0},
    "reggaeton": {"label": "Reggaetón / Urbano", "default_bpm": 94.0},
    "salsa": {"label": "Salsa / Clave", "default_bpm": 106.0},
    "bachata": {"label": "Bachata", "default_bpm": 122.0},
    "rock": {"label": "Rock / Pop-Rock", "default_bpm": 116.0},
    "metal": {"label": "Hard Rock / Metal", "default_bpm": 134.0},
    "edm": {"label": "Electrónica / House", "default_bpm": 126.0},
    "synthwave": {"label": "Synthwave / 80s", "default_bpm": 114.0},
    "trap": {"label": "Trap / Hip-Hop 808", "default_bpm": 136.0},
    "jazz": {"label": "Jazz / Swing / Bossa", "default_bpm": 108.0},
    "acustico": {"label": "Acústico / Unplugged", "default_bpm": 88.0},
    "lofi": {"label": "Lo-Fi / Chillhop", "default_bpm": 80.0},
}

_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)
_MAJOR_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)


def estimate_bpm(wav_path: Path) -> float:
    data, sr = sf.read(str(wav_path), dtype="float32")
    mono = np.mean(data, axis=1) if data.ndim > 1 else data
    max_samples = sr * 60
    if len(mono) > max_samples:
        start = (len(mono) - max_samples) // 2
        mono = mono[start : start + max_samples]

    hop = 512
    n_frames = len(mono) // hop
    if n_frames < 100:
        return 100.0

    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    onset = onset - np.mean(onset)

    fps = sr / float(hop)
    min_lag = int(fps * 60.0 / 175.0)
    max_lag = int(fps * 60.0 / 65.0)
    corr = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]
    if max_lag >= len(corr):
        return 100.0

    best_lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
    bpm = 60.0 * fps / float(best_lag)
    while bpm < 75.0:
        bpm *= 2.0
    while bpm > 150.0:
        bpm /= 2.0
    return round(bpm, 1)


def detect_first_beat_offset(drums: np.ndarray, bass: np.ndarray, sr: int, bpm: float) -> float:
    mix = (np.mean(drums, axis=1) if drums.ndim > 1 else drums) + (
        np.mean(bass, axis=1) if bass.ndim > 1 else bass
    )
    mix = mix[: min(len(mix), sr * 25)]
    hop = 256
    n_frames = len(mix) // hop
    if n_frames < 20:
        return 0.0

    frames = mix[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    onset = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    fps = sr / float(hop)
    period = max(4, int(round((60.0 / max(40.0, bpm)) * fps)))

    best_phase = 0
    best_score = -1.0
    for phase in range(period):
        score = float(np.sum(onset[np.arange(phase, n_frames, period)]))
        if score > best_score:
            best_score = score
            best_phase = phase
    return round(best_phase / fps, 4)


def detect_musical_key(bass: np.ndarray, other: np.ndarray, sr: int) -> tuple[int, bool, List[int]]:
    b_m = np.mean(bass, axis=1) if bass.ndim > 1 else bass
    o_m = np.mean(other, axis=1) if other.ndim > 1 else other
    sig = b_m + o_m

    max_n = sr * 40
    if len(sig) > max_n:
        st = (len(sig) - max_n) // 2
        sig = sig[st : st + max_n]

    win_len = 8192
    hop = 4096
    if len(sig) < win_len:
        return 0, True, list(_MAJOR_INTERVALS)

    chroma = np.zeros(12, dtype=np.float32)
    hann = np.hanning(win_len).astype(np.float32)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    valid = (freqs >= 65.0) & (freqs <= 1400.0)
    midi_bins = np.round(69.0 + 12.0 * np.log2(freqs[valid] / 440.0)).astype(int) % 12

    for pos in range(0, len(sig) - win_len, hop):
        spec = np.abs(np.fft.rfft(sig[pos : pos + win_len] * hann))[valid]
        for pc in range(12):
            chroma[pc] += float(np.sum(spec[midi_bins == pc]))

    if np.sum(chroma) <= 1e-6:
        return 0, True, list(_MAJOR_INTERVALS)
    chroma /= np.linalg.norm(chroma) + 1e-8

    best_pc, best_maj, best_corr = 0, True, -999.0
    for pc in range(12):
        c_maj = float(np.corrcoef(chroma, np.roll(_MAJOR_PROFILE, pc))[0, 1])
        c_min = float(np.corrcoef(chroma, np.roll(_MINOR_PROFILE, pc))[0, 1])
        if c_maj > best_corr:
            best_corr, best_pc, best_maj = c_maj, pc, True
        if c_min > best_corr:
            best_corr, best_pc, best_maj = c_min, pc, False

    intervals = _MAJOR_INTERVALS if best_maj else _MINOR_INTERVALS
    return best_pc, best_maj, [(best_pc + iv) % 12 for iv in intervals]


def _quantize_midi_to_scale(freq: float, scale_pcs: List[int], min_midi: int, max_midi: int) -> int:
    if freq <= 20.0:
        return min_midi
    midi = 69.0 + 12.0 * np.log2(freq / 440.0)
    best_midi = round(midi)
    best_dist = 999.0
    for cand in range(int(midi) - 3, int(midi) + 4):
        if (cand % 12) in scale_pcs:
            d = abs(cand - midi)
            if d < best_dist:
                best_dist = d
                best_midi = cand
    while best_midi < min_midi:
        best_midi += 12
    while best_midi > max_midi:
        best_midi -= 12
    return int(best_midi)


def extract_musical_score(
    bass: np.ndarray,
    other: np.ndarray,
    sr: int,
    bpm: float,
    first_beat_sec: float,
    key_pc: int,
    is_major: bool,
    scale_pcs: List[int],
) -> tuple[List[Tuple[int, int, int]], List[Tuple[int, float, int]]]:
    """
    Extrae acordes en MIDI (root_midi, fifth_midi, third_midi) por pulso
    y eventos melódicos con fraseo legato: [(start_eighth_idx, energy, midi_note, dur_eighths)]
    """
    b_m = np.mean(bass, axis=1) if bass.ndim > 1 else bass
    o_m = np.mean(other, axis=1) if other.ndim > 1 else other

    spb = 60.0 / max(40.0, bpm)
    beat_samples = max(1024, int(spb * sr))
    eighth_samples = max(512, beat_samples // 2)
    offset_samples = int(first_beat_sec * sr)

    freqs_b = np.fft.rfftfreq(beat_samples, d=1.0 / sr)
    bass_mask = (freqs_b >= 45.0) & (freqs_b <= 210.0)
    win_b = np.hanning(beat_samples).astype(np.float32)

    default_root = 36 + key_pc
    while default_root < 33:
        default_root += 12

    chords: List[Tuple[int, int, int]] = []
    last_root = default_root
    pos = offset_samples
    while pos < len(b_m):
        end = min(len(b_m), pos + beat_samples)
        seg = np.zeros(beat_samples, dtype=np.float32)
        seg[: end - pos] = b_m[pos:end]
        spec = np.abs(np.fft.rfft(seg * win_b))
        if np.max(spec[bass_mask]) > 0.35:
            raw_f = float(freqs_b[np.argmax(spec * bass_mask)])
            root_m = _quantize_midi_to_scale(raw_f, scale_pcs, 33, 48)
            last_root = root_m
        else:
            root_m = last_root

        fifth_m = root_m + 7
        third_m = root_m + 12 + (4 if is_major else 3)
        chords.append((root_m, fifth_m, third_m))
        pos += beat_samples

    # Extraer melodía por corchea y agrupar notas repetidas (legato natural)
    freqs_m = np.fft.rfftfreq(eighth_samples, d=1.0 / sr)
    mel_mask = (freqs_m >= 210.0) & (freqs_m <= 1100.0)
    win_m = np.hanning(eighth_samples).astype(np.float32)
    rms_all = float(np.sqrt(np.mean(o_m ** 2))) + 1e-6

    raw_eighths: List[Tuple[int, float]] = []
    pos = offset_samples
    while pos < len(o_m):
        end = min(len(o_m), pos + eighth_samples)
        seg = np.zeros(eighth_samples, dtype=np.float32)
        seg[: end - pos] = o_m[pos:end]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        rel_en = min(1.0, seg_rms / (rms_all * 1.35))
        if seg_rms > rms_all * 0.25 and np.any(mel_mask):
            spec_m = np.abs(np.fft.rfft(seg * win_m))
            raw_f = float(freqs_m[np.argmax(spec_m * mel_mask)])
            m_note = _quantize_midi_to_scale(raw_f, scale_pcs, 57, 81)
            raw_eighths.append((m_note, rel_en))
        else:
            raw_eighths.append((-1, 0.0))
        pos += eighth_samples

    # Agrupar notas consecutivas iguales en una sola nota sostenida (máx 4 corcheas)
    melody_events: List[Tuple[int, float, int]] = []  # (midi_note, energy, dur_eighths)
    i = 0
    while i < len(raw_eighths):
        note, en = raw_eighths[i]
        if note < 0:
            melody_events.append((-1, 0.0, 1))
            i += 1
            continue
        dur = 1
        while i + dur < len(raw_eighths) and dur < 4 and raw_eighths[i + dur][0] == note:
            dur += 1
        melody_events.append((note, en, dur))
        for _ in range(dur - 1):
            melody_events.append((-1, 0.0, 0))
        i += dur

    return chords, melody_events


def parse_cover_prompt(prompt: str, base_style: str, base_bpm: float, orig_bpm: float) -> Dict:
    p = (prompt or "").lower().strip()
    opts = {
        "style": base_style,
        "target_bpm": float(base_bpm),
        "bass_mult": 1.0,
        "drum_mult": 1.0,
        "reverb_mix": 0.0,
        "drive": 0.0,
        "bright": False,
        "warm": False,
        "vocal_reverb": 0.0,
        "vocal_radio": False,
        "pitch_shift": 0.0,
    }
    if not p:
        return opts

    genre_map = [
        ("cumbia_nortena", ["cumbia norteña", "cumbia nortena", "norteña", "nortena", "acordeon", "acordeón"]),
        ("cumbia_texana", ["cumbia texana", "texana", "tejano", "tex-mex", "tex mex"]),
        ("cumbia_sonora", ["cumbia sonora", "sonora", "sonidera", "metales"]),
        ("cumbia", ["cumbia", "tropical", "villera"]),
        ("banda", ["banda", "sinaloense", "tambora", "tuba", "corrido"]),
        ("mariachi", ["mariachi", "ranchera", "huapango"]),
        ("latin_pop", ["latin pop", "pop latino"]),
        ("balada_pop", ["balada pop", "balada", "romantica", "romántica"]),
        ("reggaeton", ["reggaeton", "reggaetón", "urbano", "dembow", "perreo"]),
        ("salsa", ["salsa", "timba", "clave", "sonero"]),
        ("bachata", ["bachata", "dominicana"]),
        ("metal", ["metal", "heavy", "hard rock", "punk"]),
        ("rock", ["rock", "pop rock", "alternativo", "indie"]),
        ("synthwave", ["synthwave", "80s", "ochentas", "retro", "disco", "funk"]),
        ("edm", ["edm", "electronica", "electrónica", "house", "techno", "dance", "club"]),
        ("trap", ["trap", "hip hop", "hip-hop", "rap", "808"]),
        ("jazz", ["jazz", "swing", "bossa", "bossanova", "blues"]),
        ("acustico", ["acustico", "acústico", "unplugged", "guitarra acustica"]),
        ("lofi", ["lofi", "lo-fi", "chill", "relajado"]),
    ]
    for g_id, kws in genre_map:
        if any(k in p for k in kws):
            opts["style"] = g_id
            break

    m_bpm = re.search(r"(\d{2,3})\s*bpm", p) or re.search(r"\ba\s+(\d{2,3})\b", p)
    if m_bpm:
        val = float(m_bpm.group(1))
        if 55 <= val <= 190:
            opts["target_bpm"] = val
    elif any(k in p for k in ["muy rapido", "muy rápido", "acelerado", "doble tiempo"]):
        opts["target_bpm"] = min(160.0, orig_bpm * 1.25)
    elif any(k in p for k in ["mas rapido", "más rápido", "rapido", "rápido", "alegre"]):
        opts["target_bpm"] = min(155.0, orig_bpm * 1.14)
    elif any(k in p for k in ["muy lento", "super lento", "súper lento"]):
        opts["target_bpm"] = max(62.0, orig_bpm * 0.78)
    elif any(k in p for k in ["lento", "despacio", "suave", "pausado"]):
        opts["target_bpm"] = max(65.0, orig_bpm * 0.88)

    if any(k in p for k in ["mucho bajo", "bajo potente", "bajo fuerte", "mas bajo", "más bajo"]):
        opts["bass_mult"] = 1.45
    elif any(k in p for k in ["sin bajo", "poco bajo", "menos bajo"]):
        opts["bass_mult"] = 0.45

    if any(k in p for k in ["mucha bateria", "mucha batería", "bateria fuerte", "batería fuerte", "mas ritmo", "más ritmo"]):
        opts["drum_mult"] = 1.35
    elif any(k in p for k in ["bateria suave", "batería suave", "poca bateria", "poca batería"]):
        opts["drum_mult"] = 0.55
    elif "sin bateria" in p or "sin batería" in p:
        opts["drum_mult"] = 0.0

    if any(k in p for k in ["eco", "reverb", "espacial", "catedral", "estadio", "en vivo"]):
        opts["reverb_mix"] = 0.30
        opts["vocal_reverb"] = 0.24
    if any(k in p for k in ["distorsion", "distorsión", "pesada", "overdrive", "saturado"]):
        opts["drive"] = 0.85
    if any(k in p for k in ["brillante", "cristalino", "agudo"]):
        opts["bright"] = True
    if any(k in p for k in ["calido", "cálido", "oscuro", "vintage"]):
        opts["warm"] = True
    if any(k in p for k in ["voz radio", "telefono", "teléfono", "megafono"]):
        opts["vocal_radio"] = True
    if any(k in p for k in ["voz con eco", "eco en la voz", "voz espacial"]):
        opts["vocal_reverb"] = 0.35

    m_pitch = re.search(r"([+-]?\d)\s*(?:semitono|tono)", p)
    if m_pitch:
        opts["pitch_shift"] = max(-6.0, min(6.0, float(m_pitch.group(1))))
    elif any(k in p for k in ["mas agudo", "más agudo", "sube el tono"]):
        opts["pitch_shift"] = 2.0
    elif any(k in p for k in ["mas grave", "más grave", "baja el tono"]):
        opts["pitch_shift"] = -2.0

    return opts


def _place_hit(buf: np.ndarray, hit: np.ndarray, pos: int, gain: float = 1.0) -> None:
    if pos >= len(buf) or pos < 0:
        return
    end = min(len(buf), pos + len(hit))
    buf[pos:end] += hit[: end - pos] * gain


def reorchestrate_genre_sf2(
    style: str,
    bpm: float,
    first_beat_sec: float,
    total_samples: int,
    sr: int,
    chords: List[Tuple[int, int, int]],
    melody: List[Tuple[int, float, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Re-orquesta la canción usando muestras PCM reales de TimGM6mb.sf2.
    """
    drums_m = np.zeros(total_samples, dtype=np.float32)
    bass_m = np.zeros(total_samples, dtype=np.float32)
    inst_l = np.zeros(total_samples, dtype=np.float32)
    inst_r = np.zeros(total_samples, dtype=np.float32)
    sidechain = np.ones(total_samples, dtype=np.float32)

    spb = 60.0 / max(40.0, bpm)
    step_sec = spb / 4.0
    step_samples = max(1, int(step_sec * sr))
    offset_samples = int(first_beat_sec * sr)

    # Selección de kit de batería real (bank 128)
    drum_kit = 0  # Standard
    if style in ("rock", "metal", "cumbia_texana"):
        drum_kit = 16  # Power
    elif style in ("banda", "balada_pop", "mariachi"):
        drum_kit = 8   # Room
    elif style in ("reggaeton", "trap", "lofi"):
        drum_kit = 25  # TR-808
    elif style in ("edm", "synthwave"):
        drum_kit = 24  # Electronic
    elif style == "jazz":
        drum_kit = 32  # Jazz
    elif style == "acustico":
        drum_kit = 40  # Brush

    kick = sf2_sampler.render_sf2_note(128, drum_kit, 36, 0.35, sr, 0.92)
    snare = sf2_sampler.render_sf2_note(128, drum_kit, 38, 0.25, sr, 0.80)
    hat = sf2_sampler.render_sf2_note(128, drum_kit, 42, 0.14, sr, 0.55)
    open_hat = sf2_sampler.render_sf2_note(128, drum_kit, 46, 0.28, sr, 0.55)
    guiro = sf2_sampler.render_sf2_note(128, 0, 74, 0.18, sr, 0.65)
    cowbell = sf2_sampler.render_sf2_note(128, 0, 56, 0.18, sr, 0.52)
    conga_hi = sf2_sampler.render_sf2_note(128, 0, 63, 0.22, sr, 0.62)
    conga_lo = sf2_sampler.render_sf2_note(128, 0, 64, 0.22, sr, 0.62)

    patterns = {
        "cumbia_nortena": {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [], "conga": []},
        "cumbia_texana":  {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [0, 2, 4, 6, 8, 10, 12, 14], "cowbell": [], "conga": [6, 14]},
        "cumbia_sonora":  {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [0, 4, 8, 12], "conga": [3, 6, 11, 14]},
        "cumbia":         {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [], "conga": [6, 14]},
        "banda":          {"kick": [0, 8], "snare": [4, 6, 12, 14], "hat": [2, 6, 10, 14], "guiro": [], "cowbell": [], "conga": []},
        "mariachi":       {"kick": [0, 8], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 4, 8, 12], "cowbell": [], "conga": []},
        "latin_pop":      {"kick": [0, 6, 8, 14], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [2, 6, 10, 14], "cowbell": [], "conga": [6, 14]},
        "balada_pop":     {"kick": [0, 8], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "reggaeton":      {"kick": [0, 4, 8, 12], "snare": [3, 6, 11, 14], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "salsa":          {"kick": [0, 6, 8, 14], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 4, 8, 12], "cowbell": [0, 3, 6, 10, 12], "conga": [3, 7, 11, 15]},
        "bachata":        {"kick": [0, 4, 8, 12], "snare": [6, 14], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [0, 2, 4, 6, 8, 10, 12, 14], "cowbell": [], "conga": [3, 7, 11, 15]},
        "rock":           {"kick": [0, 6, 8, 10], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "metal":          {"kick": [0, 2, 4, 6, 8, 10, 12, 14], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "edm":            {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [], "cowbell": [], "conga": []},
        "synthwave":      {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "trap":           {"kick": [0, 7, 10], "snare": [8], "hat": [0, 1, 2, 4, 6, 8, 9, 10, 12, 13, 14, 15], "guiro": [], "cowbell": [], "conga": []},
        "jazz":           {"kick": [0, 10], "snare": [4, 12], "hat": [0, 4, 7, 8, 12, 15], "guiro": [], "cowbell": [], "conga": []},
        "acustico":       {"kick": [0, 6, 8], "snare": [4, 12], "hat": [0, 4, 8, 12], "guiro": [2, 10], "cowbell": [], "conga": []},
        "lofi":           {"kick": [0, 7, 10], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
    }

    # Instrumentos reales SF2 por género: (lead_preset, bass_preset, chord_preset)
    genre_presets = {
        "cumbia_nortena": (21, 33, 25),  # Accordion, Fingered Bass, Steel Guitar (Bajo Sexto)
        "cumbia_texana":  (21, 33, 61),  # Accordion, Fingered Bass, Brass
        "cumbia_sonora":  (56, 33, 0),   # Solo Trumpet, Fingered Bass, Piano
        "cumbia":         (0, 33, 61),   # Piano, Fingered Bass, Brass
        "banda":          (56, 58, 61),  # Solo Trumpet, Tuba, Brass
        "mariachi":       (56, 32, 24),  # Solo Trumpet, Acoustic Bass, Nylon Guitar
        "latin_pop":      (0, 33, 24),   # Piano, Fingered Bass, Nylon Guitar
        "balada_pop":     (0, 33, 48),   # Piano, Fingered Bass, Strings
        "reggaeton":      (61, 33, 48),  # Brass/Pluck, Fingered Bass, Strings
        "salsa":          (61, 33, 0),   # Brass, Fingered Bass, Piano Montuno
        "bachata":        (24, 33, 25),  # Nylon Requinto, Fingered Bass, Steel Guitar
        "rock":           (29, 33, 29),  # Overdrive Guitar
        "metal":          (29, 33, 29),  # Overdrive Guitar
        "edm":            (81, 33, 48),  # Synth Lead, Bass, Strings
        "synthwave":      (81, 33, 48),  # Synth Lead, Bass, Strings
        "trap":           (0, 33, 48),   # Piano, Bass, Strings
        "jazz":           (65, 32, 0),   # Alto Sax, Acoustic Bass, Piano
        "acustico":       (24, 32, 25),  # Nylon Guitar, Acoustic Bass, Steel Guitar
        "lofi":           (0, 32, 48),   # Piano, Acoustic Bass, Strings
    }
    lead_preset, bass_preset, chord_preset = genre_presets.get(style, (0, 33, 48))

    pat = patterns.get(style, patterns["rock"])
    duck_len = min(int(sr * 0.18), total_samples)
    duck_curve = 1.0 - 0.50 * np.exp(-np.linspace(0, 1, duck_len, dtype=np.float32) * 5.0)

    total_16ths = max(0, (total_samples - offset_samples) // step_samples)
    for i in range(total_16ths):
        step16 = i % 16
        beat_idx = min(len(chords) - 1, i // 4)
        eighth_idx = min(len(melody) - 1, i // 2)
        root_m, fifth_m, third_m = chords[beat_idx]
        mel_midi, mel_en, mel_dur_8ths = melody[eighth_idx]
        pos = offset_samples + i * step_samples

        # 1. Batería & Percusión real SF2
        if step16 in pat["kick"]:
            _place_hit(drums_m, kick, pos, 0.92 if style not in ("balada_pop", "jazz") else 0.65)
            end_d = min(total_samples, pos + duck_len)
            sidechain[pos:end_d] = np.minimum(sidechain[pos:end_d], duck_curve[: end_d - pos])
        if step16 in pat["snare"]:
            _place_hit(drums_m, snare, pos, 0.78 if style not in ("acustico", "balada_pop") else 0.50)
        if step16 in pat["hat"]:
            h_use = open_hat if (style in ("jazz", "edm") and step16 in (7, 14)) else hat
            _place_hit(drums_m, h_use, pos, 0.55 if style != "lofi" else 0.35)
        if step16 in pat["guiro"]:
            _place_hit(drums_m, guiro, pos, 0.70)
        if step16 in pat["cowbell"]:
            _place_hit(drums_m, cowbell, pos, 0.55)
        if step16 in pat["conga"]:
            _place_hit(drums_m, conga_hi if step16 % 4 == 3 else conga_lo, pos, 0.65)

        # 2. Instrumento Líder Real tocando la melodía con fraseo legato
        if i % 2 == 0 and mel_midi > 0 and mel_dur_8ths > 0 and mel_en > 0.12:
            dur_sec = step_sec * 2.0 * mel_dur_8ths * 0.95
            lead_w = sf2_sampler.render_sf2_note(0, lead_preset, mel_midi, dur_sec, sr, 0.75 * mel_en)
            _place_hit(inst_l, lead_w, pos, 0.85)
            _place_hit(inst_r, lead_w, pos, 0.72)

        # 3. Bajo Real SF2 (Tuba, Contrabajo o Bajo Eléctrico)
        if style in ("cumbia_nortena", "banda", "mariachi"):
            if step16 == 0:
                _place_hit(bass_m, sf2_sampler.render_sf2_note(0, bass_preset, root_m, spb * 0.85, sr, 0.88), pos, 1.0)
            elif step16 == 8:
                _place_hit(bass_m, sf2_sampler.render_sf2_note(0, bass_preset, fifth_m, spb * 0.85, sr, 0.80), pos, 1.0)
        elif style in ("cumbia_texana", "cumbia_sonora", "cumbia", "salsa", "bachata", "latin_pop"):
            if step16 in (0, 6, 8, 14):
                m_b = root_m if step16 in (0, 8) else fifth_m
                _place_hit(bass_m, sf2_sampler.render_sf2_note(0, bass_preset, m_b, step_sec * 2.5, sr, 0.85), pos, 1.0)
        else:
            if step16 in (0, 8):
                _place_hit(bass_m, sf2_sampler.render_sf2_note(0, bass_preset, root_m, spb * 0.9, sr, 0.82), pos, 1.0)

        # 4. Acompañamiento armónico real SF2 (Bajo sexto / Piano / Cuerdas / Metales)
        if style in ("cumbia_nortena", "mariachi", "acustico", "bachata"):
            if step16 in (2, 6, 10, 14):
                for cm in (root_m + 12, third_m, fifth_m + 12):
                    w_c = sf2_sampler.render_sf2_note(0, chord_preset, cm, 0.22, sr, 0.38)
                    _place_hit(inst_r, w_c, pos, 1.0)
        elif style in ("cumbia_texana", "cumbia_sonora", "banda", "salsa", "cumbia"):
            if step16 in (2, 6, 10, 14):
                for cm in (third_m, fifth_m + 12):
                    w_c = sf2_sampler.render_sf2_note(0, chord_preset, cm, 0.22, sr, 0.36)
                    _place_hit(inst_l, w_c, pos, 0.8)
                    _place_hit(inst_r, w_c, pos, 0.8)
        elif style in ("balada_pop", "lofi", "edm", "synthwave"):
            if step16 == 0:
                for cm in (root_m + 12, third_m, fifth_m + 12):
                    w_pad = sf2_sampler.render_sf2_note(0, chord_preset, cm, spb * 1.9, sr, 0.30)
                    _place_hit(inst_l, w_pad, pos, 0.9)
                    _place_hit(inst_r, w_pad, pos, 0.9)

    drums_stereo = np.stack([drums_m, drums_m], axis=1)
    bass_stereo = np.stack([bass_m, bass_m], axis=1)
    inst_stereo = np.stack([inst_l, inst_r], axis=1)
    return (
        np.clip(drums_stereo, -0.98, 0.98).astype(np.float32),
        np.clip(bass_stereo, -0.98, 0.98).astype(np.float32),
        np.clip(inst_stereo, -0.98, 0.98).astype(np.float32),
        sidechain,
    )


def _humanized_drum_loop_wav(
    style: str,
    bpm: float,
    sr: int,
) -> np.ndarray:
    """
    Construye un loop de batería real de 4 compases (4/4) usando muestras PCM reales (TimGM6mb.sf2),
    con variación humana de intensidad, notas fantasma, fill en el compás 4 y ambiente de sala.
    """
    spb = 60.0 / max(40.0, bpm)
    step_sec = spb / 4.0
    step_samples = max(1, int(round(step_sec * sr)))
    loop_steps = 64  # 4 compases de 16 semicorcheas
    loop_len = loop_steps * step_samples
    buf = np.zeros(loop_len + sr, dtype=np.float32)

    drum_kit = 0
    if style in ("rock", "metal", "cumbia_texana"):
        drum_kit = 16
    elif style in ("banda", "balada_pop", "mariachi"):
        drum_kit = 8
    elif style in ("reggaeton", "trap", "lofi"):
        drum_kit = 25
    elif style in ("edm", "synthwave"):
        drum_kit = 24
    elif style == "jazz":
        drum_kit = 32
    elif style == "acustico":
        drum_kit = 40

    kick = sf2_sampler.render_sf2_note(128, drum_kit, 36, 0.35, sr, 0.95)
    snare = sf2_sampler.render_sf2_note(128, drum_kit, 38, 0.25, sr, 0.85)
    rim = sf2_sampler.render_sf2_note(128, drum_kit, 37, 0.15, sr, 0.65)
    hat = sf2_sampler.render_sf2_note(128, drum_kit, 42, 0.14, sr, 0.58)
    open_hat = sf2_sampler.render_sf2_note(128, drum_kit, 46, 0.28, sr, 0.58)
    tom_hi = sf2_sampler.render_sf2_note(128, drum_kit, 48, 0.28, sr, 0.72)
    tom_lo = sf2_sampler.render_sf2_note(128, drum_kit, 45, 0.32, sr, 0.75)
    crash = sf2_sampler.render_sf2_note(128, drum_kit, 49, 0.85, sr, 0.52)
    guiro = sf2_sampler.render_sf2_note(128, 0, 74, 0.18, sr, 0.68)
    cowbell = sf2_sampler.render_sf2_note(128, 0, 56, 0.18, sr, 0.54)
    conga_hi = sf2_sampler.render_sf2_note(128, 0, 63, 0.22, sr, 0.66)
    conga_lo = sf2_sampler.render_sf2_note(128, 0, 64, 0.22, sr, 0.66)

    patterns = {
        "cumbia_nortena": {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [], "conga": []},
        "cumbia_texana":  {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [0, 2, 4, 6, 8, 10, 12, 14], "cowbell": [], "conga": [6, 14]},
        "cumbia_sonora":  {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [0, 4, 8, 12], "conga": [3, 6, 11, 14]},
        "cumbia":         {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [], "guiro": [0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15], "cowbell": [], "conga": [6, 14]},
        "banda":          {"kick": [0, 8], "snare": [4, 6, 12, 14], "hat": [2, 6, 10, 14], "guiro": [], "cowbell": [], "conga": []},
        "mariachi":       {"kick": [0, 8], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 4, 8, 12], "cowbell": [], "conga": []},
        "latin_pop":      {"kick": [0, 6, 8, 14], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [2, 6, 10, 14], "cowbell": [], "conga": [6, 14]},
        "balada_pop":     {"kick": [0, 8], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "reggaeton":      {"kick": [0, 4, 8, 12], "snare": [3, 6, 11, 14], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "salsa":          {"kick": [0, 6, 8, 14], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [0, 4, 8, 12], "cowbell": [0, 3, 6, 10, 12], "conga": [3, 7, 11, 15]},
        "bachata":        {"kick": [0, 4, 8, 12], "snare": [6, 14], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [0, 2, 4, 6, 8, 10, 12, 14], "cowbell": [], "conga": [3, 7, 11, 15]},
        "rock":           {"kick": [0, 6, 8, 10], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "metal":          {"kick": [0, 2, 4, 6, 8, 10, 12, 14], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "edm":            {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [2, 6, 10, 14], "guiro": [], "cowbell": [], "conga": []},
        "synthwave":      {"kick": [0, 4, 8, 12], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
        "trap":           {"kick": [0, 7, 10], "snare": [8], "hat": [0, 1, 2, 4, 6, 8, 9, 10, 12, 13, 14, 15], "guiro": [], "cowbell": [], "conga": []},
        "jazz":           {"kick": [0, 10], "snare": [4, 12], "hat": [0, 4, 7, 8, 12, 15], "guiro": [], "cowbell": [], "conga": []},
        "acustico":       {"kick": [0, 6, 8], "snare": [4, 12], "hat": [0, 4, 8, 12], "guiro": [2, 10], "cowbell": [], "conga": []},
        "lofi":           {"kick": [0, 7, 10], "snare": [4, 12], "hat": [0, 2, 4, 6, 8, 10, 12, 14], "guiro": [], "cowbell": [], "conga": []},
    }
    pat = patterns.get(style, patterns["rock"])
    rng = np.random.default_rng(123)

    for i in range(loop_steps):
        bar = i // 16
        step16 = i % 16
        pos = i * step_samples
        human_v = float(rng.uniform(0.92, 1.06))

        if i == 0:
            _place_hit(buf, crash, pos, 0.75)

        if step16 in pat["kick"]:
            _place_hit(buf, kick, pos, 0.92 * human_v)
        if step16 in pat["snare"]:
            _place_hit(buf, snare, pos, 0.80 * human_v)
        elif style in ("cumbia_nortena", "cumbia_texana", "rock", "latin_pop") and step16 == 15 and bar == 1:
            _place_hit(buf, rim, pos, 0.40)

        if step16 in pat["hat"]:
            h_use = open_hat if (style in ("jazz", "edm") and step16 in (7, 14)) else hat
            _place_hit(buf, h_use, pos, 0.56 * human_v)
        if step16 in pat["guiro"]:
            _place_hit(buf, guiro, pos, 0.68 * human_v)
        if step16 in pat["cowbell"]:
            _place_hit(buf, cowbell, pos, 0.54 * human_v)
        if step16 in pat["conga"]:
            _place_hit(buf, conga_hi if step16 % 4 == 3 else conga_lo, pos, 0.65 * human_v)

        # Fill natural en los últimos 2 tiempos del compás 4
        if bar == 3 and step16 in (10, 12, 14):
            _place_hit(buf, tom_hi if step16 == 10 else tom_lo, pos, 0.68)

    loop_mono = buf[:loop_len]
    # Ambiente de sala + pegada cálida
    loop_stereo = np.stack([loop_mono, loop_mono], axis=1)
    loop_stereo = _apply_simple_reverb(loop_stereo, sr, mix=0.14, delay_ms=28.0)
    return np.clip(np.tanh(loop_stereo * 1.15), -0.98, 0.98).astype(np.float32)


def tile_custom_loop_to_track(
    loop_wav_path: Path,
    target_bpm: float,
    first_beat_sec: float,
    total_samples: int,
    sr: int,
) -> np.ndarray:
    """
    Carga un loop de batería real subido por el usuario, lo ajusta al BPM destino,
    alinea su primer golpe al `first_beat_sec` de la canción y lo repite en toda la pista.
    """
    loop_bpm = estimate_bpm(loop_wav_path)
    tempo_ratio = max(0.55, min(1.80, float(target_bpm) / max(40.0, loop_bpm)))
    tmp_stretched = loop_wav_path.with_name("_loop_stretched.wav")
    try:
        _time_pitch_wav(loop_wav_path, tmp_stretched, tempo_ratio, 0.0)
        loop_data, l_sr = sf.read(str(tmp_stretched), dtype="float32")
    finally:
        tmp_stretched.unlink(missing_ok=True)

    if loop_data.ndim == 1:
        loop_data = np.stack([loop_data, loop_data], axis=1)

    loop_offset_sec = detect_first_beat_offset(loop_data, loop_data, l_sr, target_bpm)
    l_start = min(len(loop_data) - 1, int(loop_offset_sec * l_sr))
    aligned_loop = loop_data[l_start:]
    if len(aligned_loop) < int(0.4 * sr):
        aligned_loop = loop_data

    out = np.zeros((total_samples, 2), dtype=np.float32)
    track_offset = int(first_beat_sec * sr)
    pos = track_offset
    l_len = len(aligned_loop)
    while pos < total_samples:
        end = min(total_samples, pos + l_len)
        out[pos:end] = aligned_loop[: end - pos]
        pos += l_len
    return out


def _apply_simple_reverb(audio: np.ndarray, sr: int, mix: float = 0.22, delay_ms: float = 42.0) -> np.ndarray:
    if mix <= 0.01:
        return audio
    d1 = int(sr * delay_ms / 1000.0)
    d2 = int(sr * (delay_ms * 1.63) / 1000.0)
    d3 = int(sr * (delay_ms * 2.31) / 1000.0)
    out = audio.copy()
    if d1 < len(audio):
        out[d1:] += audio[:-d1] * (mix * 0.65)
    if d2 < len(audio):
        out[d2:] += audio[:-d2] * (mix * 0.42)
    if d3 < len(audio):
        out[d3:] += audio[:-d3] * (mix * 0.25)
    return np.clip(out, -0.98, 0.98)


def _time_pitch_wav(in_wav: Path, out_wav: Path, tempo_ratio: float, pitch_semitones: float = 0.0) -> None:
    if abs(tempo_ratio - 1.0) <= 0.01 and abs(pitch_semitones) <= 0.05:
        data, sr = sf.read(str(in_wav), dtype="float32")
        sf.write(str(out_wav), data, sr, subtype="PCM_16")
        return
    pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
    audio_engine.run_ffmpeg([
        "-i", str(in_wav),
        "-af", f"rubberband=tempo={tempo_ratio:.6f}:pitch={pitch_ratio:.6f}",
        "-acodec", "pcm_s16le",
        str(out_wav),
    ])


def _process_stems_arrangement(
    stems_dir: Path,
    out_dir: Path,
    style: str,
    orig_bpm: float,
    target_bpm: float,
    replace_drums: bool,
    intensity: float,
    custom_prompt: str,
    slice_range: Tuple[float, float] | None = None,
    custom_loop_path: Path | None = None,
) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_opts = parse_cover_prompt(custom_prompt, style, target_bpm, orig_bpm)
    eff_style = p_opts["style"]
    eff_bpm = p_opts["target_bpm"]
    tempo_ratio = max(0.65, min(1.45, float(eff_bpm) / max(40.0, float(orig_bpm))))

    for name in ("vocals", "backing", "drums", "bass", "guitar", "other"):
        src = stems_dir / f"{name}.wav"
        dst = out_dir / f"{name}.wav"
        if not src.exists():
            continue
        if slice_range is not None:
            data, sr = sf.read(str(src), dtype="float32")
            s_idx = min(len(data), int(slice_range[0] * sr))
            e_idx = min(len(data), int(slice_range[1] * sr))
            tmp_slice = out_dir / f"_slice_{name}.wav"
            sf.write(str(tmp_slice), data[s_idx:e_idx], sr, subtype="PCM_16")
            _time_pitch_wav(tmp_slice, dst, tempo_ratio, p_opts["pitch_shift"])
            tmp_slice.unlink(missing_ok=True)
        else:
            _time_pitch_wav(src, dst, tempo_ratio, p_opts["pitch_shift"])

    vocals, sr = sf.read(str(out_dir / "vocals.wav"), dtype="float32")
    bass, _ = sf.read(str(out_dir / "bass.wav"), dtype="float32")
    other, _ = sf.read(str(out_dir / "other.wav"), dtype="float32")
    orig_drums, _ = sf.read(str(out_dir / "drums.wav"), dtype="float32")
    guitar_path = out_dir / "guitar.wav"
    guitar = sf.read(str(guitar_path), dtype="float32")[0] if guitar_path.exists() else None
    n_samples = len(other)

    if p_opts["vocal_radio"]:
        sos_bp = signal.butter(3, [450.0, 3200.0], btype="bandpass", fs=sr, output="sos")
        vocals = np.tanh(signal.sosfiltfilt(sos_bp, vocals, axis=0) * 1.8) * 0.85
    if p_opts["vocal_reverb"] > 0.01:
        vocals = _apply_simple_reverb(vocals, sr, mix=p_opts["vocal_reverb"], delay_ms=65.0)
    sf.write(str(out_dir / "vocals.wav"), np.clip(vocals, -0.98, 0.98), sr, subtype="PCM_16")

    if eff_style == "original" and not custom_prompt.strip():
        return {
            "style": eff_style,
            "target_bpm": round(eff_bpm, 1),
            "tempo_ratio": round(tempo_ratio, 4),
            "duration": round(n_samples / float(sr), 3),
        }

    first_beat_sec = detect_first_beat_offset(orig_drums, bass, sr, eff_bpm)
    key_pc, is_major, scale_pcs = detect_musical_key(bass, other, sr)
    chords, melody = extract_musical_score(bass, other, sr, eff_bpm, first_beat_sec, key_pc, is_major, scale_pcs)

    synth_drums, synth_bass, synth_inst, sidechain = reorchestrate_genre_sf2(
        eff_style, eff_bpm, first_beat_sec, n_samples, sr, chords, melody
    )

    # Usar loop de batería real subido por el usuario o loop humanizado de 4 compases del género
    if custom_loop_path is not None and custom_loop_path.exists():
        synth_drums = tile_custom_loop_to_track(custom_loop_path, eff_bpm, first_beat_sec, n_samples, sr)
    elif eff_style != "original":
        loop_4bar = _humanized_drum_loop_wav(eff_style, eff_bpm, sr)
        tiled = np.zeros((n_samples, 2), dtype=np.float32)
        pos_l = int(first_beat_sec * sr)
        l_len = len(loop_4bar)
        while pos_l < n_samples:
            end_l = min(n_samples, pos_l + l_len)
            tiled[pos_l:end_l] = loop_4bar[: end_l - pos_l]
            pos_l += l_len
        synth_drums = tiled

    if eff_style == "original":
        new_drums = orig_drums * p_opts["drum_mult"]
        new_bass = bass
        new_other = other
    else:
        # MODO REMIX: reemplaza/refuerza la batería y el bajo con la base del género
        # en cuadratura y afinación, conservando la esencia melódica de guitar y other.
        if replace_drums:
            new_drums = (synth_drums * intensity + orig_drums * (1.0 - intensity) * 0.15) * p_opts["drum_mult"]
        else:
            new_drums = (orig_drums * 0.55 + synth_drums * intensity * 0.88) * p_opts["drum_mult"]

        new_bass = bass * max(0.15, 1.0 - 0.75 * intensity) + synth_bass * (0.95 * intensity)
        new_other = other.copy()

        # Moldeado rítmico y tímbrico del Remix sobre los instrumentos originales (sin tapar su esencia)
        if eff_style in ("reggaeton", "edm", "trap", "cumbia_sonora", "cumbia_texana"):
            sc = (1.0 - intensity * 0.50) + (intensity * 0.50) * sidechain[:, None]
            new_other = new_other * sc
            if guitar is not None:
                guitar = guitar * sc
        elif eff_style in ("rock", "metal"):
            drive = 1.1 if eff_style == "rock" else 1.8
            if guitar is not None:
                guitar = np.tanh(guitar * (1.0 + drive * intensity)) * 0.88
            new_bass = np.tanh(new_bass * (1.0 + 0.7 * intensity))
        elif eff_style == "lofi":
            sos_lp = signal.butter(2, 3400.0, btype="lowpass", fs=sr, output="sos")
            new_other = signal.sosfiltfilt(sos_lp, new_other, axis=0)
            if guitar is not None:
                guitar = signal.sosfiltfilt(sos_lp, guitar, axis=0)
            new_other = _apply_simple_reverb(new_other, sr, mix=0.22, delay_ms=48.0)
        elif eff_style in ("balada_pop", "mariachi", "cumbia_nortena"):
            new_other = _apply_simple_reverb(new_other, sr, mix=0.18, delay_ms=38.0)

    new_bass = np.tanh(new_bass * p_opts["bass_mult"])
    if p_opts["drive"] > 0.01:
        new_other = np.tanh(new_other * (1.0 + p_opts["drive"] * 2.0)) * 0.85
        if guitar is not None:
            guitar = np.tanh(guitar * (1.0 + p_opts["drive"] * 2.0)) * 0.85
    if p_opts["warm"]:
        sos_lp = signal.butter(2, 3800.0, btype="lowpass", fs=sr, output="sos")
        new_other = signal.sosfiltfilt(sos_lp, new_other, axis=0)
    if p_opts["bright"]:
        sos_hp = signal.butter(2, 300.0, btype="highpass", fs=sr, output="sos")
        new_other = signal.sosfiltfilt(sos_hp, new_other, axis=0)
    if p_opts["reverb_mix"] > 0.01:
        new_other = _apply_simple_reverb(new_other, sr, mix=p_opts["reverb_mix"], delay_ms=58.0)

    sf.write(str(out_dir / "drums.wav"), np.clip(new_drums, -0.98, 0.98), sr, subtype="PCM_16")
    sf.write(str(out_dir / "bass.wav"), np.clip(new_bass, -0.98, 0.98), sr, subtype="PCM_16")
    sf.write(str(out_dir / "other.wav"), np.clip(new_other, -0.98, 0.98), sr, subtype="PCM_16")
    if guitar is not None:
        sf.write(str(guitar_path), np.clip(guitar, -0.98, 0.98), sr, subtype="PCM_16")

    return {
        "style": eff_style,
        "target_bpm": round(eff_bpm, 1),
        "tempo_ratio": round(tempo_ratio, 4),
        "duration": round(n_samples / float(sr), 3),
    }


def generate_cover_preview(
    stems_dir: Path,
    preview_dir: Path,
    style: str,
    orig_bpm: float,
    target_bpm: float,
    replace_drums: bool,
    intensity: float,
    custom_prompt: str,
    gains: Dict[str, float],
    total_duration: float,
) -> Dict:
    start_sec = min(max(0.0, total_duration * 0.25), max(0.0, total_duration - 15.0))
    end_sec = min(total_duration, start_sec + 15.0)
    res = _process_stems_arrangement(
        stems_dir=stems_dir,
        out_dir=preview_dir,
        style=style,
        orig_bpm=orig_bpm,
        target_bpm=target_bpm,
        replace_drums=replace_drums,
        intensity=intensity,
        custom_prompt=custom_prompt,
        slice_range=(start_sec, end_sec),
    )
    out_mp3 = preview_dir / "preview.mp3"
    audio_engine.mix_stems_to_file(preview_dir, gains, 0.0, out_mp3, audio_format="mp3")
    res["preview_file"] = out_mp3
    return res


def generate_cover_remix(
    stems_dir: Path,
    remix_dir: Path,
    style: str,
    orig_bpm: float,
    target_bpm: float,
    replace_drums: bool = True,
    intensity: float = 0.8,
    custom_prompt: str = "",
    custom_loop_path: Path | None = None,
) -> Dict:
    return _process_stems_arrangement(
        stems_dir=stems_dir,
        out_dir=remix_dir,
        style=style,
        orig_bpm=orig_bpm,
        target_bpm=target_bpm,
        replace_drums=replace_drums,
        intensity=intensity,
        custom_prompt=custom_prompt,
        slice_range=None,
        custom_loop_path=custom_loop_path,
    )
