"""
PrimeraZonaKaraoke - Motor de Audio y Separación de Stems
Soporta:
- Conversión universal con FFmpeg (MP3, WAV, M4A, FLAC, OGG)
- Separación en 4 pistas: Voz (vocals), Batería (drums), Bajo (bass), Instrumentos (other)
  * Modo DSP Espectral Pro (Mid/Side + HPSS + Filtros de banda, ultra rápido en CPU)
  * Modo IA MDX-Net (ONNX Runtime, descarga automática de modelo bajo demanda)
- Mezcla personalizada y cambio de tono (semitonos) con FFmpeg Rubberband
"""

from __future__ import annotations

import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

# Modelo MDX-Net ONNX ligero de alta calidad para separación vocal
MDX_MODEL_URL = "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx"
MDX_MODEL_NAME = "Kim_Vocal_2.onnx"


def get_ffmpeg() -> str:
    return FFMPEG_EXE


def run_ffmpeg(args: List[str]) -> None:
    cmd = [FFMPEG_EXE, "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {proc.stderr.strip() or proc.stdout.strip()}")


def convert_to_wav(input_path: Path, out_wav: Path, sr: int = 44100) -> None:
    """Convierte cualquier archivo de audio a WAV estéreo 44.1kHz PCM 16-bit."""
    run_ffmpeg([
        "-i", str(input_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", "2",
        str(out_wav),
    ])


def get_audio_info(wav_path: Path, num_peaks: int = 360) -> Dict:
    """Obtiene duración, frecuencia de muestreo y picos de forma de onda para la UI."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim == 1:
        mono = data
    else:
        mono = np.mean(data, axis=1)
    duration = len(mono) / float(sr)

    # Calcular picos normalizados
    if len(mono) < num_peaks:
        peaks = np.abs(mono).tolist()
    else:
        chunk = len(mono) // num_peaks
        trimmed = mono[: chunk * num_peaks].reshape(num_peaks, chunk)
        peaks = np.max(np.abs(trimmed), axis=1).tolist()
    max_p = max(peaks) if peaks else 1.0
    if max_p > 0:
        peaks = [round(p / max_p, 4) for p in peaks]

    return {
        "duration": round(duration, 3),
        "sample_rate": int(sr),
        "peaks": peaks,
    }


def _split_instrumental_into_3_stems(inst: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
    """
    Divide una pista instrumental estéreo en:
    - bass (< 220 Hz)
    - drums (componente percusivo > 220 Hz vía HPSS)
    - other (componente armónico > 220 Hz vía HPSS)
    """
    # 1. Separar Bajo (< 220 Hz) con filtro Butterworth fase cero
    sos_lp = signal.butter(4, 220.0, btype="lowpass", fs=sr, output="sos")
    bass = signal.sosfiltfilt(sos_lp, inst, axis=0)
    high = inst - bass

    # 2. HPSS (Harmonic-Percussive Source Separation) en el rango > 220 Hz
    n_fft = 2048
    hop = 512
    drums = np.zeros_like(high)
    other = np.zeros_like(high)

    for ch in range(high.shape[1]):
        _, _, Zxx = signal.stft(high[:, ch], fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        mag = np.abs(Zxx)

        # Filtro mediana horizontal -> armónico (instrumentos melódicos)
        # Filtro mediana vertical -> percusivo (batería / transientes)
        harm_spec = ndimage.median_filter(mag, size=(1, 17))
        perc_spec = ndimage.median_filter(mag, size=(17, 1))

        eps = 1e-10
        p = 2.0
        h_pow = harm_spec ** p
        p_pow = perc_spec ** p
        denom = h_pow + p_pow + eps

        mask_h = h_pow / denom
        mask_p = p_pow / denom

        _, h_wave = signal.istft(Zxx * mask_h, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        _, p_wave = signal.istft(Zxx * mask_p, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

        length = high.shape[0]
        other[:, ch] = h_wave[:length]
        drums[:, ch] = p_wave[:length]

    # 3. Separar Guitarra (rango medio-armónico 220-3200 Hz) y Otros residual
    sos_gtr = signal.butter(4, [220.0, 3200.0], btype="bandpass", fs=sr, output="sos")
    guitar = signal.sosfiltfilt(sos_gtr, other, axis=0).astype(np.float32)
    other_res = (other - guitar).astype(np.float32)

    return {
        "drums": drums.astype(np.float32),
        "bass": bass.astype(np.float32),
        "guitar": guitar,
        "other": other_res,
    }


def split_lead_and_backing_vocals(vocals_path: Path, out_dir: Path) -> tuple[Path, Path]:
    """
    Separa una pista vocal estéreo en:
    - vocals.wav (Voz Principal centrada)
    - backing.wav (Coros / armonías estéreo, rechazando el canal central y el reverb de la voz líder)
    """
    audio, sr = sf.read(str(vocals_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    L = audio[:, 0]
    R = audio[:, 1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)

    n_fft = 2048
    hop = 512
    _, _, Z_mid = signal.stft(mid, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Z_side = signal.stft(side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

    mag_mid = np.abs(Z_mid)
    mag_side = np.abs(Z_side)
    eps = 1e-8

    # 1. Voz Principal: todo lo centrado + su reverb cuando domina Mid
    center_ratio = (mag_mid ** 2) / (mag_mid ** 2 + (1.5 * mag_side) ** 2 + eps)
    center_ratio = ndimage.gaussian_filter(center_ratio, sigma=(1.0, 1.2))
    lead_mask = np.clip((center_ratio - 0.25) / 0.35, 0.0, 1.0)

    _, lead_mid = signal.istft(Z_mid * lead_mask, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    lead_mid = lead_mid[: len(mid)]
    lead_stereo = np.stack([lead_mid, lead_mid], axis=1).astype(np.float32)

    # 2. Coros (Backing): eliminar 100% de la voz principal centrada y filtrar reverb de la voz líder
    # Solo pasa Mid donde Side supera claramente a Mid (coros muy abiertos)
    wide_mid_mask = np.clip((mag_side - 1.25 * mag_mid) / (mag_side + eps), 0.0, 1.0)
    # Compuerta espectral en Side: si Mid domina fuerte (> 2.2x Side), es reverb de voz principal, no coro
    side_gate = np.clip((mag_side / (0.48 * mag_mid + eps)), 0.0, 1.0) ** 1.6
    side_gate = ndimage.gaussian_filter(side_gate, sigma=(0.9, 1.2))

    _, back_mid = signal.istft(Z_mid * wide_mid_mask, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, back_side = signal.istft(Z_side * side_gate, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    back_mid = back_mid[: len(mid)]
    back_side = back_side[: len(side)]

    # Reconstruir estéreo de coros (L = back_mid + back_side, R = back_mid - back_side)
    backing_L = back_mid + back_side
    backing_R = back_mid - back_side
    backing_stereo = np.stack([backing_L, backing_R], axis=1).astype(np.float32)

    lead_p = out_dir / "vocals.wav"
    back_p = out_dir / "backing.wav"
    sf.write(str(lead_p), np.clip(lead_stereo, -1.0, 1.0), sr, subtype="PCM_16")
    sf.write(str(back_p), np.clip(backing_stereo, -1.0, 1.0), sr, subtype="PCM_16")
    return lead_p, back_p


def separate_stems_dsp(wav_path: Path, out_dir: Path) -> Dict[str, Path]:
    """
    Separación rápida de 4 stems (vocals, drums, bass, other) usando
    descomposición Mid/Side + máscara espectral suave en frecuencias vocales + HPSS.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    L = audio[:, 0]
    R = audio[:, 1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)

    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    _, _, Z_mid = signal.stft(mid, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Z_side = signal.stft(side, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)

    mag_mid = np.abs(Z_mid)
    mag_side = np.abs(Z_side)

    # Banda vocal principal (160 Hz - 7500 Hz) con transición suave
    vocal_band = np.ones_like(freqs)
    vocal_band[freqs < 160.0] = np.clip((freqs[freqs < 160.0] - 80.0) / 80.0, 0.0, 1.0)
    vocal_band[freqs > 7500.0] = np.clip(1.0 - (freqs[freqs > 7500.0] - 7500.0) / 2500.0, 0.0, 1.0)
    vocal_band = vocal_band[:, None]

    # Máscara de centro: donde el canal Mid domina claramente sobre Side
    eps = 1e-8
    center_ratio = (mag_mid ** 2) / (mag_mid ** 2 + (1.8 * mag_side) ** 2 + eps)
    # Suavizado temporal/frecuencial para evitar artefactos metálicos
    center_ratio = ndimage.gaussian_filter(center_ratio, sigma=(1.2, 1.5))
    vocal_mask = np.clip((center_ratio - 0.35) / 0.65, 0.0, 1.0) * vocal_band

    Z_vocal = Z_mid * vocal_mask
    _, vocal_mono = signal.istft(Z_vocal, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    vocal_mono = vocal_mono[: len(mid)]

    vocals = np.stack([vocal_mono, vocal_mono], axis=1).astype(np.float32)
    instrumental = (audio - vocals).astype(np.float32)

    inst_stems = _split_instrumental_into_3_stems(instrumental, sr)

    stems = {
        "vocals": vocals,
        "drums": inst_stems["drums"],
        "bass": inst_stems["bass"],
        "guitar": inst_stems["guitar"],
        "other": inst_stems["other"],
    }

    paths: Dict[str, Path] = {}
    for name, data in stems.items():
        p = out_dir / f"{name}.wav"
        sf.write(str(p), np.clip(data, -1.0, 1.0), sr, subtype="PCM_16")
        paths[name] = p

    _, back_p = split_lead_and_backing_vocals(paths["vocals"], out_dir)
    paths["backing"] = back_p
    return paths


_DEMUCS_SEPARATORS: Dict[str, object] = {}


def separate_stems_demucs(wav_path: Path, out_dir: Path, model_name: str = "htdemucs_6s") -> Dict[str, Path]:
    """
    Separación profesional de calidad estudio usando Meta Demucs (HTDemucs / HTDemucs-6s).
    Separa con altísima precisión en: vocals, backing (coros), drums, bass, guitar y other.
    """
    import demucs.api
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    if model_name not in _DEMUCS_SEPARATORS:
        _DEMUCS_SEPARATORS[model_name] = demucs.api.Separator(
            model=model_name,
            device="cpu",
            shifts=1,
            overlap=0.25,
            progress=False,
        )
    separator = _DEMUCS_SEPARATORS[model_name]

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    wav_tensor = torch.from_numpy(audio.T.copy())  # (2, N)
    _, separated = separator.separate_tensor(wav_tensor, sr)

    paths: Dict[str, Path] = {}
    other_np = separated["other"].cpu().numpy().T if "other" in separated else None
    if "piano" in separated and other_np is not None:
        other_np = other_np + separated["piano"].cpu().numpy().T

    for name in ("vocals", "drums", "bass", "guitar", "other"):
        if name == "other" and other_np is not None:
            stem_np = other_np
        elif name in separated:
            stem_np = separated[name].cpu().numpy().T
        else:
            continue
        p = out_dir / f"{name}.wav"
        sf.write(str(p), np.clip(stem_np, -1.0, 1.0), sr, subtype="PCM_16")
        paths[name] = p

    if "guitar" not in paths and "other" in paths:
        o_data, _ = sf.read(str(paths["other"]), dtype="float32")
        sos_g = signal.butter(4, [220.0, 3200.0], btype="bandpass", fs=sr, output="sos")
        g_data = signal.sosfiltfilt(sos_g, o_data, axis=0).astype(np.float32)
        o_res = (o_data - g_data).astype(np.float32)
        gp = out_dir / "guitar.wav"
        sf.write(str(gp), np.clip(g_data, -1.0, 1.0), sr, subtype="PCM_16")
        sf.write(str(paths["other"]), np.clip(o_res, -1.0, 1.0), sr, subtype="PCM_16")
        paths["guitar"] = gp

    if "vocals" in paths:
        _, back_p = split_lead_and_backing_vocals(paths["vocals"], out_dir)
        paths["backing"] = back_p
    return paths


def ensure_mdx_model(models_dir: Path) -> Path:
    """Descarga el modelo Kim_Vocal_2.onnx si no existe localmente."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / MDX_MODEL_NAME
    if not model_path.exists():
        urllib.request.urlretrieve(MDX_MODEL_URL, str(model_path))
    return model_path


def separate_stems_onnx(wav_path: Path, out_dir: Path, models_dir: Path) -> Dict[str, Path]:
    """
    Separación de calidad estudio usando MDX-Net (Kim_Vocal_2.onnx) vía ONNX Runtime
    para extraer Voz e Instrumental, y luego divide Instrumental en Batería/Bajo/Otros.
    """
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = ensure_mdx_model(models_dir)

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    # Parámetros estándar de Kim_Vocal_2.onnx
    n_fft = 6144
    hop = 1024
    dim_f = 3072
    dim_t = 256
    chunk_size = hop * (dim_t - 1)
    n_bins = n_fft // 2 + 1

    window = np.hanning(n_fft).astype(np.float32)
    # Pad audio para cubrir chunks completos
    pad_len = (chunk_size - (len(audio) % chunk_size)) % chunk_size
    padded = np.pad(audio, ((0, pad_len), (0, 0)), mode="constant")

    ort_sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name

    vocals_out = np.zeros_like(padded)
    step = chunk_size // 2
    norm_win = np.zeros(len(padded), dtype=np.float32)

    # Ventana de solapamiento (overlap-add)
    ola_win = np.hanning(chunk_size).astype(np.float32)

    for start in range(0, len(padded) - chunk_size + 1, step):
        seg = padded[start : start + chunk_size]  # (chunk_size, 2)
        # STFT manual por frames para que coincida exactamente con MDX-Net (dim_f=3072, dim_t=256)
        spec_ch = []
        for ch in range(2):
            x = np.pad(seg[:, ch], (n_fft // 2, n_fft // 2), mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop][:dim_t]
            stft_c = np.fft.rfft(frames * window, axis=1)  # (dim_t, n_bins)
            stft_c = stft_c[:, :dim_f].T  # (dim_f, dim_t)
            spec_ch.append(stft_c.real)
            spec_ch.append(stft_c.imag)

        inp = np.stack(spec_ch, axis=0)[None, ...].astype(np.float32)  # (1, 4, dim_f, dim_t)
        pred = ort_sess.run(None, {input_name: inp})[0][0]  # (4, dim_f, dim_t)

        rec_seg = np.zeros_like(seg)
        for ch in range(2):
            real = pred[ch * 2]
            imag = pred[ch * 2 + 1]
            full_spec = np.zeros((n_bins, dim_t), dtype=np.complex64)
            full_spec[:dim_f, :] = real + 1j * imag
            # ISTFT overlap-add
            frames_time = np.fft.irfft(full_spec.T, n=n_fft, axis=1) * window
            out_buf = np.zeros(chunk_size + n_fft, dtype=np.float32)
            win_buf = np.zeros(chunk_size + n_fft, dtype=np.float32)
            for i in range(dim_t):
                pos = i * hop
                out_buf[pos : pos + n_fft] += frames_time[i]
                win_buf[pos : pos + n_fft] += window ** 2
            valid = win_buf > 1e-8
            out_buf[valid] /= win_buf[valid]
            rec_seg[:, ch] = out_buf[n_fft // 2 : n_fft // 2 + chunk_size]

        vocals_out[start : start + chunk_size] += rec_seg * ola_win[:, None]
        norm_win[start : start + chunk_size] += ola_win

    valid_n = norm_win > 1e-8
    vocals_out[valid_n] /= norm_win[valid_n, None]
    vocals = vocals_out[: len(audio)].astype(np.float32)
    instrumental = (audio - vocals).astype(np.float32)

    inst_stems = _split_instrumental_into_3_stems(instrumental, sr)
    stems = {
        "vocals": vocals,
        "drums": inst_stems["drums"],
        "bass": inst_stems["bass"],
        "guitar": inst_stems["guitar"],
        "other": inst_stems["other"],
    }

    paths: Dict[str, Path] = {}
    for name, data in stems.items():
        p = out_dir / f"{name}.wav"
        sf.write(str(p), np.clip(data, -1.0, 1.0), sr, subtype="PCM_16")
        paths[name] = p

    _, back_p = split_lead_and_backing_vocals(paths["vocals"], out_dir)
    paths["backing"] = back_p
    return paths


def mix_stems_to_file(
    stems_dir: Path,
    gains: Dict[str, float],
    pitch_semitones: float,
    out_path: Path,
    audio_format: str = "mp3",
) -> Path:
    """
    Mezcla los 4 stems según las ganancias indicadas (0.0 a 1.5),
    aplica cambio de tono opcional con rubberband, y exporta en MP3 o WAV.
    """
    mix: Optional[np.ndarray] = None
    sr = 44100

    for name in ("vocals", "backing", "drums", "bass", "guitar", "other"):
        gain = float(gains.get(name, 1.0))
        if gain <= 0.001:
            continue
        stem_path = stems_dir / f"{name}.wav"
        if not stem_path.exists():
            continue
        data, sr = sf.read(str(stem_path), dtype="float32")
        if mix is None:
            mix = data * gain
        else:
            min_len = min(len(mix), len(data))
            mix[:min_len] += data[:min_len] * gain

    if mix is None:
        # Silencio si todo está en 0
        orig_wav = stems_dir.parent / "original.wav"
        info = sf.info(str(orig_wav))
        sr = info.samplerate
        mix = np.zeros((info.frames, 2), dtype=np.float32)

    # Limitador suave para evitar saturación si las ganancias superan 1.0
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix = mix * (0.98 / peak)

    temp_wav = out_path.with_suffix(".tmp_mix.wav")
    sf.write(str(temp_wav), mix, sr, subtype="PCM_16")

    try:
        af_filters = []
        if abs(pitch_semitones) > 0.05:
            pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
            af_filters.append(f"rubberband=pitch={pitch_ratio:.6f}")

        args = ["-i", str(temp_wav)]
        if af_filters:
            args.extend(["-af", ",".join(af_filters)])

        if audio_format == "mp3":
            args.extend(["-codec:a", "libmp3lame", "-b:a", "320k", str(out_path)])
        else:
            args.extend(["-acodec", "pcm_s16le", str(out_path)])

        run_ffmpeg(args)
    finally:
        if temp_wav.exists():
            temp_wav.unlink()

    return out_path


def detect_vocal_segments(vocals_wav: Path, min_silence_sec: float = 0.45) -> List[Dict[str, float]]:
    """
    Detecta segmentos donde hay voz activa para ayudar a alinear letras pegadas manualmente.
    """
    data, sr = sf.read(str(vocals_wav), dtype="float32")
    mono = np.mean(data, axis=1) if data.ndim > 1 else data
    hop = int(sr * 0.05)  # 50ms
    n_frames = len(mono) // hop
    if n_frames == 0:
        return []

    rms = np.sqrt(np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    thresh = max(float(np.percentile(rms, 60)) * 0.8, 0.012)
    active = rms > thresh

    segments: List[Dict[str, float]] = []
    in_seg = False
    start_idx = 0
    silence_frames = 0
    max_sil_frames = int(min_silence_sec / 0.05)

    for i, flag in enumerate(active):
        if flag:
            if not in_seg:
                in_seg = True
                start_idx = i
            silence_frames = 0
        else:
            if in_seg:
                silence_frames += 1
                if silence_frames >= max_sil_frames:
                    end_idx = i - silence_frames + 1
                    if (end_idx - start_idx) >= 4:
                        segments.append({
                            "start": round(start_idx * 0.05, 2),
                            "end": round(end_idx * 0.05, 2),
                        })
                    in_seg = False
                    silence_frames = 0

    if in_seg:
        segments.append({
            "start": round(start_idx * 0.05, 2),
            "end": round(n_frames * 0.05, 2),
        })

    return segments
