"""
PrimeraZonaKaraoke - Motor de Exportación de Video MP4
Genera subtítulos ASS con efecto karaoke palabra por palabra ({\kf} / {\k}),
soporte multi-línea (1 a 4 líneas simultáneas en modo Deslizamiento, Bloques o Activa+Siguientes)
y renderiza video HD/FullHD con fondo de color, degradado, imagen o video en bucle.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import imageio_ffmpeg
import numpy as np
from PIL import Image

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def _hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convierte #RRGGBB a formato ASS &HAABBGGRR (alpha 00 = opaco, FF = transparente)."""
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        h = "FFFFFF"
    r, g, b = h[0:2].upper(), h[2:4].upper(), h[4:6].upper()
    a = f"{max(0, min(255, alpha)):02X}"
    return f"&H{a}{b}{g}{r}"


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _generate_gradient_png(
    out_png: Path,
    width: int,
    height: int,
    color1: str,
    color2: str,
    is_solid: bool = False,
) -> None:
    def parse_rgb(hx: str):
        hx = hx.strip().lstrip("#")
        if len(hx) != 6:
            return (15, 23, 42)
        return tuple(int(hx[i : i + 2], 16) for i in (0, 2, 4))

    c1 = np.array(parse_rgb(color1), dtype=np.float32)
    c2 = c1 if is_solid else np.array(parse_rgb(color2), dtype=np.float32)

    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    t = 0.65 * y + 0.35 * x
    img_arr = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]
    img = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8), mode="RGB")
    img.save(str(out_png))


def _build_kara_tag_text(ln: Dict, k_tag: str) -> str:
    start = float(ln["start"])
    end = max(start + 0.4, float(ln["end"]))
    words = ln.get("words") or []
    if words:
        parts = []
        cursor = start
        for w in words:
            ws = float(w["start"])
            we = float(w["end"])
            if ws > cursor + 0.02:
                gap_cs = max(1, int(round((ws - cursor) * 100)))
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(5, int(round(max(0.05, we - ws) * 100)))
            w_txt = str(w["word"]).replace("{", "(").replace("}", ")")
            parts.append(f"{{\\{k_tag}{dur_cs}}}{w_txt}")
            cursor = max(cursor, we)
        return " ".join(parts)
    dur_cs = max(10, int(round((end - start) * 100)))
    clean_txt = str(ln["text"]).replace("{", "(").replace("}", ")")
    return f"{{\\{k_tag}{dur_cs}}}{clean_txt}"


def build_ass_subtitles(
    lines: List[Dict],
    style: Dict,
    out_ass: Path,
    res_x: int = 1920,
    res_y: int = 1080,
) -> None:
    """
    Construye un archivo .ASS con soporte de 1 a 4 líneas simultáneas
    y 3 modos de visualización: 'scrolling', 'page', 'active_top'.
    """
    font_name = style.get("fontFamily", "Arial")
    base_size = int(style.get("fontSize", 46))
    font_size = int(base_size * (res_y / 720.0))

    primary_col = _hex_to_ass_color(style.get("activeColor", "#FFD700"), 0)
    secondary_col = _hex_to_ass_color(style.get("inactiveColor", "#FFFFFF"), 0)
    upcoming_col = _hex_to_ass_color(style.get("inactiveColor", "#FFFFFF"), 65)
    sung_col = _hex_to_ass_color(style.get("activeColor", "#FFD700"), 80)
    outline_col = _hex_to_ass_color(style.get("outlineColor", "#000000"), 0)
    back_col = _hex_to_ass_color("#000000", 140)

    bold = -1 if style.get("bold", True) else 0
    italic = -1 if style.get("italic", False) else 0
    outline_w = float(style.get("outlineWidth", 3)) * (res_y / 720.0)
    shadow_d = float(style.get("shadowDepth", 2)) * (res_y / 720.0)

    visible_lines = max(1, min(4, int(style.get("visibleLines", 2))))
    scroll_mode = style.get("scrollMode", "scrolling")  # "scrolling" | "page" | "active_top"
    pos = style.get("position", "bottom")
    highlight_mode = style.get("highlightMode", "sweep")
    k_tag = "kf" if highlight_mode == "sweep" else "k"

    upcoming_size = int(font_size * (0.78 if scroll_mode == "active_top" else 0.92))

    header = f"""[Script Info]
Title: PrimeraZonaKaraoke
ScriptType: v4.00+
PlayResX: {res_x}
PlayResY: {res_y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,{font_name},{font_size},{primary_col},{secondary_col},{outline_col},{back_col},{bold},{italic},0,0,100,100,0,0,1,{outline_w:.1f},{shadow_d:.1f},5,50,50,20,1
Style: Upcoming,{font_name},{upcoming_size},{upcoming_col},{upcoming_col},{outline_col},{back_col},{bold},{italic},0,0,100,100,0,0,1,{outline_w * 0.85:.1f},{shadow_d:.1f},5,50,50,20,1
Style: Sung,{font_name},{font_size},{sung_col},{sung_col},{outline_col},{back_col},{bold},{italic},0,0,100,100,0,0,1,{outline_w * 0.85:.1f},{shadow_d:.1f},5,50,50,20,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    if not lines:
        out_ass.write_text(header, encoding="utf-8")
        return

    # Calcular posiciones Y fijas para cada slot (0 .. visible_lines - 1)
    line_step = int(font_size * 1.32)
    total_block_h = line_step * (visible_lines - 1)
    if pos == "top":
        top_y = int(res_y * 0.14)
    elif pos == "center":
        top_y = int(res_y * 0.50 - total_block_h / 2)
    else:
        top_y = int(res_y * 0.88 - total_block_h)

    slot_y = [top_y + s * line_step for s in range(visible_lines)]
    cx = res_x // 2

    events: List[str] = []

    if scroll_mode == "page" and visible_lines > 1:
        # Bloques fijos de N líneas: todas visibles durante el bloque, se iluminan en orden
        for p_start in range(0, len(lines), visible_lines):
            page = lines[p_start : p_start + visible_lines]
            prev_end = float(lines[p_start - 1]["end"]) if p_start > 0 else 0.0
            block_start = max(prev_end, float(page[0]["start"]) - 2.0)
            block_end = float(page[-1]["end"]) + 0.15

            for slot_idx, ln in enumerate(page):
                y = slot_y[slot_idx]
                l_start = float(ln["start"])
                l_end = max(l_start + 0.4, float(ln["end"]))
                plain_txt = str(ln["text"]).replace("{", "(").replace("}", ")")
                kara_txt = _build_kara_tag_text(ln, k_tag)

                if l_start > block_start + 0.05:
                    events.append(
                        f"Dialogue: 0,{_fmt_ass_time(block_start)},{_fmt_ass_time(l_start)},Upcoming,,0,0,0,,{{\\an5\\pos({cx},{y})}}{plain_txt}"
                    )
                events.append(
                    f"Dialogue: 1,{_fmt_ass_time(l_start)},{_fmt_ass_time(l_end)},Karaoke,,0,0,0,,{{\\an5\\pos({cx},{y})}}{kara_txt}"
                )
                if block_end > l_end + 0.05:
                    events.append(
                        f"Dialogue: 0,{_fmt_ass_time(l_end)},{_fmt_ass_time(block_end)},Sung,,0,0,0,,{{\\an5\\pos({cx},{y})}}{plain_txt}"
                    )
    else:
        # Modo 'scrolling' o 'active_top': cola continua de N líneas
        # Construir intervalos de tiempo donde cada línea i es la activa (o próxima en pausa)
        for i, ln in enumerate(lines):
            l_start = float(ln["start"])
            l_end = max(l_start + 0.4, float(ln["end"]))
            kara_txt = _build_kara_tag_text(ln, k_tag)
            events.append(
                f"Dialogue: 2,{_fmt_ass_time(l_start)},{_fmt_ass_time(l_end)},Karaoke,,0,0,0,,{{\\an5\\pos({cx},{slot_y[0]})}}{kara_txt}"
            )

            # Mostrar líneas siguientes en espera (slots 1 .. visible_lines - 1)
            for offset in range(1, visible_lines):
                nxt_idx = i + offset
                if nxt_idx >= len(lines):
                    break
                nxt_txt = str(lines[nxt_idx]["text"]).replace("{", "(").replace("}", ")")
                # En el intervalo activo de la línea i, nxt_idx ocupa el slot `offset`
                events.append(
                    f"Dialogue: 1,{_fmt_ass_time(l_start)},{_fmt_ass_time(l_end)},Upcoming,,0,0,0,,{{\\an5\\pos({cx},{slot_y[offset]})}}{nxt_txt}"
                )

            # También en la pausa ANTES de la línea i (entre i-1.end e i.start), mostrar i en slot 0 y siguientes
            prev_end = float(lines[i - 1]["end"]) if i > 0 else max(0.0, l_start - 3.0)
            if l_start > prev_end + 0.08:
                gap_s = prev_end
                gap_e = l_start
                for offset in range(0, visible_lines):
                    w_idx = i + offset
                    if w_idx >= len(lines):
                        break
                    w_txt = str(lines[w_idx]["text"]).replace("{", "(").replace("}", ")")
                    events.append(
                        f"Dialogue: 1,{_fmt_ass_time(gap_s)},{_fmt_ass_time(gap_e)},Upcoming,,0,0,0,,{{\\an5\\pos({cx},{slot_y[offset]})}}{w_txt}"
                    )

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_karaoke_mp4(
    mixed_audio_wav: Path,
    duration: float,
    lines: List[Dict],
    style: Dict,
    work_dir: Path,
    out_mp4: Path,
    bg_media_path: Optional[Path] = None,
    resolution: str = "720p",
) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    res_x, res_y = (1920, 1080) if resolution == "1080p" else (1280, 720)

    ass_path = work_dir / "karaoke.ass"
    build_ass_subtitles(lines, style, ass_path, res_x=res_x, res_y=res_y)

    bg_type = style.get("bgType", "gradient")
    bg_blur = int(style.get("bgBlur", 0))
    bg_dim = float(style.get("bgDim", 0.35))
    bg_dim = max(0.0, min(0.85, bg_dim))

    vf_chain = [
        f"scale={res_x}:{res_y}:force_original_aspect_ratio=increase",
        f"crop={res_x}:{res_y}",
        "setsar=1",
    ]
    if bg_blur > 0 and bg_type in ("image", "video"):
        vf_chain.append(f"gblur=sigma={bg_blur}")
    if bg_dim > 0.01 and bg_type in ("image", "video"):
        vf_chain.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black@{bg_dim:.2f}:t=fill")

    vf_chain.append("ass=karaoke.ass")
    vf_str = ",".join(vf_chain)

    cmd = [FFMPEG_EXE, "-y", "-hide_banner", "-loglevel", "error"]

    if bg_type == "video" and bg_media_path and bg_media_path.exists():
        cmd.extend(["-stream_loop", "-1", "-i", str(bg_media_path)])
    elif bg_type == "image" and bg_media_path and bg_media_path.exists():
        cmd.extend(["-loop", "1", "-framerate", "30", "-i", str(bg_media_path)])
    else:
        bg_png = work_dir / "bg_generated.png"
        _generate_gradient_png(
            bg_png,
            res_x,
            res_y,
            style.get("bgColor1", "#0f172a"),
            style.get("bgColor2", "#311042"),
            is_solid=(bg_type == "solid"),
        )
        cmd.extend(["-loop", "1", "-framerate", "30", "-i", str(bg_png)])

    cmd.extend([
        "-i", str(mixed_audio_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", vf_str,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "256k",
        "-t", f"{duration:.3f}",
        "-movflags", "+faststart",
        str(out_mp4),
    ])

    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Error renderizando MP4: {proc.stderr.strip() or proc.stdout.strip()}")

    return out_mp4
