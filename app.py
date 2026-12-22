"""
PrimeraZonaKaraoke - Servidor Principal FastAPI
Estudio profesional de Karaoke: separación de voz e instrumentos,
sincronización automática/manual de letras, personalización visual y exportación MP3/MP4.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import audio_engine
import lyrics_engine
import remix_engine
import video_engine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
PROJECTS_DIR = BASE_DIR / "projects"
MODELS_DIR = BASE_DIR / "models"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PrimeraZonaKaraoke", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_pna_and_cors_headers(request, call_next):
    if request.method == "OPTIONS":
        from fastapi.responses import Response
        resp = Response(status_code=204)
    else:
        resp = await call_next(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "*"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/projects", StaticFiles(directory=str(PROJECTS_DIR)), name="projects")


def _get_project_dir(pid: str) -> Path:
    safe_id = "".join(c for c in pid if c.isalnum() or c in ("-", "_"))
    p = PROJECTS_DIR / safe_id
    if not p.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    return p


class SeparateRequest(BaseModel):
    mode: str = "htdemucs_6s"  # "htdemucs_6s" | "htdemucs" | "htdemucs_ft" | "onnx" | "dsp"


class TranscribeRequest(BaseModel):
    model_size: str = "base"  # "tiny" | "base" | "small"
    language: str = "auto"


class AlignTextRequest(BaseModel):
    text: str


class ParseLrcRequest(BaseModel):
    lrc_text: str


class LyricsSaveRequest(BaseModel):
    lines: List[Dict]


class ExportMp3Request(BaseModel):
    gains: Dict[str, float]
    pitchSemitones: float = 0.0
    title: str = "PrimeraZonaKaraoke"
    useRemix: bool = False
    remixVersionId: Optional[str] = None


class ExportMp4Request(BaseModel):
    gains: Dict[str, float]
    pitchSemitones: float = 0.0
    lines: List[Dict]
    style: Dict
    resolution: str = "720p"  # "720p" | "1080p"
    title: str = "PrimeraZonaKaraoke"
    useRemix: bool = False
    remixVersionId: Optional[str] = None


class RemixRequest(BaseModel):
    style: str = "reggaeton"
    target_bpm: float = 94.0
    replace_drums: bool = True
    intensity: float = 0.8
    custom_prompt: str = ""
    use_custom_loop: bool = False
    gains: Dict[str, float] = {"vocals": 0.0, "drums": 1.0, "bass": 1.0, "other": 1.0}


class ExportLyricsRequest(BaseModel):
    lines: List[Dict]
    format: str = "lrc"  # "lrc" | "lrc_plain" | "srt"


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "app": "PrimeraZonaKaraoke", "version": "1.0.0"}


@app.post("/api/upload")
async def upload_audio(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Archivo inválido")

    pid = uuid.uuid4().hex[:10]
    proj_dir = PROJECTS_DIR / pid
    proj_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename).suffix.lower() or ".mp3"
    raw_path = proj_dir / f"source{ext}"
    with open(raw_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    orig_wav = proj_dir / "original.wav"
    try:
        audio_engine.convert_to_wav(raw_path, orig_wav)
        info = audio_engine.get_audio_info(orig_wav)
        bpm = remix_engine.estimate_bpm(orig_wav)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo procesar el audio: {exc}")

    meta = {
        "id": pid,
        "filename": file.filename,
        "duration": info["duration"],
        "sample_rate": info["sample_rate"],
        "bpm": bpm,
        "bg_media": None,
        "bg_type": None,
    }
    (proj_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "project_id": pid,
        "filename": file.filename,
        "duration": info["duration"],
        "bpm": bpm,
        "peaks": info["peaks"],
        "original_url": f"/projects/{pid}/original.wav",
    }


@app.post("/api/projects/{pid}/separate")
async def separate_stems(pid: str, req: SeparateRequest):
    proj_dir = _get_project_dir(pid)
    orig_wav = proj_dir / "original.wav"
    if not orig_wav.exists():
        raise HTTPException(status_code=404, detail="Audio original no encontrado")

    stems_dir = proj_dir / "stems"
    try:
        if req.mode in ("htdemucs_6s", "htdemucs", "htdemucs_ft"):
            audio_engine.separate_stems_demucs(orig_wav, stems_dir, model_name=req.mode)
        elif req.mode == "onnx":
            audio_engine.separate_stems_onnx(orig_wav, stems_dir, MODELS_DIR)
        else:
            audio_engine.separate_stems_dsp(orig_wav, stems_dir)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error al separar pistas: {exc}")

    v = uuid.uuid4().hex[:6]
    return {
        "mode": req.mode,
        "stems": {
            "vocals": f"/projects/{pid}/stems/vocals.wav?v={v}",
            "backing": f"/projects/{pid}/stems/backing.wav?v={v}",
            "drums": f"/projects/{pid}/stems/drums.wav?v={v}",
            "bass": f"/projects/{pid}/stems/bass.wav?v={v}",
            "guitar": f"/projects/{pid}/stems/guitar.wav?v={v}",
            "other": f"/projects/{pid}/stems/other.wav?v={v}",
        },
    }


@app.post("/api/projects/{pid}/transcribe")
async def transcribe_audio(pid: str, req: TranscribeRequest):
    proj_dir = _get_project_dir(pid)
    vocals_wav = proj_dir / "stems" / "vocals.wav"
    target_wav = vocals_wav if vocals_wav.exists() else (proj_dir / "original.wav")
    if not target_wav.exists():
        raise HTTPException(status_code=404, detail="No hay audio para transcribir")

    try:
        res = lyrics_engine.transcribe_lyrics(
            target_wav,
            model_size=req.model_size,
            language=req.language,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en transcripción automática: {exc}")

    (proj_dir / "lyrics.json").write_text(json.dumps(res["lines"], ensure_ascii=False, indent=2), encoding="utf-8")
    return res


@app.post("/api/projects/{pid}/align-text")
async def align_plain_text(pid: str, req: AlignTextRequest):
    proj_dir = _get_project_dir(pid)
    meta = json.loads((proj_dir / "meta.json").read_text(encoding="utf-8"))
    vocals_wav = proj_dir / "stems" / "vocals.wav"
    target_wav = vocals_wav if vocals_wav.exists() else (proj_dir / "original.wav")

    segments = audio_engine.detect_vocal_segments(target_wav)
    lines = lyrics_engine.align_plain_lyrics(req.text, float(meta["duration"]), segments)
    (proj_dir / "lyrics.json").write_text(json.dumps(lines, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"lines": lines}


@app.post("/api/projects/{pid}/parse-lrc")
async def parse_lrc_endpoint(pid: str, req: ParseLrcRequest):
    proj_dir = _get_project_dir(pid)
    meta = json.loads((proj_dir / "meta.json").read_text(encoding="utf-8"))
    lines = lyrics_engine.parse_lrc(req.lrc_text, default_duration=float(meta["duration"]))
    (proj_dir / "lyrics.json").write_text(json.dumps(lines, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"lines": lines}


@app.post("/api/projects/{pid}/lyrics")
async def save_lyrics(pid: str, req: LyricsSaveRequest):
    proj_dir = _get_project_dir(pid)
    (proj_dir / "lyrics.json").write_text(json.dumps(req.lines, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"ok": True, "count": len(req.lines)}


@app.post("/api/projects/{pid}/upload-bg")
async def upload_background(pid: str, file: UploadFile = File(...)):
    proj_dir = _get_project_dir(pid)
    if not file.filename:
        raise HTTPException(status_code=400, detail="Archivo de fondo inválido")

    ext = Path(file.filename).suffix.lower()
    is_video = ext in (".mp4", ".webm", ".mov", ".mkv", ".avi")
    is_image = ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    if not (is_video or is_image):
        raise HTTPException(status_code=400, detail="Formato no soportado. Usa PNG/JPG/WEBP o MP4/WEBM/MOV.")

    bg_dir = proj_dir / "bg"
    bg_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"bg_{uuid.uuid4().hex[:6]}{ext}"
    bg_path = bg_dir / safe_name
    with open(bg_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    meta_path = proj_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["bg_media"] = safe_name
    meta["bg_type"] = "video" if is_video else "image"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "bg_type": meta["bg_type"],
        "bg_url": f"/projects/{pid}/bg/{safe_name}",
    }


@app.post("/api/projects/{pid}/remix-preview")
async def preview_cover_remix(pid: str, req: RemixRequest):
    proj_dir = _get_project_dir(pid)
    stems_dir = proj_dir / "stems"
    orig_wav = proj_dir / "original.wav"
    if not stems_dir.exists():
        if not orig_wav.exists():
            raise HTTPException(status_code=404, detail="Audio original no encontrado")
        audio_engine.separate_stems_demucs(orig_wav, stems_dir, model_name="htdemucs")

    meta = json.loads((proj_dir / "meta.json").read_text(encoding="utf-8"))
    orig_bpm = float(meta.get("bpm", 100.0))
    total_duration = float(meta.get("duration", 30.0))

    preview_dir = proj_dir / "remix_preview"
    try:
        res = remix_engine.generate_cover_preview(
            stems_dir=stems_dir,
            preview_dir=preview_dir,
            style=req.style,
            orig_bpm=orig_bpm,
            target_bpm=req.target_bpm,
            replace_drums=req.replace_drums,
            intensity=req.intensity,
            custom_prompt=req.custom_prompt,
            gains=req.gains,
            total_duration=total_duration,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generando preescucha: {exc}")

    return {
        "style": res["style"],
        "target_bpm": res["target_bpm"],
        "preview_url": f"/projects/{pid}/remix_preview/preview.mp3?v={uuid.uuid4().hex[:6]}",
    }


@app.post("/api/projects/{pid}/upload-loop")
async def upload_drum_loop(pid: str, file: UploadFile = File(...)):
    proj_dir = _get_project_dir(pid)
    if not file.filename:
        raise HTTPException(status_code=400, detail="Archivo de loop inválido")

    ext = Path(file.filename).suffix.lower() or ".wav"
    raw_loop = proj_dir / f"custom_loop_raw{ext}"
    with open(raw_loop, "wb") as f:
        shutil.copyfileobj(file.file, f)

    loop_wav = proj_dir / "custom_loop.wav"
    try:
        audio_engine.convert_to_wav(raw_loop, loop_wav)
        loop_bpm = remix_engine.estimate_bpm(loop_wav)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo procesar el loop: {exc}")

    return {"filename": file.filename, "loop_bpm": loop_bpm}


@app.post("/api/projects/{pid}/remix")
async def create_cover_remix(pid: str, req: RemixRequest):
    proj_dir = _get_project_dir(pid)
    stems_dir = proj_dir / "stems"
    orig_wav = proj_dir / "original.wav"
    if not stems_dir.exists():
        if not orig_wav.exists():
            raise HTTPException(status_code=404, detail="Audio original no encontrado")
        audio_engine.separate_stems_demucs(orig_wav, stems_dir, model_name="htdemucs")

    meta_path = proj_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    orig_bpm = float(meta.get("bpm", 100.0))

    custom_loop_path = (proj_dir / "custom_loop.wav") if req.use_custom_loop else None

    vid = uuid.uuid4().hex[:8]
    remix_dir = proj_dir / "cover_versions" / vid
    try:
        res = remix_engine.generate_cover_remix(
            stems_dir=stems_dir,
            remix_dir=remix_dir,
            style=req.style,
            orig_bpm=orig_bpm,
            target_bpm=req.target_bpm,
            replace_drums=req.replace_drums,
            intensity=req.intensity,
            custom_prompt=req.custom_prompt,
            custom_loop_path=custom_loop_path,
        )
        # Generar MP3 para el reproductor propio del Cover (Sin Voz y Con Voz)
        karaoke_mp3 = remix_dir / "cover_karaoke.mp3"
        full_mp3 = remix_dir / "cover_full.mp3"
        audio_engine.mix_stems_to_file(
            remix_dir,
            {"vocals": 0.0, "backing": req.gains.get("backing", 1.0), "drums": req.gains.get("drums", 1.0), "bass": req.gains.get("bass", 1.0), "guitar": req.gains.get("guitar", 1.0), "other": req.gains.get("other", 1.0)},
            0.0,
            karaoke_mp3,
            audio_format="mp3",
        )
        audio_engine.mix_stems_to_file(
            remix_dir,
            {"vocals": 1.0, "backing": req.gains.get("backing", 1.0), "drums": req.gains.get("drums", 1.0), "bass": req.gains.get("bass", 1.0), "guitar": req.gains.get("guitar", 1.0), "other": req.gains.get("other", 1.0)},
            0.0,
            full_mp3,
            audio_format="mp3",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error generando versión cover: {exc}")

    meta["remix_duration"] = res["duration"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "version_id": vid,
        "style": res["style"],
        "target_bpm": res["target_bpm"],
        "tempo_ratio": res["tempo_ratio"],
        "duration": res["duration"],
        "karaoke_url": f"/projects/{pid}/cover_versions/{vid}/cover_karaoke.mp3",
        "full_url": f"/projects/{pid}/cover_versions/{vid}/cover_full.mp3",
        "stems": {
            "vocals": f"/projects/{pid}/cover_versions/{vid}/vocals.wav",
            "backing": f"/projects/{pid}/cover_versions/{vid}/backing.wav",
            "drums": f"/projects/{pid}/cover_versions/{vid}/drums.wav",
            "bass": f"/projects/{pid}/cover_versions/{vid}/bass.wav",
            "guitar": f"/projects/{pid}/cover_versions/{vid}/guitar.wav",
            "other": f"/projects/{pid}/cover_versions/{vid}/other.wav",
        },
    }


def _resolve_stems_dir(proj_dir: Path, use_remix: bool, version_id: Optional[str]) -> Path:
    if use_remix:
        if version_id:
            cand = proj_dir / "cover_versions" / version_id
            if cand.exists():
                return cand
        return proj_dir / "remix"
    return proj_dir / "stems"


@app.post("/api/projects/{pid}/export/mp3")
async def export_mp3(pid: str, req: ExportMp3Request):
    proj_dir = _get_project_dir(pid)
    stems_dir = _resolve_stems_dir(proj_dir, req.useRemix, req.remixVersionId)
    if not stems_dir.exists():
        raise HTTPException(status_code=400, detail="Primero separa las pistas de audio.")

    exports_dir = proj_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    safe_title = "".join(c for c in req.title if c.isalnum() or c in (" ", "-", "_")).strip() or "PrimeraZonaKaraoke"
    out_mp3 = exports_dir / f"{safe_title}.mp3"

    try:
        audio_engine.mix_stems_to_file(
            stems_dir,
            req.gains,
            req.pitchSemitones,
            out_mp3,
            audio_format="mp3",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error exportando MP3: {exc}")

    return FileResponse(
        str(out_mp3),
        media_type="audio/mpeg",
        filename=f"{safe_title}.mp3",
    )


@app.post("/api/projects/{pid}/export/mp4")
async def export_mp4(pid: str, req: ExportMp4Request):
    proj_dir = _get_project_dir(pid)
    stems_dir = _resolve_stems_dir(proj_dir, req.useRemix, req.remixVersionId)
    if not stems_dir.exists():
        raise HTTPException(status_code=400, detail="Primero separa las pistas de audio.")

    meta = json.loads((proj_dir / "meta.json").read_text(encoding="utf-8"))
    duration = float(meta.get("remix_duration", meta["duration"])) if req.useRemix else float(meta["duration"])
    exports_dir = proj_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    safe_title = "".join(c for c in req.title if c.isalnum() or c in (" ", "-", "_")).strip() or "PrimeraZonaKaraoke"

    mixed_wav = exports_dir / "mix_for_video.wav"
    out_mp4 = exports_dir / f"{safe_title}.mp4"
    work_dir = exports_dir / "video_work"

    bg_media_path: Optional[Path] = None
    if meta.get("bg_media"):
        cand = proj_dir / "bg" / meta["bg_media"]
        if cand.exists():
            bg_media_path = cand

    try:
        audio_engine.mix_stems_to_file(
            stems_dir,
            req.gains,
            req.pitchSemitones,
            mixed_wav,
            audio_format="wav",
        )
        video_engine.render_karaoke_mp4(
            mixed_audio_wav=mixed_wav,
            duration=duration,
            lines=req.lines,
            style=req.style,
            work_dir=work_dir,
            out_mp4=out_mp4,
            bg_media_path=bg_media_path,
            resolution=req.resolution,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error exportando MP4: {exc}")

    return FileResponse(
        str(out_mp4),
        media_type="video/mp4",
        filename=f"{safe_title}.mp4",
    )


@app.post("/api/projects/{pid}/export/lyrics")
async def export_lyrics(pid: str, req: ExportLyricsRequest):
    _get_project_dir(pid)
    if req.format == "srt":
        content = lyrics_engine.export_srt(req.lines)
        return PlainTextResponse(content, media_type="text/plain; charset=utf-8")
    enhanced = req.format == "lrc"
    content = lyrics_engine.export_lrc(req.lines, enhanced=enhanced)
    return PlainTextResponse(content, media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=False)
