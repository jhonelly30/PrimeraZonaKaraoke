// PrimeraZonaKaraoke - Frontend Studio Controller
const IS_LOCAL_HOST = ["127.0.0.1", "localhost"].includes(location.hostname);
const API_BASE = IS_LOCAL_HOST ? "" : (localStorage.getItem("pz_backend_url") || "http://127.0.0.1:8765").replace(/\/+$/, "");
const apiUrl = (path) => (path.startsWith("http") ? path : `${API_BASE}${path}`);

const state = {
  projectId: null,
  backendOnline: false,
  browserMode: false,
  duration: 0,
  origDuration: 0,
  origBpm: 100,
  peaks: [],
  separated: false,
  stemsUrl: {},
  origStemsUrl: {},
  useRemix: false,
  useCustomLoop: false,
  activeRemixVersionId: null,
  coverVersions: [],
  selectedCoverVersion: null,
  coverVoiceMode: "karaoke",
  selectedGenre: "original",
  appliedTempoRatio: 1.0,
  // Web Audio
  audioCtx: null,
  buffers: {}, // { original } or { vocals, drums, bass, other }
  sources: {},
  gains: { vocals: 0.0, backing: 1.0, drums: 1.0, bass: 1.0, guitar: 1.0, other: 1.0 },
  muted: { vocals: false, backing: false, drums: false, bass: false, guitar: false, other: false },
  soloed: { vocals: false, backing: false, drums: false, bass: false, guitar: false, other: false },
  gainNodes: {},
  isPlaying: false,
  startOffset: 0,
  startCtxTime: 0,
  rafId: null,
  // Lyrics
  lines: [],
  tapSyncActive: false,
  tapIndex: 0,
  // Style
  style: {
    fontFamily: "Montserrat",
    fontSize: 46,
    activeColor: "#FFD700",
    inactiveColor: "#FFFFFF",
    outlineColor: "#000000",
    outlineWidth: 3,
    shadowDepth: 2,
    bold: true,
    italic: false,
    position: "bottom",
    highlightMode: "sweep",
    visibleLines: 3,
    scrollMode: "scrolling",
    bgType: "gradient",
    bgColor1: "#0f172a",
    bgColor2: "#3b0764",
    bgBlur: 0,
    bgDim: 35,
  },
  bgMediaUrl: null,
  bgMediaType: null,
};

// DOM Elements
const $ = (id) => document.getElementById(id);
const statusBar = $("statusBar");
const statusText = $("statusText");

function showStatus(msg) {
  statusText.textContent = msg;
  statusBar.classList.remove("hidden");
}
function hideStatus() {
  statusBar.classList.add("hidden");
}

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function getCurrentTime() {
  if (!state.isPlaying || !state.audioCtx) return state.startOffset;
  const elapsed = state.audioCtx.currentTime - state.startCtxTime;
  return Math.min(state.duration, state.startOffset + elapsed);
}

// ============================================================
// AUDIO ENGINE (Web Audio API Multi-Track)
// ============================================================
function ensureAudioCtx() {
  if (!state.audioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    state.audioCtx = new Ctx();
  }
  if (state.audioCtx.state === "suspended") {
    state.audioCtx.resume();
  }
}

async function fetchDecodeAudio(url) {
  ensureAudioCtx();
  const res = await fetch(apiUrl(url));
  if (!res.ok) throw new Error(`Error cargando audio: ${res.status}`);
  const arr = await res.arrayBuffer();
  return await state.audioCtx.decodeAudioData(arr);
}

function effectiveGain(stem) {
  const anySolo = Object.values(state.soloed).some(Boolean);
  if (anySolo && !state.soloed[stem]) return 0;
  if (state.muted[stem]) return 0;
  return state.gains[stem];
}

function applyAllGains() {
  for (const stem of ["vocals", "backing", "drums", "bass", "guitar", "other"]) {
    if (state.gainNodes[stem]) {
      state.gainNodes[stem].gain.setTargetAtTime(effectiveGain(stem), state.audioCtx.currentTime, 0.015);
    }
  }
}

function stopSources() {
  for (const key of Object.keys(state.sources)) {
    try {
      state.sources[key].onended = null;
      state.sources[key].stop();
      state.sources[key].disconnect();
    } catch {}
  }
  state.sources = {};
}

function playFrom(offset) {
  if (!state.projectId) return;
  ensureAudioCtx();
  stopSources();

  const clamped = Math.max(0, Math.min(state.duration - 0.05, offset));
  state.startOffset = clamped;
  state.startCtxTime = state.audioCtx.currentTime;
  state.isPlaying = true;

  const trackKeys = state.separated ? ["vocals", "backing", "drums", "bass", "guitar", "other"] : ["original"];
  trackKeys.forEach((key, idx) => {
    const buf = state.buffers[key];
    if (!buf) return;
    const src = state.audioCtx.createBufferSource();
    src.buffer = buf;

    const gainNode = state.audioCtx.createGain();
    gainNode.gain.value = key === "original" ? 1.0 : effectiveGain(key);
    src.connect(gainNode);
    gainNode.connect(state.audioCtx.destination);

    if (key !== "original") {
      state.gainNodes[key] = gainNode;
    }

    if (idx === 0) {
      src.onended = () => {
        if (state.isPlaying && getCurrentTime() >= state.duration - 0.15) {
          stopPlayback();
        }
      };
    }

    src.start(0, clamped);
    state.sources[key] = src;
  });

  $("playPauseBtn").textContent = "⏸ Pausar";
  if (state.bgMediaType === "video") {
    $("stageBgVideo").play().catch(() => {});
  }
  startRenderLoop();
}

function pausePlayback() {
  if (!state.isPlaying) return;
  state.startOffset = getCurrentTime();
  state.isPlaying = false;
  stopSources();
  $("playPauseBtn").textContent = "▶ Reproducir";
  if (state.bgMediaType === "video") {
    $("stageBgVideo").pause();
  }
  renderFrame();
}

function stopPlayback() {
  state.isPlaying = false;
  state.startOffset = 0;
  stopSources();
  $("playPauseBtn").textContent = "▶ Reproducir";
  if (state.bgMediaType === "video") {
    $("stageBgVideo").pause();
  }
  renderFrame();
}

// ============================================================
// WAVEFORM & STAGE RENDERING
// ============================================================
function drawWaveform(currentTime) {
  const canvas = $("waveformCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!state.peaks.length) return;
  const progress = state.duration > 0 ? currentTime / state.duration : 0;
  const barW = w / state.peaks.length;

  for (let i = 0; i < state.peaks.length; i++) {
    const x = i * barW;
    const val = state.peaks[i];
    const barH = Math.max(3, val * (h - 10));
    const y = (h - barH) / 2;
    const pct = i / state.peaks.length;
    ctx.fillStyle = pct <= progress ? "#ec4899" : "#334155";
    ctx.fillRect(x, y, Math.max(1, barW - 1), barH);
  }

  // Playhead
  const px = progress * w;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(px - 1, 0, 2, h);
}

function _renderWordSweepHtml(line, t) {
  const words = line.words && line.words.length ? line.words : [{ word: line.text, start: line.start, end: line.end }];
  return words
    .map((w) => {
      let pct = 0;
      if (t >= w.end) pct = 100;
      else if (t > w.start) {
        if (state.style.highlightMode === "instant") {
          pct = 100;
        } else {
          pct = ((t - w.start) / Math.max(0.05, w.end - w.start)) * 100;
        }
      }
      const bg = `linear-gradient(to right, ${state.style.activeColor} ${pct.toFixed(1)}%, ${state.style.inactiveColor} ${pct.toFixed(1)}%)`;
      return `<span class="k-word" style="background-image:${bg}">${escapeHtml(w.word)}</span>`;
    })
    .join(" ");
}

function renderLyricsOnStage(t) {
  const overlay = $("lyricsOverlay");

  if (!state.lines.length) {
    overlay.innerHTML = `<div class="karaoke-line current">${
      state.projectId
        ? "Genera o pega la letra en el panel derecho"
        : "Sube un archivo MP3 para comenzar tu karaoke"
    }</div>`;
    return;
  }

  const N = Math.max(1, Math.min(4, Number(state.style.visibleLines) || 3));
  const mode = state.style.scrollMode || "scrolling";

  let activeIdx = state.lines.findIndex((l) => t >= l.start && t <= l.end);
  let upcomingIdx = state.lines.findIndex((l) => l.start > t);

  const slotsHtml = [];

  if (mode === "page" && N > 1) {
    const refIdx = activeIdx >= 0 ? activeIdx : (upcomingIdx >= 0 ? upcomingIdx : state.lines.length - 1);
    const pageStart = Math.floor(refIdx / N) * N;
    const pageLines = state.lines.slice(pageStart, pageStart + N);
    pageLines.forEach((ln) => {
      if (t >= ln.start && t <= ln.end) {
        slotsHtml.push(`<div class="karaoke-line current">${_renderWordSweepHtml(ln, t)}</div>`);
      } else if (t > ln.end) {
        slotsHtml.push(`<div class="karaoke-line sung" style="color:${state.style.activeColor}">${escapeHtml(ln.text)}</div>`);
      } else {
        slotsHtml.push(`<div class="karaoke-line upcoming-same" style="color:${state.style.inactiveColor}">${escapeHtml(ln.text)}</div>`);
      }
    });
  } else {
    // Modo 'scrolling' o 'active_top'
    const nextCls = mode === "active_top" ? "next" : "upcoming-same";
    if (activeIdx >= 0) {
      slotsHtml.push(`<div class="karaoke-line current">${_renderWordSweepHtml(state.lines[activeIdx], t)}</div>`);
      for (let off = 1; off < N; off++) {
        const nxt = state.lines[activeIdx + off];
        if (!nxt) break;
        slotsHtml.push(`<div class="karaoke-line ${nextCls}" style="color:${state.style.inactiveColor}">${escapeHtml(nxt.text)}</div>`);
      }
    } else if (upcomingIdx >= 0) {
      for (let off = 0; off < N; off++) {
        const up = state.lines[upcomingIdx + off];
        if (!up) break;
        slotsHtml.push(`<div class="karaoke-line ${nextCls}" style="color:${state.style.inactiveColor}">${escapeHtml(up.text)}</div>`);
      }
    } else {
      slotsHtml.push(`<div class="karaoke-line current">♪ ♫ ♪</div>`);
    }
  }

  overlay.innerHTML = slotsHtml.join("");

  // Resaltar línea activa en el editor
  document.querySelectorAll(".lyric-item").forEach((el, idx) => {
    el.classList.toggle("active-line", idx === activeIdx);
  });
}

function renderFrame() {
  const t = getCurrentTime();
  $("currentTimeLabel").textContent = fmtTime(t);
  drawWaveform(t);
  renderLyricsOnStage(t);
}

function startRenderLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  const tick = () => {
    renderFrame();
    if (state.isPlaying) {
      state.rafId = requestAnimationFrame(tick);
    }
  };
  state.rafId = requestAnimationFrame(tick);
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

// ============================================================
// STYLE & BACKGROUND LIVE PREVIEW
// ============================================================
function applyStageStyle() {
  const s = state.style;
  const stage = $("karaokeStage");
  const overlay = $("lyricsOverlay");
  const img = $("stageBgImg");
  const vid = $("stageBgVideo");
  const dim = $("stageDimLayer");

  overlay.classList.remove("pos-bottom", "pos-center", "pos-top");
  overlay.classList.add(`pos-${s.position}`);

  // Escala aproximada del stage (ancho real vs 1280)
  const scale = Math.max(0.45, stage.clientWidth / 1280);
  overlay.style.fontFamily = `"${s.fontFamily}", sans-serif`;
  overlay.style.fontSize = `${Math.round(s.fontSize * scale)}px`;
  overlay.style.fontWeight = s.bold ? "800" : "500";
  overlay.style.fontStyle = s.italic ? "italic" : "normal";

  const ow = s.outlineWidth * scale;
  overlay.style.webkitTextStroke = ow > 0 ? `${ow.toFixed(1)}px ${s.outlineColor}` : "0px";
  overlay.style.textShadow = `0 2px 6px rgba(0,0,0,0.85)`;
  overlay.style.color = s.inactiveColor;

  // Fondo
  img.classList.add("hidden");
  vid.classList.add("hidden");
  if (s.bgType === "solid") {
    stage.style.background = s.bgColor1;
  } else if (s.bgType === "gradient") {
    stage.style.background = `linear-gradient(135deg, ${s.bgColor1}, ${s.bgColor2})`;
  } else if (s.bgType === "image" && state.bgMediaUrl && state.bgMediaType === "image") {
    img.src = apiUrl(state.bgMediaUrl);
    img.style.filter = `blur(${s.bgBlur}px)`;
    img.classList.remove("hidden");
  } else if (s.bgType === "video" && state.bgMediaUrl && state.bgMediaType === "video") {
    const fullVidUrl = apiUrl(state.bgMediaUrl);
    if (vid.src !== fullVidUrl && !vid.src.endsWith(state.bgMediaUrl)) {
      vid.src = fullVidUrl;
    }
    vid.style.filter = `blur(${s.bgBlur}px)`;
    vid.classList.remove("hidden");
    if (state.isPlaying) vid.play().catch(() => {});
  }

  dim.style.background = `rgba(0, 0, 0, ${s.bgType === "image" || s.bgType === "video" ? s.bgDim / 100 : 0.12})`;
  renderFrame();
}

window.addEventListener("resize", applyStageStyle);

// ============================================================
// LYRICS EDITOR UI
// ============================================================
function rebuildWordsFromText(line) {
  const parts = line.text.trim().split(/\s+/).filter(Boolean);
  if (!parts.length) {
    line.words = [];
    return;
  }
  const dur = Math.max(0.2, line.end - line.start);
  const step = dur / parts.length;
  line.words = parts.map((w, i) => ({
    word: w,
    start: Number((line.start + i * step).toFixed(3)),
    end: Number((line.start + (i + 1) * step).toFixed(3)),
  }));
}

function renderLyricsEditor() {
  const container = $("lyricsEditorList");
  if (!state.lines.length) {
    container.innerHTML = `<div class="empty-hint">No hay líneas aún. Usa <b>Auto-Letra IA</b>, <b>Pegar Letra</b> o <b>+ Línea</b>.</div>`;
    return;
  }

  container.innerHTML = "";
  state.lines.forEach((ln, idx) => {
    const item = document.createElement("div");
    item.className = "lyric-item";
    item.innerHTML = `
      <div class="lyric-item-top">
        <button class="mini-btn jump-btn" title="Ir a este momento">▶</button>
        <span>Inicio:</span>
        <input type="number" step="0.1" class="time-input start-inp" value="${ln.start.toFixed(2)}" />
        <span>Fin:</span>
        <input type="number" step="0.1" class="time-input end-inp" value="${ln.end.toFixed(2)}" />
        <button class="mini-btn del-btn" style="margin-left:auto;color:#f87171" title="Eliminar">✕</button>
      </div>
      <input type="text" class="lyric-text-input" value="${escapeHtml(ln.text)}" />
    `;

    item.querySelector(".jump-btn").onclick = () => {
      if (state.isPlaying) playFrom(ln.start);
      else {
        state.startOffset = ln.start;
        renderFrame();
      }
    };

    item.querySelector(".start-inp").onchange = (e) => {
      ln.start = Math.max(0, parseFloat(e.target.value) || 0);
      if (ln.end <= ln.start) ln.end = ln.start + 0.5;
      rebuildWordsFromText(ln);
      renderFrame();
    };

    item.querySelector(".end-inp").onchange = (e) => {
      ln.end = Math.max(ln.start + 0.2, parseFloat(e.target.value) || ln.start + 1);
      rebuildWordsFromText(ln);
      renderFrame();
    };

    item.querySelector(".lyric-text-input").oninput = (e) => {
      ln.text = e.target.value;
      rebuildWordsFromText(ln);
      renderFrame();
    };

    item.querySelector(".del-btn").onclick = () => {
      state.lines.splice(idx, 1);
      renderLyricsEditor();
      renderFrame();
    };

    container.appendChild(item);
  });
}

// ============================================================
// TAP-TO-SYNC
// ============================================================
function triggerTapSync() {
  if (!state.tapSyncActive || !state.lines.length) return;
  const t = Number(getCurrentTime().toFixed(3));
  if (state.tapIndex >= state.lines.length) {
    state.tapIndex = 0;
  }
  if (state.tapIndex > 0) {
    state.lines[state.tapIndex - 1].end = Math.max(state.lines[state.tapIndex - 1].start + 0.3, t - 0.05);
    rebuildWordsFromText(state.lines[state.tapIndex - 1]);
  }
  const cur = state.lines[state.tapIndex];
  cur.start = t;
  cur.end = Math.min(state.duration, t + 3.5);
  rebuildWordsFromText(cur);
  state.tapIndex++;
  renderLyricsEditor();
  renderFrame();
}

// ============================================================
// DETECCIÓN DE MOTOR LOCAL / MODO AUTÓNOMO
// ============================================================
let healthTimer = null;

async function checkBackendHealth() {
  try {
    const ctrl = new AbortController();
    const tid = setTimeout(() => ctrl.abort(), 2200);
    const res = await fetch(apiUrl("/api/health"), { signal: ctrl.signal });
    clearTimeout(tid);
    if (res.ok) {
      state.backendOnline = true;
      state.browserMode = false;
      $("setupModal").classList.add("hidden");
      if (healthTimer) {
        clearInterval(healthTimer);
        healthTimer = null;
      }
      return true;
    }
  } catch {}
  state.backendOnline = false;
  return false;
}

function showSetupModalIfNeeded() {
  if (IS_LOCAL_HOST || state.backendOnline || state.browserMode) return;
  $("setupModal").classList.remove("hidden");
  if (!healthTimer) {
    healthTimer = setInterval(checkBackendHealth, 2500);
  }
}

$("retryBackendBtn").onclick = async () => {
  const ok = await checkBackendHealth();
  if (!ok) alert("Aún no se detecta el motor en http://127.0.0.1:8765. Ejecuta el instalador o el acceso directo.");
};

$("downloadInstallerBtn").onclick = () => {
  const bat = [
    "@echo off",
    "chcp 65001 >nul",
    "title PrimeraZonaKaraoke - Instalador y Motor Autonomo",
    "set \"INSTALL_DIR=C:\\PrimeraZonaKaraoke\"",
    "if exist \"%INSTALL_DIR%\\app.py\" if exist \"%INSTALL_DIR%\\.venv\\Scripts\\python.exe\" (",
    "    echo [OK] PrimeraZonaKaraoke ya esta instalado. Iniciando motor...",
    "    cd /d \"%INSTALL_DIR%\"",
    "    start \"\" http://127.0.0.1:8765",
    "    \"%INSTALL_DIR%\\.venv\\Scripts\\python.exe\" app.py",
    "    pause",
    "    exit /b 0",
    ")",
    "set \"PY_CMD=\"",
    "where python >nul 2>&1 && set \"PY_CMD=python\"",
    "if \"%PY_CMD%\"==\"\" if exist \"%LocalAppData%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=%LocalAppData%\\Programs\\Python\\Python312\\python.exe\"",
    "if \"%PY_CMD%\"==\"\" if exist \"%LocalAppData%\\Programs\\Python\\Python313\\python.exe\" set \"PY_CMD=%LocalAppData%\\Programs\\Python\\Python313\\python.exe\"",
    "if \"%PY_CMD%\"==\"\" if exist \"%LocalAppData%\\Programs\\Python\\Python314\\python.exe\" set \"PY_CMD=%LocalAppData%\\Programs\\Python\\Python314\\python.exe\"",
    "if \"%PY_CMD%\"==\"\" (",
    "    echo [1/4] Instalando Python 3.12 automaticamente...",
    "    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements",
    "    if exist \"%LocalAppData%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=%LocalAppData%\\Programs\\Python\\Python312\\python.exe\"",
    ")",
    "if \"%PY_CMD%\"==\"\" (",
    "    echo [ERROR] No se encontro Python. Instalalo desde https://www.python.org/downloads/ marcando 'Add Python to PATH' y vuelve a ejecutar este archivo.",
    "    pause",
    "    exit /b 1",
    ")",
    "echo [2/4] Descargando PrimeraZonaKaraoke...",
    "if not exist \"%INSTALL_DIR%\" mkdir \"%INSTALL_DIR%\"",
    "powershell -NoProfile -ExecutionPolicy Bypass -Command \"Invoke-WebRequest -Uri 'https://primerazonakaraoke.web.app/downloads/PrimeraZonaKaraoke_Bundle.zip' -OutFile '%INSTALL_DIR%\\bundle.zip'\"",
    "if %errorlevel% neq 0 ( echo [ERROR] Fallo la descarga del paquete. & pause & exit /b 1 )",
    "echo [3/4] Extrayendo archivos y creando entorno virtual...",
    "powershell -NoProfile -ExecutionPolicy Bypass -Command \"Expand-Archive -Path '%INSTALL_DIR%\\bundle.zip' -DestinationPath '%INSTALL_DIR%' -Force; Remove-Item '%INSTALL_DIR%\\bundle.zip' -Force\"",
    "cd /d \"%INSTALL_DIR%\"",
    "\"%PY_CMD%\" -m venv .venv",
    "if %errorlevel% neq 0 ( echo [ERROR] No se pudo crear el entorno virtual. & pause & exit /b 1 )",
    "\"%INSTALL_DIR%\\.venv\\Scripts\\python.exe\" -m pip install --upgrade pip",
    "\"%INSTALL_DIR%\\.venv\\Scripts\\pip.exe\" install -r requirements.txt",
    "if %errorlevel% neq 0 ( echo [ERROR] Fallo la instalacion de librerias. Revisa tu conexion a internet. & pause & exit /b 1 )",
    "echo [4/4] Creando acceso directo en el Escritorio...",
    "powershell -NoProfile -ExecutionPolicy Bypass -Command \"$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\PrimeraZonaKaraoke Motor.lnk'); $s.TargetPath = '%INSTALL_DIR%\\Iniciar_PrimeraZonaKaraoke.bat'; $s.WorkingDirectory = '%INSTALL_DIR%'; $s.Save()\"",
    "echo [OK] Instalacion completada! Abriendo PrimeraZonaKaraoke...",
    "start \"\" http://127.0.0.1:8765",
    "\"%INSTALL_DIR%\\.venv\\Scripts\\python.exe\" app.py",
    "pause",
  ].join("\r\n");
  const blob = new Blob([bat], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "Instalar_PrimeraZonaKaraoke.bat";
  a.click();
  URL.revokeObjectURL(a.href);
};

$("browserOnlyBtn").onclick = () => {
  state.browserMode = true;
  if (healthTimer) {
    clearInterval(healthTimer);
    healthTimer = null;
  }
  $("setupModal").classList.add("hidden");
};

function _computePeaksFromBuffer(audioBuf, numPeaks = 360) {
  const ch = audioBuf.getChannelData(0);
  const step = Math.max(1, Math.floor(ch.length / numPeaks));
  const peaks = [];
  let maxP = 0.001;
  for (let i = 0; i < numPeaks; i++) {
    let pk = 0;
    const start = i * step;
    const end = Math.min(ch.length, start + step);
    for (let j = start; j < end; j += 8) {
      const v = Math.abs(ch[j]);
      if (v > pk) pk = v;
    }
    peaks.push(pk);
    if (pk > maxP) maxP = pk;
  }
  return peaks.map((p) => Number((p / maxP).toFixed(4)));
}

function _buildClientKaraokeBuffers(origBuf) {
  const sr = origBuf.sampleRate;
  const len = origBuf.length;
  const L = origBuf.getChannelData(0);
  const R = origBuf.numberOfChannels > 1 ? origBuf.getChannelData(1) : L;

  const vocalsBuf = state.audioCtx.createBuffer(2, len, sr);
  const instBuf = state.audioCtx.createBuffer(2, len, sr);
  const silentBuf = state.audioCtx.createBuffer(2, len, sr);

  const vL = vocalsBuf.getChannelData(0);
  const vR = vocalsBuf.getChannelData(1);
  const iL = instBuf.getChannelData(0);
  const iR = instBuf.getChannelData(1);

  for (let i = 0; i < len; i++) {
    const mid = 0.5 * (L[i] + R[i]);
    const side = 0.5 * (L[i] - R[i]);
    vL[i] = mid * 0.65;
    vR[i] = mid * 0.65;
    iL[i] = side;
    iR[i] = -side;
  }
  return { vocals: vocalsBuf, backing: silentBuf, drums: instBuf, bass: silentBuf, guitar: silentBuf, other: silentBuf };
}

// ============================================================
// EVENT HANDLERS
// ============================================================
$("audioFileInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  stopPlayback();

  // Si el motor no está conectado, ofrecer/usar modo navegador automáticamente
  if (!state.backendOnline && !state.browserMode) {
    const ok = await checkBackendHealth();
    if (!ok) {
      state.browserMode = true;
    }
  }

  if (state.browserMode) {
    showStatus(`Cargando "${file.name}" en Modo Navegador...`);
    try {
      ensureAudioCtx();
      const arr = await file.arrayBuffer();
      const origBuf = await state.audioCtx.decodeAudioData(arr);
      state.projectId = "browser-local";
      state.duration = origBuf.duration;
      state.origDuration = origBuf.duration;
      state.peaks = _computePeaksFromBuffer(origBuf);
      state.buffers = _buildClientKaraokeBuffers(origBuf);
      state.separated = true;
      state.useRemix = false;
      state.lines = [];

      const cleanName = file.name.replace(/\.[^/.]+$/, "");
      $("songTitleInput").value = cleanName;
      $("durationLabel").textContent = fmtTime(state.duration);
      [
        "playPauseBtn", "stopBtn", "rewBtn", "fwdBtn",
        "pasteLyricsBtn", "lrcFileInput", "tapSyncToggleBtn",
        "addLineBtn", "bgMediaInput", "exportLrcBtn",
      ].forEach((id) => ($(id).disabled = false));
      document.querySelectorAll(".stem-slider").forEach((sl) => (sl.disabled = false));
      renderLyricsEditor();
      applyStageStyle();
      hideStatus();
    } catch (err) {
      hideStatus();
      alert("No se pudo decodificar el archivo de audio: " + err.message);
    }
    return;
  }

  showStatus(`Subiendo y preparando "${file.name}"...`);

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch(apiUrl("/api/upload"), { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error al subir audio");

    state.projectId = data.project_id;
    state.duration = data.duration;
    state.origDuration = data.duration;
    state.origBpm = data.bpm || 100;
    state.peaks = data.peaks;
    state.separated = false;
    state.useRemix = false;
    state.activeRemixVersionId = null;
    state.coverVersions = [];
    state.selectedCoverVersion = null;
    state.appliedTempoRatio = 1.0;
    state.lines = [];
    state.buffers = {};

    const cleanName = file.name.replace(/\.[^/.]+$/, "");
    $("songTitleInput").value = cleanName;
    $("durationLabel").textContent = fmtTime(state.duration);
    $("origBpmLabel").textContent = `${state.origBpm} BPM`;
    $("targetBpmLabel").textContent = `${Math.round(state.origBpm)} BPM`;
    $("targetBpmSlider").value = Math.round(state.origBpm);
    $("bpmSliderVal").textContent = Math.round(state.origBpm);
    $("generateCoverBtn").disabled = false;
    $("customLoopInput").disabled = false;
    $("customLoopStatus").classList.add("hidden");
    state.useCustomLoop = false;
    $("coverPlayerCard").classList.add("hidden");
    $("coverVersionsList").innerHTML = "";
    $("revertOriginalBtn").classList.add("hidden");

    showStatus("Decodificando audio para vista previa...");
    state.buffers.original = await fetchDecodeAudio(data.original_url);

    // Habilitar controles
    [
      "separateBtn",
      "playPauseBtn",
      "stopBtn",
      "rewBtn",
      "fwdBtn",
      "autoSyncBtn",
      "pasteLyricsBtn",
      "lrcFileInput",
      "tapSyncToggleBtn",
      "addLineBtn",
      "bgMediaInput",
      "exportLrcBtn",
    ].forEach((id) => ($(id).disabled = false));

    $("exportMp3Btn").disabled = true;
    $("exportMp4Btn").disabled = true;

    renderLyricsEditor();
    applyStageStyle();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("separateBtn").onclick = async () => {
  if (!state.projectId) return;
  const mode = $("sepModeSelect").value;
  pausePlayback();
  showStatus(
    mode.startsWith("htdemucs")
      ? "Separando con Demucs IA (alta precisión en 4 pistas; la primera vez descarga el modelo)..."
      : mode === "onnx"
      ? "Separando con IA MDX-Net (la primera vez descarga el modelo ~65MB)..."
      : "Separando voz, batería, bajo e instrumentos (DSP Espectral)..."
  );

  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/separate`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error separando pistas");

    showStatus("Cargando las 6 pistas (Voz, Coros, Batería, Bajo, Guitarra, Otros)...");
    const [vocals, backing, drums, bass, guitar, other] = await Promise.all([
      fetchDecodeAudio(data.stems.vocals),
      fetchDecodeAudio(data.stems.backing),
      fetchDecodeAudio(data.stems.drums),
      fetchDecodeAudio(data.stems.bass),
      fetchDecodeAudio(data.stems.guitar),
      fetchDecodeAudio(data.stems.other),
    ]);

    state.buffers = { vocals, backing, drums, bass, guitar, other };
    state.origStemsUrl = data.stems;
    state.separated = true;
    state.useRemix = false;

    document.querySelectorAll(".stem-slider").forEach((sl) => (sl.disabled = false));
    $("exportMp3Btn").disabled = false;
    $("exportMp4Btn").disabled = false;
    $("generateCoverBtn").disabled = false;

    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

// Sliders & Mute/Solo
document.querySelectorAll(".stem-row").forEach((row) => {
  const stem = row.dataset.stem;
  const slider = row.querySelector(".stem-slider");
  const valLabel = row.querySelector(".stem-val");
  const muteBtn = row.querySelector(".mute-btn");
  const soloBtn = row.querySelector(".solo-btn");

  slider.oninput = () => {
    state.gains[stem] = Number(slider.value) / 100;
    valLabel.textContent = `${slider.value}%`;
    applyAllGains();
  };

  muteBtn.onclick = () => {
    state.muted[stem] = !state.muted[stem];
    muteBtn.classList.toggle("active-mute", state.muted[stem]);
    applyAllGains();
  };

  soloBtn.onclick = () => {
    state.soloed[stem] = !state.soloed[stem];
    soloBtn.classList.toggle("active-solo", state.soloed[stem]);
    applyAllGains();
  };
});

// Presets rápidos
document.querySelectorAll(".btn-chip").forEach((btn) => {
  btn.onclick = () => {
    const p = btn.dataset.preset;
    const map = {
      karaoke_coros: { vocals: 0, backing: 100, drums: 100, bass: 100, guitar: 100, other: 100 },
      karaoke: { vocals: 0, backing: 0, drums: 100, bass: 100, guitar: 100, other: 100 },
      acapella: { vocals: 100, backing: 0, drums: 0, bass: 0, guitar: 0, other: 0 },
      solocoros: { vocals: 0, backing: 100, drums: 0, bass: 0, guitar: 0, other: 0 },
      original: { vocals: 100, backing: 100, drums: 100, bass: 100, guitar: 100, other: 100 },
    }[p];
    if (!map) return;

    state.muted = { vocals: false, backing: false, drums: false, bass: false, guitar: false, other: false };
    state.soloed = { vocals: false, backing: false, drums: false, bass: false, guitar: false, other: false };
    document.querySelectorAll(".mute-btn").forEach((b) => b.classList.remove("active-mute"));
    document.querySelectorAll(".solo-btn").forEach((b) => b.classList.remove("active-solo"));

    for (const [stem, pct] of Object.entries(map)) {
      state.gains[stem] = pct / 100;
      const row = document.querySelector(`.stem-row[data-stem="${stem}"]`);
      row.querySelector(".stem-slider").value = pct;
      row.querySelector(".stem-val").textContent = `${pct}%`;
    }
    applyAllGains();
  };
});

$("pitchSlider").oninput = () => {
  const v = Number($("pitchSlider").value);
  $("pitchVal").textContent = v > 0 ? `+${v}` : `${v}`;
};

// Transport
$("playPauseBtn").onclick = () => {
  if (state.isPlaying) pausePlayback();
  else playFrom(state.startOffset);
};
$("stopBtn").onclick = stopPlayback;
$("rewBtn").onclick = () => {
  const t = Math.max(0, getCurrentTime() - 5);
  if (state.isPlaying) playFrom(t);
  else {
    state.startOffset = t;
    renderFrame();
  }
};
$("fwdBtn").onclick = () => {
  const t = Math.min(state.duration - 0.1, getCurrentTime() + 5);
  if (state.isPlaying) playFrom(t);
  else {
    state.startOffset = t;
    renderFrame();
  }
};

$("waveformCanvas").onclick = (e) => {
  if (!state.projectId || !state.duration) return;
  const rect = e.target.getBoundingClientRect();
  const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const t = pct * state.duration;
  if (state.isPlaying) playFrom(t);
  else {
    state.startOffset = t;
    renderFrame();
  }
};

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    $(btn.dataset.tab).classList.add("active");
  };
});

// Auto-Sync Whisper
$("autoSyncBtn").onclick = async () => {
  if (!state.projectId) return;
  showStatus("Transcribiendo y sincronizando letra automáticamente con IA Whisper...");
  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/transcribe`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_size: $("whisperModelSelect").value,
        language: $("whisperLangSelect").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error en transcripción");
    state.lines = data.lines;
    renderLyricsEditor();
    renderFrame();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

// Pegar Letra
$("pasteLyricsBtn").onclick = () => $("pasteModal").classList.remove("hidden");
$("cancelPasteBtn").onclick = () => $("pasteModal").classList.add("hidden");
$("confirmPasteBtn").onclick = async () => {
  const text = $("pasteTextarea").value.trim();
  if (!text || !state.projectId) return;
  $("pasteModal").classList.add("hidden");
  if (state.browserMode) {
    const rawLines = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const step = Math.max(1.0, (state.duration * 0.9) / Math.max(1, rawLines.length));
    state.lines = rawLines.map((txt, idx) => {
      const start = Number((state.duration * 0.05 + idx * step).toFixed(2));
      const end = Number((start + step - 0.1).toFixed(2));
      const ln = { id: Math.random().toString(36).slice(2, 10), start, end, text: txt, words: [] };
      rebuildWordsFromText(ln);
      return ln;
    });
    renderLyricsEditor();
    renderFrame();
    return;
  }
  showStatus("Alineando letra con los segmentos vocales...");
  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/align-text`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error alineando letra");
    state.lines = data.lines;
    renderLyricsEditor();
    renderFrame();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

// Importar LRC
$("lrcFileInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file || !state.projectId) return;
  const lrcText = await file.text();
  const res = await fetch(apiUrl(`/api/projects/${state.projectId}/parse-lrc`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lrc_text: lrcText }),
  });
  const data = await res.json();
  if (res.ok) {
    state.lines = data.lines;
    renderLyricsEditor();
    renderFrame();
  }
};

// Tap-to-Sync
$("tapSyncToggleBtn").onclick = () => {
  state.tapSyncActive = !state.tapSyncActive;
  state.tapIndex = 0;
  $("tapSyncBar").classList.toggle("hidden", !state.tapSyncActive);
  $("tapSyncToggleBtn").classList.toggle("btn-accent", state.tapSyncActive);
};
$("tapMarkBtn").onclick = triggerTapSync;

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  if (e.code === "Space") {
    e.preventDefault();
    if (state.tapSyncActive && state.isPlaying) {
      triggerTapSync();
    } else if (state.projectId) {
      $("playPauseBtn").click();
    }
  }
});

// Offset global y agregar línea
document.querySelectorAll(".offset-btn").forEach((btn) => {
  btn.onclick = () => {
    const delta = parseFloat(btn.dataset.delta);
    state.lines.forEach((ln) => {
      ln.start = Math.max(0, Number((ln.start + delta).toFixed(3)));
      ln.end = Math.max(ln.start + 0.2, Number((ln.end + delta).toFixed(3)));
      if (ln.words) {
        ln.words.forEach((w) => {
          w.start = Math.max(0, Number((w.start + delta).toFixed(3)));
          w.end = Math.max(w.start + 0.05, Number((w.end + delta).toFixed(3)));
        });
      }
    });
    renderLyricsEditor();
    renderFrame();
  };
});

$("addLineBtn").onclick = () => {
  const t = Number(getCurrentTime().toFixed(2));
  state.lines.push({
    id: Math.random().toString(36).slice(2, 10),
    start: t,
    end: Math.min(state.duration || t + 3, t + 3),
    text: "Nueva línea de karaoke",
    words: [],
  });
  rebuildWordsFromText(state.lines[state.lines.length - 1]);
  state.lines.sort((a, b) => a.start - b.start);
  renderLyricsEditor();
  renderFrame();
};

// Style controls
const bindStyle = (id, key, transform = (v) => v, labelId = null) => {
  $(id).oninput = (e) => {
    const val = e.target.type === "checkbox" ? e.target.checked : transform(e.target.value);
    state.style[key] = val;
    if (labelId) $(labelId).textContent = val;
    applyStageStyle();
  };
};

bindStyle("fontFamilySelect", "fontFamily");
bindStyle("fontSizeSlider", "fontSize", Number, "fontSizeVal");
bindStyle("activeColorInput", "activeColor");
bindStyle("inactiveColorInput", "inactiveColor");
bindStyle("outlineColorInput", "outlineColor");
bindStyle("outlineWidthSlider", "outlineWidth", Number, "outlineWidthVal");
bindStyle("positionSelect", "position");
bindStyle("highlightModeSelect", "highlightMode");
bindStyle("visibleLinesSelect", "visibleLines", Number);
bindStyle("scrollModeSelect", "scrollMode");
bindStyle("boldCheck", "bold");
bindStyle("italicCheck", "italic");
bindStyle("bgTypeSelect", "bgType");
bindStyle("bgColor1Input", "bgColor1");
bindStyle("bgColor2Input", "bgColor2");
bindStyle("bgBlurSlider", "bgBlur", Number, "bgBlurVal");
bindStyle("bgDimSlider", "bgDim", Number, "bgDimVal");

// Subir Imagen o Video de Fondo
$("bgMediaInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file || !state.projectId) return;
  if (state.browserMode) {
    const isVid = file.type.startsWith("video/");
    state.bgMediaUrl = URL.createObjectURL(file);
    state.bgMediaType = isVid ? "video" : "image";
    state.style.bgType = state.bgMediaType;
    $("bgTypeSelect").value = state.bgMediaType;
    applyStageStyle();
    return;
  }
  showStatus("Subiendo fondo personalizado...");
  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/upload-bg`), {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error subiendo fondo");
    state.bgMediaUrl = data.bg_url;
    state.bgMediaType = data.bg_type;
    state.style.bgType = data.bg_type;
    $("bgTypeSelect").value = data.bg_type;
    applyStageStyle();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

// ============================================================
// COVER / RITMO / GÉNERO
// ============================================================
document.querySelectorAll(".genre-card").forEach((card) => {
  card.onclick = () => {
    document.querySelectorAll(".genre-card").forEach((c) => c.classList.remove("active"));
    card.classList.add("active");
    state.selectedGenre = card.dataset.genre;
    const recBpm = card.dataset.bpm ? Number(card.dataset.bpm) : Math.round(state.origBpm);
    $("targetBpmSlider").value = recBpm;
    $("bpmSliderVal").textContent = recBpm;
    $("targetBpmLabel").textContent = `${recBpm} BPM`;
  };
});

$("targetBpmSlider").oninput = () => {
  const v = $("targetBpmSlider").value;
  $("bpmSliderVal").textContent = v;
  $("targetBpmLabel").textContent = `${v} BPM`;
};

$("remixIntensitySlider").oninput = () => {
  $("intensityVal").textContent = $("remixIntensitySlider").value;
};

function rescaleLyricsTimestamps(newTempoRatio) {
  const factor = state.appliedTempoRatio / newTempoRatio;
  if (Math.abs(factor - 1.0) < 0.005) return;
  state.lines.forEach((ln) => {
    ln.start = Number((ln.start * factor).toFixed(3));
    ln.end = Number((ln.end * factor).toFixed(3));
    if (ln.words) {
      ln.words.forEach((w) => {
        w.start = Number((w.start * factor).toFixed(3));
        w.end = Number((w.end * factor).toFixed(3));
      });
    }
  });
  state.appliedTempoRatio = newTempoRatio;
  renderLyricsEditor();
}

function selectCoverVersion(ver, autoPlay = true) {
  state.selectedCoverVersion = ver;
  $("coverActiveLabel").textContent = `${ver.style.toUpperCase()} • ${ver.target_bpm} BPM`;
  $("coverPlayerCard").classList.remove("hidden");

  const audioEl = $("coverStudioAudio");
  const url = apiUrl(state.coverVoiceMode === "full" ? ver.full_url : ver.karaoke_url);
  audioEl.src = url;
  if (autoPlay) audioEl.play().catch(() => {});

  // Actualizar chips de versiones
  const listEl = $("coverVersionsList");
  listEl.innerHTML = "";
  state.coverVersions.forEach((v, idx) => {
    const chip = document.createElement("button");
    chip.className = `mini-btn ${v.version_id === ver.version_id ? "active-solo" : ""}`;
    chip.textContent = `v${idx + 1}: ${v.style}`;
    chip.onclick = () => selectCoverVersion(v, true);
    listEl.appendChild(chip);
  });
}

$("coverPlayKaraokeBtn").onclick = () => {
  state.coverVoiceMode = "karaoke";
  $("coverPlayKaraokeBtn").classList.add("active-solo");
  $("coverPlayFullBtn").classList.remove("active-solo");
  if (state.selectedCoverVersion) selectCoverVersion(state.selectedCoverVersion, true);
};

$("coverPlayFullBtn").onclick = () => {
  state.coverVoiceMode = "full";
  $("coverPlayFullBtn").classList.add("active-solo");
  $("coverPlayKaraokeBtn").classList.remove("active-solo");
  if (state.selectedCoverVersion) selectCoverVersion(state.selectedCoverVersion, true);
};

$("customLoopInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file || !state.projectId) return;
  showStatus(`Analizando loop de batería "${file.name}"...`);
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/upload-loop`), { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error subiendo loop");
    state.useCustomLoop = true;
    $("customLoopLabel").textContent = `🥁 ${data.filename} (${data.loop_bpm} BPM)`;
    $("customLoopStatus").classList.remove("hidden");
    const bpm = Math.round(data.loop_bpm);
    $("targetBpmSlider").value = bpm;
    $("bpmSliderVal").textContent = bpm;
    $("targetBpmLabel").textContent = `${bpm} BPM`;
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("clearLoopBtn").onclick = () => {
  state.useCustomLoop = false;
  $("customLoopInput").value = "";
  $("customLoopStatus").classList.add("hidden");
};

$("generateCoverBtn").onclick = async () => {
  if (!state.projectId) return;
  pausePlayback();

  if (!state.separated) {
    await $("separateBtn").onclick();
    if (!state.separated) return;
  }

  const targetBpm = Number($("targetBpmSlider").value);
  const intensity = Number($("remixIntensitySlider").value) / 100;
  const replaceDrums = $("replaceDrumsCheck").checked;
  const customPrompt = $("coverPromptInput").value.trim();

  showStatus(`Generando versión Cover (${state.selectedGenre.toUpperCase()} a ${targetBpm} BPM)...`);
  try {
    const res = await fetch(apiUrl(`/api/projects/${state.projectId}/remix`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        style: state.selectedGenre,
        target_bpm: targetBpm,
        replace_drums: replaceDrums,
        intensity,
        custom_prompt: customPrompt,
        use_custom_loop: state.useCustomLoop,
        gains: getExportGains(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Error generando cover");

    if (data.target_bpm) {
      $("targetBpmLabel").textContent = `${data.target_bpm} BPM`;
    }
    state.coverVersions.push(data);
    selectCoverVersion(data, true);
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("promoteCoverBtn").onclick = async () => {
  const ver = state.selectedCoverVersion;
  if (!state.projectId || !ver) return;
  pausePlayback();
  $("coverStudioAudio").pause();

  showStatus(`Enviando "${ver.style.toUpperCase()}" como pista principal del karaoke...`);
  try {
    const [vocals, backing, drums, bass, guitar, other] = await Promise.all([
      fetchDecodeAudio(ver.stems.vocals),
      fetchDecodeAudio(ver.stems.backing),
      fetchDecodeAudio(ver.stems.drums),
      fetchDecodeAudio(ver.stems.bass),
      fetchDecodeAudio(ver.stems.guitar),
      fetchDecodeAudio(ver.stems.other),
    ]);

    state.buffers = { vocals, backing, drums, bass, guitar, other };
    state.useRemix = true;
    state.activeRemixVersionId = ver.version_id;
    state.duration = ver.duration;
    state.startOffset = 0;
    $("durationLabel").textContent = fmtTime(state.duration);

    if ($("scaleLyricsCheck").checked && state.lines.length) {
      rescaleLyricsTimestamps(ver.tempo_ratio);
    }

    $("revertOriginalBtn").classList.remove("hidden");
    renderFrame();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("revertOriginalBtn").onclick = async () => {
  if (!state.projectId || !state.origStemsUrl.vocals) return;
  pausePlayback();
  showStatus("Restaurando pistas originales...");
  try {
    const [vocals, backing, drums, bass, guitar, other] = await Promise.all([
      fetchDecodeAudio(state.origStemsUrl.vocals),
      fetchDecodeAudio(state.origStemsUrl.backing),
      fetchDecodeAudio(state.origStemsUrl.drums),
      fetchDecodeAudio(state.origStemsUrl.bass),
      fetchDecodeAudio(state.origStemsUrl.guitar),
      fetchDecodeAudio(state.origStemsUrl.other),
    ]);
    state.buffers = { vocals, backing, drums, bass, guitar, other };
    state.useRemix = false;
    state.duration = state.origDuration;
    state.startOffset = 0;
    $("durationLabel").textContent = fmtTime(state.duration);
    if ($("scaleLyricsCheck").checked && state.lines.length) {
      rescaleLyricsTimestamps(1.0);
    }
    $("revertOriginalBtn").classList.add("hidden");
    renderFrame();
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

// ============================================================
// EXPORTS (MP3, MP4, LRC)
// ============================================================
function getExportGains() {
  return {
    vocals: effectiveGain("vocals"),
    backing: effectiveGain("backing"),
    drums: effectiveGain("drums"),
    bass: effectiveGain("bass"),
    guitar: effectiveGain("guitar"),
    other: effectiveGain("other"),
  };
}

async function downloadBlobFromPost(url, payload, filename) {
  const res = await fetch(apiUrl(url), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Error al exportar");
  }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

$("exportMp3Btn").onclick = async () => {
  if (!state.projectId || !state.separated) return;
  const title = $("songTitleInput").value.trim() || "PrimeraZonaKaraoke";
  showStatus("Generando mezcla MP3 de alta calidad (320kbps)...");
  try {
    await downloadBlobFromPost(
      `/api/projects/${state.projectId}/export/mp3`,
      {
        gains: getExportGains(),
        pitchSemitones: Number($("pitchSlider").value),
        title,
        useRemix: state.useRemix,
        remixVersionId: state.activeRemixVersionId,
      },
      `${title}.mp3`
    );
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("exportMp4Btn").onclick = async () => {
  if (!state.projectId || !state.separated) return;
  const title = $("songTitleInput").value.trim() || "PrimeraZonaKaraoke";
  const resolution = $("exportResSelect").value;
  showStatus(`Renderizando video Karaoke MP4 (${resolution})... esto puede tomar unos segundos.`);
  try {
    await downloadBlobFromPost(
      `/api/projects/${state.projectId}/export/mp4`,
      {
        gains: getExportGains(),
        pitchSemitones: Number($("pitchSlider").value),
        lines: state.lines,
        style: state.style,
        resolution,
        title,
        useRemix: state.useRemix,
        remixVersionId: state.activeRemixVersionId,
      },
      `${title}_Karaoke.mp4`
    );
    hideStatus();
  } catch (err) {
    hideStatus();
    alert(err.message);
  }
};

$("exportLrcBtn").onclick = async () => {
  if (!state.projectId) return;
  const title = $("songTitleInput").value.trim() || "PrimeraZonaKaraoke";
  await downloadBlobFromPost(
    `/api/projects/${state.projectId}/export/lyrics`,
    { lines: state.lines, format: "lrc" },
    `${title}.lrc`
  );
};

applyStageStyle();
checkBackendHealth().then((ok) => {
  if (!ok) showSetupModalIfNeeded();
});
