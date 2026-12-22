# 🎤 PrimeraZonaKaraoke

Estudio profesional de Karaoke y Remix con IA:
- **Separación de 6 pistas** con **Meta Demucs IA (`htdemucs_6s`)**: Voz Principal, Coros, Batería, Bajo, Guitarra e Instrumentos.
- **Auto-Letra IA** con `faster-whisper` (sincronización palabra por palabra), importación `.LRC`, alineación automática y *Tap-to-Sync*.
- **Modo Remix / Ritmo** con loops de batería reales (`TimGM6mb.sf2`) y soporte para subir tus propios loops en `.wav`/`.mp3`.
- **Personalización Visual**: 1 a 4 líneas visibles, modos de avance (Deslizamiento, Bloques, Activa+Siguientes), fuentes, colores, imagen o video de fondo.
- **Exportación**: `.mp3` (320 kbps), `.mp4` (720p/1080p) y `.lrc`/`.srt`.

---

## 🚀 Cómo instalar y usar en cualquier PC (Windows)

### Opción 1: Descarga rápida del paquete (Recomendado)
1. Descarga **`PrimeraZonaKaraoke_Bundle.zip`** desde [Releases](https://github.com/jhonelly30/PrimeraZonaKaraoke/releases/latest) (o desde https://primerazonakaraoke.web.app/).
2. Extrae el ZIP en `C:\PrimeraZonaKaraoke`.
3. Abre una terminal en `C:\PrimeraZonaKaraoke` y ejecuta:
   ```bat
   python -m venv .venv
   .venv\Scripts\pip.exe install -r requirements.txt
   ```
4. Haz doble clic en **`Iniciar_PrimeraZonaKaraoke.bat`** para abrir el estudio en `http://127.0.0.1:8765` (también funciona conectado automáticamente desde https://primerazonakaraoke.web.app/).

### Opción 2: Instalador automático desde la web
Abre **https://primerazonakaraoke.web.app/** en cualquier PC Windows y haz clic en **⬇️ Descargar Instalador (Windows)**.
