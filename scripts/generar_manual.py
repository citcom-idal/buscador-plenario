"""VÍDEO → ÍNDICE: descarga un tutorial de YouTube, lo transcribe y lo hace buscable por minutos.

NO redacta manuales. El asistente cita el minuto exacto del vídeo y remite al manual
oficial cuando existe, así que basta con indexarlo. Idempotente: solo descarga y
transcribe lo que falte.

Flujo:
  1. descarga el audio (wav 16 kHz) a data/sedipualba/videos/,
  2. transcribe con timestamps a data/sedipualba/transcripts/<id>.json,
  3. indexa el vídeo por minutos con src.manuales.ingest.

Uso:
  python scripts/generar_manual.py https://www.youtube.com/watch?v=XXXX --titulo "Módulo X"
  python scripts/generar_manual.py XXXX --transcript data/sedipualba/transcripts/XXXX.json
  python scripts/generar_manual.py --desde-fichero data/sedipualba/videos/enlaces_yt.txt
  python scripts/generar_manual.py URL1 URL2 URL3

Si un vídeo falla, se anota en data/sedipualba/videos/videos_pendientes.txt y el lote sigue
con el siguiente; al reintentar, los que ya van bien desaparecen de ese fichero.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import load_env as _load_env  # noqa: E402
from src.config import get_path, load_config  # noqa: E402

_CFG = load_config()
VIDEOS = get_path(_CFG, "sedipualba.videos")
TRANSCRIPTS = get_path(_CFG, "sedipualba.transcripts")
PENDIENTES = get_path(_CFG, "sedipualba.videos_pendientes")
PY = sys.executable


def _vid_of(s: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{6,})", s)
    return m.group(1) if m else s.strip()


def _ensure_audio(vid: str) -> Path:
    """Audio wav 16 kHz mono en local (descarga solo si falta)."""
    url = f"https://www.youtube.com/watch?v={vid}"
    VIDEOS.mkdir(parents=True, exist_ok=True)
    wav = VIDEOS / f"{vid}.wav"
    if not wav.exists():
        raw = VIDEOS / f"{vid}_a.webm"
        subprocess.run([PY, "-m", "yt_dlp", "--remote-components", "ejs:github", "-q",
                        "-f", "bestaudio", "-o", str(raw), url], check=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(raw), "-ar", "16000", "-ac", "1", str(wav)],
                       check=True, capture_output=True)
        raw.unlink(missing_ok=True)
    return wav


def _ensure_transcript(vid: str, wav: Path) -> Path:
    tr = TRANSCRIPTS / f"{vid}.json"
    # reutiliza el transcript del pipeline previo si ya existía con otro nombre (p. ej. secoin)
    if not tr.exists():
        cfg = load_config()
        cfg.asr.initial_prompt = ""
        cfg.asr.language = "es"
        from src.transcribe import transcribe
        transcribe(str(wav), cfg, str(TRANSCRIPTS))  # escribe <stem>.json
        Path(TRANSCRIPTS / f"{wav.stem}.json").rename(tr)
    return tr


def _lineas_fichero(ruta: Path) -> list[tuple[str, str]]:
    """Lee un fichero de enlaces: una URL por línea, admite 'url | título' y líneas '#'."""
    items: list[tuple[str, str]] = []
    for ln in ruta.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        url, _, titulo = ln.partition("|")
        if url.strip():
            items.append((url.strip(), titulo.strip()))
    return items


def _clave(s: str) -> str:
    """Identidad del vídeo para comparar enlaces en cualquier formato (id, youtu.be, watch?v=)."""
    m = re.search(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]+)", s)
    return m.group(1) if m else s.strip()


def _anotar_pendientes(ruta: Path, fallos: list[tuple[str, str]], ok: list[str]) -> Path:
    """Mantiene al día el fichero de pendientes: quita los que ya han ido bien y añade los
    que han fallado, conservando el formato re-ingestable 'url | título'."""
    hechos = {_clave(v) for v in ok}
    previos = _lineas_fichero(ruta) if ruta.exists() else []
    items = [(u, t) for u, t in previos if _clave(u) not in hechos]
    vistos = {_clave(u) for u, _ in items}
    for url, titulo in fallos:
        vid = _clave(url)
        if vid in hechos or vid in vistos:
            continue
        vistos.add(vid)
        items.append((url, titulo))

    ruta.parent.mkdir(parents=True, exist_ok=True)
    cabecera = ("# Enlaces de YouTube que fallaron al indexar. Reintenta con:\n"
                f"#   python scripts/generar_manual.py --desde-fichero {ruta}\n"
                "# Formato: url | título (opcional). Este fichero se reescribe solo.\n")
    cuerpo = "".join(f"{u} | {t}\n" if t else f"{u}\n" for u, t in items)
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    tmp.write_text(cabecera + cuerpo, encoding="utf-8")
    tmp.replace(ruta)
    return ruta


def _procesar(video: str, titulo: str, transcript: str | None) -> str:
    """Descarga, transcribe e indexa UN vídeo. Idempotente: reutiliza audio y transcript."""
    vid = _vid_of(video)
    print(f"[1/3] descargando el audio... ({vid})", flush=True)
    wav = _ensure_audio(vid)
    print("[2/3] transcribiendo...", flush=True)
    if transcript:
        origen = Path(transcript)
        destino = TRANSCRIPTS / f"{vid}.json"
        if origen.resolve() != destino.resolve():
            destino.write_text(origen.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        _ensure_transcript(vid, wav)
    if titulo.strip():
        (TRANSCRIPTS / f"{vid}.title.txt").write_text(titulo.strip(), encoding="utf-8")

    print("[3/3] indexando el vídeo por minutos...", flush=True)
    from src.manuales import ingest
    r = ingest(only=[f"video:{vid}"])
    print(f"listo · id={vid} · índice con {r.get('indexados', 0)} fragmentos", flush=True)
    return vid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", help="URLs de YouTube o ids del vídeo")
    ap.add_argument("--desde-fichero", default=None,
                    help="fichero con una URL por línea; admite 'url | título' y líneas '#'")
    ap.add_argument("--titulo", default="", help="título (solo si hay un único vídeo)")
    ap.add_argument("--transcript", default=None,
                    help="usar un transcript ya existente (solo con un único vídeo)")
    ap.add_argument("--pendientes", default=None,
                    help="fichero donde anotar los enlaces que fallan "
                         "(por defecto data/sedipualba/videos/videos_pendientes.txt)")
    a = ap.parse_args()
    _load_env()

    items: list[tuple[str, str]] = [(v, a.titulo) for v in a.videos]
    if a.desde_fichero:
        items += _lineas_fichero(Path(a.desde_fichero))
    if not items:
        ap.error("indica al menos una URL o usa --desde-fichero")
    if len(items) > 1 and (a.transcript or a.titulo):
        ap.error("--transcript y --titulo solo valen con un único vídeo; usa 'url | título'")

    ok: list[str] = []
    fallos: list[tuple[str, str]] = []
    for i, (url, titulo) in enumerate(items, 1):
        print(f"\n=== [{i}/{len(items)}] {url}", flush=True)
        try:
            ok.append(_procesar(url, titulo, a.transcript))
        except Exception as e:                    # noqa: BLE001
            fallos.append((url, titulo))          # se anota y se SIGUE con el siguiente
            print(f"[error] {url}: {str(e)[:200]}", flush=True)

    pend = _anotar_pendientes(Path(a.pendientes) if a.pendientes else PENDIENTES, fallos, ok)
    print(f"\nresumen · {len(ok)}/{len(items)} indexados", flush=True)
    for u, _ in fallos:
        print(f"  falló: {u}", flush=True)
    if fallos:
        print(f"  pendientes anotados en {pend}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
