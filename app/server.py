"""server.py — SOLO la parte que hace funcionar la pestaña Manuales."""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import get_path, load_config

app = FastAPI(title="Buscador Plenario Inteligente")
_cfg = load_config()
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_JOBS: dict = {}                    # trabajos de generación/ingesta en curso

# Capturas extraídas de los manuales, servidas para el panel de fuentes.
_SEDI_IMG = get_path(_cfg, "sedipualba.images")
_SEDI_IMG.mkdir(parents=True, exist_ok=True)
app.mount("/sedipualba-img", StaticFiles(directory=str(_SEDI_IMG)), name="sedipualba-img")


# ---- preguntar a los manuales
@app.get("/api/manuales/ask")
def manuales_ask(q: str):
    """Pregunta sobre los manuales/tutorial de SEDIPUALBA -> respuesta con citas verificables."""
    if not q.strip():
        return JSONResponse({"error": "escribe una pregunta"}, status_code=400)
    try:
        from src.manuales import ask
        return ask(q)
    except Exception as e:                    # noqa: BLE001
        return JSONResponse({"error": f"El buscador de manuales falló: {str(e)[:120]}"}, status_code=500)


@app.post("/api/manuales/ask")
def manuales_ask_conv(payload: dict = Body(...)):
    """Igual que el GET pero CONVERSACIONAL: acepta historial para preguntas de seguimiento."""
    q = (payload.get("q") or "").strip()
    if not q:
        return JSONResponse({"error": "escribe una pregunta"}, status_code=400)
    try:
        from src.manuales import ask
        return ask(q, history=payload.get("history") or None,
                   manual=(payload.get("manual") or "").strip() or None)
    except Exception as e:                    # noqa: BLE001
        return JSONResponse({"error": f"El buscador de manuales falló: {str(e)[:120]}"}, status_code=500)


@app.get("/api/manuales/pagina")
def manuales_pagina(manual: str, page: int):
    """Página del manual citada, renderizada a PNG (cacheada) para comprobar la fuente."""
    from src.manuales import page_png
    p = page_png(manual, page)
    if not p:
        return JSONResponse({"error": "página no encontrada"}, status_code=404)
    return FileResponse(p, media_type="image/png")


# ---- añadir un manual en PDF (desde la pestaña)
def _run_ingesta_manual(job: str, pdf_name: str) -> None:
    """Ingesta en 2 fases: texto YA (buscable al momento) y capturas descritas después."""
    try:
        from src.manuales import ingest
        cfg = load_config()
        cfg.embeddings.device = "cpu"                 # no pelear por la GPU con las consultas
        _JOBS[job].update(stage="indexando el texto", step=1)
        r1 = ingest(cfg, only=[f"pdf:{pdf_name}"],
                    progress=lambda d: _JOBS[job].update(detalle=d))
        _JOBS[job].update(texto=r1.get("texto", 0), stage="describiendo capturas (visión)", step=2)
        p = subprocess.run([sys.executable, "scripts/ingest_imagenes.py", "--manual", pdf_name],
                    cwd=str(_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = p.stdout or ""
        m = re.search(r"Descritas NUEVAS:\s*(\d+)", out)
        f = re.search(r"fallos:\s*(\d+)", out)
        mot = re.search(r"^MOTIVO_FALLO:\s*(.+)$", out, re.M)
        sk = re.search(r"saltadas\):\s*(\d+)", out)
        fallidas = int(f.group(1)) if f else 0
        nuevas = int(m.group(1)) if m else 0
        total = nuevas + (int(sk.group(1)) if sk else 0) + fallidas   # capturas del documento
        _JOBS[job].update(capturas=nuevas, capturas_fallidas=fallidas, capturas_total=total)

        if p.returncode not in (0, 2) or not m:          # el script ni siquiera terminó bien
            detalle = ((p.stderr or "") + out).strip()[-200:]
            _JOBS[job]["aviso"] = (f"La descripción de capturas terminó con error (código "
                                   f"{p.returncode}). El texto sí está indexado. Detalle: {detalle}")
        elif fallidas:
            _JOBS[job]["aviso"] = (f"{fallidas} capturas de {total} NO se han podido describir"
                                   f" ({mot.group(1) if mot else 'motivo desconocido'})."
                                   " Quedan registradas en data/sedipualba/capturas_pendientes.json;"
                                   " vuelve a subir el manual o relanza la ingesta cuando se resuelva.")
        if _JOBS[job].get("aviso"):
            print(f"[manuales] AVISO ingesta {pdf_name}: {_JOBS[job]['aviso']}", flush=True)
        _JOBS[job].update(stage="re-indexando con las capturas", step=3)
        r2 = ingest(cfg, only=[f"pdf:{pdf_name}"])
        _JOBS[job].update(done=True, step=4, indexados=r2.get("indexados", 0),
                          stage="listo con avisos" if _JOBS[job].get("aviso") else "listo")

    except Exception as e:                    # noqa: BLE001
        _JOBS[job].update(done=True, error=str(e)[:150])


def _run_ingesta_md(job: str, md_name: str | None = None) -> None:
    """Indexa uno o todos los markdown de FAQ_ayudas (incremental, sin capturas)."""
    try:
        from src.manuales import fuentes_md, ingest
        cfg = load_config()
        cfg.embeddings.device = "cpu"                 # no pelear por la GPU con las consultas
        only = [f"md:{md_name}"] if md_name else fuentes_md()
        _JOBS[job].update(stage=f"indexando {md_name}" if md_name
                          else f"indexando {len(only)} ficheros markdown", step=1,
                          total=len(only))
        r = ingest(cfg, only=only, progress=lambda d: _JOBS[job].update(detalle=d))
        _JOBS[job].update(done=True, step=2, indexados=r.get("indexados", 0),
                          nuevos=r.get("nuevos", 0), actualizados=r.get("actualizados", 0),
                          saltadas=r.get("saltadas", 0), fallidas=r.get("fallidas", {}),
                          stage="listo")
    except Exception as e:                    # noqa: BLE001
        _JOBS[job].update(done=True, error=str(e)[:300])


@app.post("/api/manuales/subir")
async def manuales_subir(manual: UploadFile = File(...)):
    """Sube un manual en PDF: se guarda, se indexa (texto al momento; capturas en 2ª fase) y
    queda buscable SIN reiniciar (recarga en caliente del índice)."""
    data = await manual.read()
    if not data.startswith(b"%PDF"):
        return JSONResponse({"error": "el archivo no es un PDF"}, status_code=400)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(manual.filename or "manual.pdf").name)
    if not safe.lower().endswith(".pdf"):
        safe += ".pdf"
    dest = get_path(_cfg, "sedipualba.manuales") / safe
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        import pymupdf
        npages = len(pymupdf.open(str(dest)))
    except Exception:
        dest.unlink(missing_ok=True)
        return JSONResponse({"error": "PDF ilegible"}, status_code=400)
    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": "",
                  "manual": safe, "paginas": npages}
    threading.Thread(target=_run_ingesta_manual, daemon=True, args=(job, safe)).start()
    return {"job": job, "manual": safe, "paginas": npages}


@app.post("/api/manuales/subir-md")
async def manuales_subir_md(fichero: UploadFile = File(...)):
    """Sube UN markdown de ayuda/FAQ: se guarda en FAQ_ayudas y se indexa por secciones."""
    data = await fichero.read()
    if len(data) > 8 * 1024 * 1024:
        return JSONResponse({"error": "el markdown es demasiado grande (máx. 8 MB)"}, status_code=400)
    try:
        texto = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = data.decode("latin-1")
    if not texto.strip():
        return JSONResponse({"error": "el fichero markdown está vacío"}, status_code=400)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(fichero.filename or "ayuda.md").name)
    if safe.lower().endswith(".markdown"):
        safe = safe[:-9] + ".md"
    elif not safe.lower().endswith(".md"):
        safe += ".md"
    dest = get_path(_cfg, "sedipualba.faq_ayudas") / safe
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(texto, encoding="utf-8")
    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": "", "fichero": safe}
    threading.Thread(target=_run_ingesta_md, daemon=True, args=(job, safe)).start()
    return {"job": job, "fichero": safe}


@app.post("/api/manuales/indexar-md")
def manuales_indexar_md():
    """Ingesta MASIVA e incremental de todos los .md de FAQ_ayudas."""
    from src.manuales import fuentes_md, ingesta_ocupada
    if ingesta_ocupada():
        return JSONResponse({"error": "hay una ingesta en curso"}, status_code=409)
    only = fuentes_md()
    if not only:
        return JSONResponse({"error": "no hay ficheros .md en data/sedipualba/FAQ_ayudas"},
                            status_code=400)
    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": "",
                  "total": len(only), "ficheros": [s[3:] for s in only]}
    threading.Thread(target=_run_ingesta_md, daemon=True, args=(job, None)).start()
    return {"job": job, "total": len(only), "ficheros": [s[3:] for s in only]}


@app.get("/api/manuales/md")
def manuales_md(manual: str):
    """Devuelve el markdown citado para abrirlo desde la interfaz."""
    from src.manuales import md_path
    p = md_path(manual)
    if not p:
        return JSONResponse({"error": "markdown no encontrado"}, status_code=404)
    return FileResponse(str(p), media_type="text/markdown; charset=utf-8")


# ---- gestión del índice: fuentes, reconstrucción completa y borrado
def _run_reindexar_todo(job: str) -> None:
    try:
        from src.manuales import ingest
        cfg = load_config()
        cfg.embeddings.device = "cpu"
        _JOBS[job].update(stage="reconstruyendo el índice desde cero", step=1)
        r = ingest(cfg, full=True, progress=lambda d: _JOBS[job].update(detalle=d))
        _JOBS[job].update(done=True, step=2, indexados=r.get("indexados", 0), stage="listo")
    except Exception as e:                    # noqa: BLE001
        _JOBS[job].update(done=True, error=str(e)[:300])


@app.get("/api/manuales/fuentes")
def manuales_fuentes():
    from src.manuales import fuentes_indexadas
    return {"fuentes": fuentes_indexadas()}


@app.post("/api/manuales/reindexar-todo")
def manuales_reindexar_todo():
    """Reconstrucción COMPLETA (opción aparte; la ingesta normal es incremental)."""
    from src.manuales import ingesta_ocupada
    if ingesta_ocupada():
        return JSONResponse({"error": "hay una ingesta en curso"}, status_code=409)
    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": ""}
    threading.Thread(target=_run_reindexar_todo, daemon=True, args=(job,)).start()
    return {"job": job}


@app.delete("/api/manuales/fuente")
def manuales_eliminar_fuente(source: str):
    """Elimina un manual PDF, un vídeo o un markdown: vectores, fichero y manifiesto (reintentable)."""
    from src.manuales import IngestaError, IngestaOcupada, eliminar
    if not source.startswith(("pdf:", "video:", "md:")):
        return JSONResponse({"error": "solo se pueden eliminar manuales PDF, vídeos o markdown"},
                            status_code=400)
    try:
        return eliminar(source)
    except IngestaOcupada as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except IngestaError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


# ---- indexar un vídeo tutorial por minutos
def _run_gen_manual(job: str, url: str, titulo: str) -> None:
    cmd = [sys.executable, "scripts/generar_manual.py", url]
    if titulo:
        cmd += ["--titulo", titulo]
    try:
        p = subprocess.Popen(cmd, cwd=str(_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            ln = line.strip()
            m = re.match(r"\[(\d)/3\]\s*(.+)", ln)
            if m:
                _JOBS[job].update(step=int(m.group(1)), stage=m.group(2))
            m = re.search(r"id=([A-Za-z0-9_-]{11})", ln)
            if m:
                _JOBS[job]["vid"] = m.group(1)
        p.wait()
        if p.returncode == 0:
            _JOBS[job].update(done=True, stage="terminado")
        else:
            _JOBS[job].update(done=True, error=f"falló (código {p.returncode})")
    except Exception as e:                    # noqa: BLE001
        _JOBS[job].update(done=True, error=str(e)[:150])


@app.post("/api/manuales/indexar-video")
def manuales_indexar_video(payload: dict = Body(...)):
    """Indexa un vídeo tutorial por minutos (transcribe y lo hace buscable; el asistente
    enlaza el momento exacto). NO redacta manual: bien indexado basta."""
    url = (payload.get("url") or "").strip()
    if not url:
        return JSONResponse({"error": "indica la URL del vídeo"}, status_code=400)
    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": ""}
    threading.Thread(target=_run_gen_manual, daemon=True,
                    args=(job, url, (payload.get("titulo") or "").strip())).start()
    return {"job": job}


# ---- ingesta MASIVA: un fichero (o una lista) de enlaces de YouTube
def _parse_enlaces(texto: str) -> list[tuple[str, str]]:
    """Una URL por línea; admite 'url | título', líneas en blanco y comentarios '#'."""
    items: list[tuple[str, str]] = []
    for ln in (texto or "").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        url, _, titulo = ln.partition("|")
        if url.strip():
            items.append((url.strip(), titulo.strip()))
    return items


def _anotar_pendiente(url: str, titulo: str) -> None:
    """Fallback del lote: si el subproceso no llega a arrancar, el script no puede anotarlo."""
    from src.config import get_path, load_config
    ruta = get_path(load_config(), "sedipualba.videos_pendientes")
    clave = re.search(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]+)", url)
    clave = clave.group(1) if clave else url.strip()
    lineas = ruta.read_text(encoding="utf-8").splitlines() if ruta.exists() else []
    for ln in lineas:
        if ln.strip().startswith("#") or not ln.strip():
            continue
        otra = re.search(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]+)", ln)
        if (otra.group(1) if otra else ln.split("|")[0].strip()) == clave:
            return
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        f.write(f"{url} | {titulo}\n" if titulo else f"{url}\n")


def _run_gen_videos(job: str, items: list[tuple[str, str]]) -> None:
    """Procesa los vídeos EN SECUENCIA: el lock de ingesta impide paralelizar."""
    total, ok, fallos = len(items), [], []
    for i, (url, titulo) in enumerate(items, 1):
        _JOBS[job].update(step=0, actual=i, total=total,
                          stage=f"vídeo {i}/{total}: en cola")
        cmd = [sys.executable, "scripts/generar_manual.py", url]
        if titulo:
            cmd += ["--titulo", titulo]
        try:
            p = subprocess.Popen(cmd, cwd=str(_ROOT), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True,
                                 encoding="utf-8", errors="replace")
            for line in p.stdout:
                m = re.match(r"\[(\d)/3\]\s*(.+)", line.strip())
                if m:
                    _JOBS[job].update(step=int(m.group(1)),
                                      stage=f"vídeo {i}/{total}: {m.group(2)}")
            p.wait()
            if p.returncode == 0:
                ok.append(url)
            else:
                fallos.append(url)
        except Exception as e:                    # noqa: BLE001
            fallos.append(url)
            _anotar_pendiente(url, titulo)
            print(f"[lote] {url}: {str(e)[:150]}", flush=True)
        _JOBS[job].update(ok=list(ok), fallos=list(fallos))
    _JOBS[job].update(done=True, ok=ok, fallos=fallos,
                      stage=f"terminado: {len(ok)}/{total} indexados")


@app.post("/api/manuales/indexar-videos")
async def manuales_indexar_videos(fichero: UploadFile | None = File(None),
                                  urls: str = Form("")):
    """Ingesta masiva: sube un .txt con una URL por línea (o pega las URLs en `urls`).
    Cada vídeo se descarga, transcribe e indexa; los ya procesados se saltan solos."""
    from src.manuales import ingesta_ocupada
    if ingesta_ocupada():
        return JSONResponse({"error": "hay una ingesta en curso"}, status_code=409)

    texto = urls or ""
    if fichero is not None:
        crudo = await fichero.read()
        try:
            texto += "\n" + crudo.decode("utf-8-sig")
        except UnicodeDecodeError:
            texto += "\n" + crudo.decode("latin-1")

    items = _parse_enlaces(texto)
    if not items:
        return JSONResponse({"error": "el fichero no contiene enlaces válidos"}, status_code=400)

    job = uuid.uuid4().hex[:8]
    _JOBS[job] = {"stage": "en cola", "step": 0, "done": False, "error": "",
                  "actual": 0, "total": len(items), "ok": [], "fallos": []}
    threading.Thread(target=_run_gen_videos, daemon=True, args=(job, items)).start()
    return {"job": job, "total": len(items), "enlaces": [u for u, _ in items]}


@app.get("/api/manuales/generar/status")
def manuales_generar_status(job: str):
    return _JOBS.get(job, {"error": "trabajo no encontrado", "done": True})

# ---- manuales: utilidades añadidas
@app.post("/api/manuales/feedback")
def manuales_feedback(payload: dict = Body(...)):
    """Voto '¿te ha servido?' -> métrica viva de utilidad (JSONL local)."""
    from src.manuales import feedback
    return feedback(payload.get("q", ""), bool(payload.get("util")), payload.get("manual", ""))


@app.get("/api/manuales/feedback/stats")
def manuales_feedback_stats():
    from src.manuales import feedback_stats
    return feedback_stats()


@app.get("/api/manuales/lista")
def manuales_lista():
    from src.manuales import listado
    return {"manuales": listado(_cfg)}


@app.get("/api/manuales/diff")
def manuales_diff(viejo: str, nuevo: str):
    """Qué hay de nuevo entre dos versiones de un manual (diff semántico + síntesis)."""
    from src.manuales import comparar
    r = comparar(viejo, nuevo, _cfg)
    if r.get("error"):
        return JSONResponse(r, status_code=400)
    return r


@app.post("/api/manuales/pantallazo")
async def manuales_pantallazo(file: UploadFile = File(...), q: str = Form("")):
    """Sube una captura de DONDE ESTÁS ATASCADO: identifica la pantalla en los manuales
    y responde el paso siguiente. La visión se paga una vez (caché por hash)."""
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        return JSONResponse({"error": "imagen demasiado grande (máx. 8 MB)"}, status_code=400)
    if not (data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"\xff\xd8"):
        return JSONResponse({"error": "sube una imagen PNG o JPG"}, status_code=400)
    from src.manuales import pantallazo
    try:
        return pantallazo(data, q, _cfg)
    except Exception as e:                    # noqa: BLE001
        return JSONResponse({"error": f"no se pudo analizar la captura: {e}"}, status_code=500)


# ---- servir la UI (la pestaña vive dentro de index.html)
@app.get("/", response_class=HTMLResponse)
def index():
    return (_HERE / "index.html").read_text(encoding="utf-8")


@app.on_event("startup")
def _on_startup() -> None:
    try:      # calienta chroma en el hilo principal: la 1ª init desde un hilo es racy
        from src.manuales import _collection
        _collection(_cfg)
    except Exception as e:                    # noqa: BLE001
        print(f"[chroma] aviso: no se pudo precalentar ({e})")


def main() -> None:
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8002, reload=False)


if __name__ == "__main__":
    main()