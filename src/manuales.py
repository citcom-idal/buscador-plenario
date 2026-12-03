"""Extra SEDIPUALBA — Bloques E+F+G+H: manuales (texto+capturas) y vídeo tutorial en un índice
multimodal con respuestas citables (manual+página / vídeo+minuto).

Todo se indexa como TEXTO en el mismo espacio BGE-M3 (los fragmentos de los manuales, las
DESCRIPCIONES de las capturas —generadas una vez con visión y cacheadas— y los segmentos del
vídeo tutorial), con metadatos suficientes para citar y ENSEÑAR la fuente: página renderizada
del manual, la propia captura, o el vídeo de YouTube arrancando en el segundo exacto.

Uso:
    python -m src.manuales ingest              # INCREMENTAL: solo embebe lo nuevo o cambiado
    python -m src.manuales ingest --only pdf:Manual_SECON.PDF video:TO3KMwAOkSE md:FAQ_139_dipualba.md
    python -m src.manuales ingest --device cuda   # carga masiva (servidor parado)
    python -m src.manuales ingest --prune      # borra fuentes que ya no están en disco (confirma)
    python -m src.manuales ingest --full       # reconstruye TODO en colección nueva y la activa si valida
    python -m src.manuales eliminar pdf:Manual_SECON.PDF
    python -m src.manuales eliminar md:FAQ_139_dipualba.md
    python -m src.manuales ask "¿cómo busco un convenio?"
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import get_path, load_config, resolve_path

MANUALES = "sedipualba.manuales"
DESCS = "sedipualba.descriptions"
VIDEO_ID = "TO3KMwAOkSE"
VIDEO_TITLE = "Tutorial SECOIN (vídeo)"
PAGES_DIR = "sedipualba.pages"
COLLECTION = "sedipualba"


def _p(dotted: str, cfg=None) -> Path:
    """Ruta absoluta declarada en config.yaml (paths.<dotted>)."""
    return get_path(cfg or load_config(), dotted)


_PROMPT = """Pregunta del usuario sobre la plataforma de administración electrónica Sedipualb@: {q}

Fragmentos de la documentación (numerados; cada uno indica su fuente exacta):
{ctx}

Responde claro y COMPLETO, usando SOLO los fragmentos:
- IDIOMA: responde en el MISMO idioma en que está escrita la pregunta del usuario.
  Si la pregunta está en valencià/català, TODA la respuesta debe ir en valencià,
  aunque los fragmentos estén en castellano.
- si el procedimiento tiene pasos, enumera TODOS los que aparezcan en los fragmentos
  (incluidas las alternativas: p. ej. certificado digital Y Cl@ve si constan ambas).
- Cita cada afirmación con su número [n]. No inventes nada que no esté en los fragmentos;
  si falta información para completar algún paso, dilo honestamente al final.
- CÉNTRATE en lo preguntado: no añadas notas al margen ni información de temas
  colindantes que no se han preguntado, aunque aparezcan en los fragmentos.
- Responde en el MISMO idioma de la pregunta (castellano o valencià), aunque los
  fragmentos estén en otro."""


_VER = {"v": None}                                  # versión del índice vista por ESTE proceso


def _collection(cfg=None):
    """Colección del índice. Si otro proceso re-ingestó (cambia data/sedipualba/index.version),
    se limpia la caché de clientes de Chroma y se reabre -> el server ve los cambios SIN reiniciar."""
    import chromadb
    cfg = cfg or load_config()
    vfile = _p("sedipualba.index_version", cfg)
    v = vfile.read_text(encoding="utf-8") if vfile.exists() else ""
    if _VER["v"] is not None and v != _VER["v"]:
        try:
            chromadb.api.client.SharedSystemClient.clear_system_cache()
            print("[manuales] índice re-ingerido en otro proceso -> recargado sin reiniciar")
        except Exception:
            pass
    _VER["v"] = v
    client = chromadb.PersistentClient(path=str(resolve_path(cfg.vector_db.path)))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _client(cfg=None):
    import chromadb
    cfg = cfg or load_config()
    return chromadb.PersistentClient(path=str(resolve_path(cfg.vector_db.path)))


def _chunk(text: str, max_chars: int = 1100) -> list[str]:
    """Trocea el texto de una página por frases, en bloques de ~max_chars."""
    sents = re.split(r"(?<=[.:;!?])\s+", text)
    out, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > max_chars and cur:
            out.append(cur.strip())
            cur = ""
        cur += " " + s
    if cur.strip():
        out.append(cur.strip())
    return out


def _chunk_md(text: str, max_chars: int = 900) -> list[str]:
    """Como `_chunk`, pero parte también frases/líneas kilométricas (listas, tablas) para que
    ningún fragmento de markdown se trunque al tokenizar."""
    out: list[str] = []
    for ch in _chunk(text, max_chars):
        while len(ch) > max_chars:
            corte = ch.rfind(" ", 0, max_chars)
            corte = corte if corte > max_chars // 2 else max_chars
            out.append(ch[:corte].strip())
            ch = ch[corte:].strip()
        if ch:
            out.append(ch)
    return out


EXTRACTOR_V = 1                                     # subir al cambiar cómo se extrae el texto
CHUNKER_V = 1                                       # subir al cambiar el troceado (_chunk, ventanas de vídeo)
VIDEO_CHUNKER_V = 1                                 # subir al cambiar solo el troceado de vídeo
MD_CHUNKER_V = 2                                    # subir al cambiar el troceado de markdown (FAQ/ayudas)
NORMALIZACION_V = 1                                 # subir al cambiar cómo se normaliza/embebe el texto
ESQUEMA_V = 1                                       # versión del formato de metadatos/manifiesto
MANIFEST = "sedipualba.manifest"
LOCK = "sedipualba.lock"
PENDIENTES = "sedipualba.pending"
IMAGES = "sedipualba.images"
COLLECTION_NEW = COLLECTION + "_new"
COLLECTION_PREV = COLLECTION + "_prev"
_LOTE_ESCRITURA = 256                               # fragmentos por upsert en Chroma
_CAIDA_ANOMALA = 0.5                                # una fuente que pierde > 50 % de fragmentos = sospechosa
_UMBRAL_PRUNE = 0.2                                 # --prune se niega si afecta a > 20 % de las fuentes


class IngestaOcupada(RuntimeError):
    """Otra ingesta/borrado/reconstrucción tiene el índice."""


class IngestaError(RuntimeError):
    """La ingesta se ha detenido SIN tocar lo ya indexado (mensaje apto para mostrar)."""


def _sha256(data) -> str:
    import hashlib
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def _sha256_fichero(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _json_leer(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _json_guardar(p: Path, data: dict) -> None:
    import os
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def purgar_capturas(manual: str, conservar: set[str] = frozenset(),
                    pdf_borrado: bool = False) -> set[str]:
    """Quita de descripciones.json y capturas_pendientes.json las entradas de `manual` cuyo sha
    NO está en `conservar` (vacío = todas) y borra sus PNG si ninguna otra entrada los usa.
    Primero los PNG y luego los JSON: si se corta a medias, relanzarlo termina el trabajo.
    `pdf_borrado=True` borra además los PNG huérfanos con el prefijo del manual.
    Devuelve los sha quitados de descripciones.json."""
    if not manual:                                         # "" = pantallazos de usuarios: no se tocan
        return set()

    def de_manual(e) -> bool:
        return isinstance(e, dict) and e.get("manual") == manual

    cfg = load_config()
    dp, pp, idir = _p(DESCS, cfg), _p(PENDIENTES, cfg), _p(IMAGES, cfg)
    descs, pend = _json_leer(dp), _json_leer(pp)
    fuera = {s for s, e in descs.items() if de_manual(e) and s not in conservar}
    fuera_p = {s for s, e in pend.items() if de_manual(e) and s not in conservar}
    en_uso = {e.get("file") for s, e in descs.items() if s not in fuera and isinstance(e, dict)}
    candidatos = {descs[s].get("file", "") for s in fuera}
    if pdf_borrado:
        stem = Path(manual).stem
        mdir = _p(MANUALES, cfg)
        if not any(p.stem == stem for p in mdir.glob("*") if p.suffix.lower() == ".pdf"):
            candidatos |= {p.name for p in idir.glob("*.png") if p.name.startswith(stem + "__p")}
    for f in candidatos - en_uso:
        if f and f == Path(f).name and f.lower().endswith(".png"):
            (idir / f).unlink(missing_ok=True)
    if fuera:
        _json_guardar(dp, {s: e for s, e in descs.items() if s not in fuera})
    if fuera_p:
        _json_guardar(pp, {s: e for s, e in pend.items() if s not in fuera_p})
    return fuera


def _version_proc() -> str:
    return f"e{EXTRACTOR_V}.c{CHUNKER_V}.n{NORMALIZACION_V}"


def _sellar(frags: list[dict], source: str) -> list[dict]:
    """Añade `source` y `chash` (sha256 de texto+metadatos) a cada fragmento."""
    for f in frags:
        f["meta"]["source"] = source
        f["meta"]["chash"] = _sha256(f["text"] + "\0" + json.dumps(f["meta"], sort_keys=True,
                                                                   ensure_ascii=False))
    return frags


# ------------------------------------------------------------ generadores por fuente
def _descs() -> dict:
    dp = _p(DESCS)
    return json.loads(dp.read_text(encoding="utf-8")) if dp.exists() else {}


def _frags_pdf(pdf: Path) -> list[dict]:
    import fitz
    frags: list[dict] = []
    doc = fitz.open(str(pdf))
    try:
        for pno, page in enumerate(doc, start=1):
            txt = " ".join(page.get_text().split())
            if len(txt) < 60:
                continue
            for j, ch in enumerate(_chunk(txt)):
                frags.append({"id": f"m::{pdf.stem}::p{pno}::c{j}", "text": ch,
                              "meta": {"tipo": "texto", "manual": pdf.name, "page": pno}})
    finally:
        doc.close()
    return frags


def _frags_capturas(entradas: dict) -> list[dict]:
    return [{"id": f"i::{sha[:16]}", "text": e["desc"],
             "meta": {"tipo": "captura", "manual": e["manual"], "page": e["page"],
                      "file": e.get("file", "")}} for sha, e in entradas.items()]


def _texto_md(txt: str) -> str:
    """Markdown -> texto plano para embeber: sin imágenes, enlaces, énfasis, listas ni HTML."""
    txt = re.sub(r"```.*?```", " ", txt, flags=re.S)              # bloques de código
    txt = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", txt)           # imágenes -> texto alternativo
    txt = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", txt)            # enlaces -> texto
    txt = re.sub(r"<[^>]+>", " ", txt)                            # etiquetas HTML
    txt = re.sub(r"^\s{0,3}#{1,6}\s*", "", txt, flags=re.M)       # marcas de título
    txt = re.sub(r"^\s*[-*+]\s+", "", txt, flags=re.M)            # viñetas
    txt = re.sub(r"^\s*\d+[.)]\s+", "", txt, flags=re.M)          # listas numeradas
    txt = txt.replace("**", "").replace("__", "").replace("`", "")
    txt = re.sub(r"(?<!\w)[*_]([^*_]+)[*_](?!\w)", r"\1", txt)    # énfasis suelto
    return " ".join(txt.split())


def _frags_md(md: Path) -> list[dict]:
    """Ayudas/FAQ en markdown: una sección por título (##/###) y troceado por frases.
    La cita es el fichero y la sección; `page` guarda el número de sección y `seccion` el título."""
    raw = md.read_text(encoding="utf-8-sig", errors="replace")
    partes = re.split(r"(?m)^(#{1,6})\s+(.+?)\s*$", raw)          # [pre, nivel, título, cuerpo...]
    secciones: list[tuple[str, str]] = []
    if partes[0].strip():
        secciones.append(("", partes[0]))
    for i in range(1, len(partes), 3):
        secciones.append((partes[i + 1].strip(), partes[i + 2]))
    frags: list[dict] = []
    for sec, (titulo, cuerpo) in enumerate(secciones, 1):
        texto = _texto_md(cuerpo)
        if titulo:
            texto = f"{titulo}. {texto}".strip()
        if len(texto) < 40:
            continue
        for j, ch in enumerate(_chunk_md(texto)):
            frags.append({"id": f"md::{md.stem}::s{sec}::c{j}", "text": ch,
                          "meta": {"tipo": "md", "manual": md.name, "page": sec,
                                   "seccion": titulo[:200], "file": md.name}})
    return frags


def _frags_video(vt: Path, vid: str, title: str) -> list[dict]:
    """Transcript -> ventanas cortas (~30 s o ~220 caracteres): la cita apunta al momento en
    que se dice, no al inicio de un bloque largo (que desviaba la cita decenas de segundos)."""
    frags: list[dict] = []
    segs = json.loads(vt.read_text(encoding="utf-8"))["segments"]
    cur, start, end, n = "", 0.0, 0.0, 0
    for s in segs:
        t = (s.get("text") or "").strip()
        if not t:
            continue
        if not cur:
            start = s.get("start", 0.0)
        cur += " " + t
        end = s.get("end", start)
        if len(cur) >= 220 or (end - start) >= 30:
            frags.append({"id": f"v::{vid}::{n}", "text": cur.strip(),
                          "meta": {"tipo": "video", "video_id": vid, "title": title,
                                   "start": float(start)}})
            cur, n = "", n + 1
    if cur.strip():
        frags.append({"id": f"v::{vid}::{n}", "text": cur.strip(),
                      "meta": {"tipo": "video", "video_id": vid, "title": title,
                               "start": float(start)}})
    return frags


def _fuentes() -> dict[str, dict]:
    """Fuentes indexables AHORA: {source: {"huella", "gen"}}. `huella` = sha256 del contenido +
    versión del procesado (cambiar el troceado invalida aunque el fichero sea el mismo); `gen()`
    produce los fragmentos (puede lanzar excepción = extracción fallida)."""
    v = _version_proc()
    cfg = load_config()
    out: dict[str, dict] = {}
    mdir = _p(MANUALES, cfg)
    pdfs = sorted({p.resolve() for p in list(mdir.glob("*.pdf")) + list(mdir.glob("*.PDF"))})
    for pdf in pdfs:
        out[f"pdf:{pdf.name}"] = {"huella": _sha256(v + "|" + _sha256_fichero(pdf)),
                                  "gen": lambda p=pdf: _frags_pdf(p)}
    nombres = {p.name for p in pdfs}
    por_manual: dict[str, dict] = {}
    for sha, e in _descs().items():
        por_manual.setdefault(e["manual"], {})[sha] = e
    for man, ent in por_manual.items():                  # "" = pantallazos de usuarios
        if man == "" or man in nombres:
            out[f"captura:{man}"] = {
                "huella": _sha256(v + "|" + json.dumps(ent, sort_keys=True, ensure_ascii=False)),
                "gen": lambda e=ent: _frags_capturas(e)}
    faq = _p("sedipualba.faq_ayudas", cfg)
    for md in sorted({p.resolve() for p in list(faq.glob("*.md")) + list(faq.glob("*.MD"))}):
        out[f"md:{md.name}"] = {"huella": _sha256(v + f"|md{MD_CHUNKER_V}|" + _sha256_fichero(md)),
                                "gen": lambda m=md: _frags_md(m)}
    for vt in sorted(_p("sedipualba.transcripts", cfg).glob("*.json")):
        stem = vt.stem
        if stem == "secoin":                              # legado: mismo vídeo que TO3KMwAOkSE
            vid, title = VIDEO_ID, VIDEO_TITLE
        elif len(stem) == 11:                             # id de YouTube
            vid = stem
            tside = vt.with_name(f"{stem}.title.txt")
            title = tside.read_text(encoding="utf-8").strip() if tside.exists() else "Tutorial (vídeo)"
        else:
            continue
        if f"video:{vid}" in out:
            continue
        out[f"video:{vid}"] = {"huella": _sha256(v + f"|vc{VIDEO_CHUNKER_V}|" + title + "|"
                                                 + _sha256_fichero(vt)),
                               "gen": lambda a=vt, b=vid, c=title: _frags_video(a, b, c)}
    return out


# ------------------------------------------------------- manifiesto, lock y estado en Chroma
def _manifest_cargar() -> dict:
    p = _p(MANIFEST)
    if p.exists():
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            m.setdefault("cabecera", {}); m.setdefault("fuentes", {}); m.setdefault("operaciones", {})
            return m
        except Exception:                                  # noqa: BLE001  (se reconstruye desde Chroma)
            pass
    return {"cabecera": {}, "fuentes": {}, "operaciones": {}}


def _manifest_guardar(m: dict) -> None:
    import os
    p = _p(MANIFEST)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)                                     # sustitución atómica


def _tocar_version() -> None:
    import time
    _p("sedipualba.index_version").write_text(str(time.time()), encoding="utf-8")


def _lock():
    """Exclusión mutua entre procesos (ingesta, --full, --prune, eliminar). El SO libera el
    bloqueo si el proceso muere, así que no quedan locks huérfanos."""
    import contextlib
    import os
    import time

    @contextlib.contextmanager
    def cm():
        p = _p(LOCK)
        p.parent.mkdir(parents=True, exist_ok=True)
        f = open(p, "a+")
        try:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise IngestaOcupada("Hay otra ingesta en curso sobre el índice; "
                                     "espera a que termine.") from None
            try:
                f.seek(0); f.truncate(); f.write(f"{os.getpid()} {time.time()}"); f.flush()
            except OSError:
                pass
            yield
        finally:
            f.close()
    return cm()


def ingesta_ocupada() -> bool:
    try:
        with _lock():
            return False
    except IngestaOcupada:
        return True


def _fuente_de(mid: str, meta: dict) -> str:
    """`source` de un fragmento; deduce el de los fragmentos antiguos (sin metadato)."""
    if meta.get("source"):
        return meta["source"]
    man = meta.get("manual", "")
    if mid.startswith("m::"):
        return f"pdf:{man}"
    if mid.startswith("i::"):
        return f"captura:{man}"
    if mid.startswith("md::"):
        return f"md:{man}"
    if mid.startswith("v::"):
        return f"video:{meta.get('video_id', '')}"
    if mid.startswith("t::"):
        return "tickets"
    return f"desconocida:{mid}"


def _existente(col, pagina: int = 2000) -> tuple[dict, dict]:
    """Estado REAL de Chroma (fuente de verdad): {id: {source, chash, tipo}} y {source: {ids}}."""
    por_id: dict[str, dict] = {}
    por_fuente: dict[str, set] = {}
    off = 0
    while True:
        r = col.get(include=["metadatas"], limit=pagina, offset=off)
        if not r["ids"]:
            break
        for mid, meta in zip(r["ids"], r["metadatas"]):
            meta = meta or {}
            s = _fuente_de(mid, meta)
            por_id[mid] = {"source": s, "chash": meta.get("chash"), "tipo": meta.get("tipo")}
            por_fuente.setdefault(s, set()).add(mid)
        off += len(r["ids"])
    return por_id, por_fuente


def _borrar_ids(col, ids) -> None:
    ids = list(ids)
    for i in range(0, len(ids), 500):
        col.delete(ids=ids[i:i + 500])


def _por_tipo(por_id: dict) -> dict:
    out: dict[str, int] = {}
    for e in por_id.values():
        out[e["tipo"]] = out.get(e["tipo"], 0) + 1
    return out


# ---------------------------------------------------------------- embeddings y protección del modelo
def _comprobar_modelo(cab: dict, actual: dict) -> None:
    for k in ("modelo", "metrica", "normalizacion_v", "esquema_v", "dim", "revision"):
        a, b = cab.get(k), actual.get(k)
        if a is not None and b is not None and a != b:
            raise IngestaError(
                f"El índice se construyó con {k}={a!r} y ahora es {b!r}: los vectores no son "
                "comparables. Usa  ingest --full  para reconstruirlo.")


class _Embebedor:
    """Carga BGE-M3 solo si hay algo que embeber y vigila que sea compatible con el índice."""

    def __init__(self, cfg, cab: dict):
        self.cfg, self.cab, self.emb, self.info = cfg, cab, None, {}
        if cab.get("modelo") and cab["modelo"] != cfg.embeddings.model:
            raise IngestaError(
                f"El índice usa el modelo {cab['modelo']!r} y la configuración {cfg.embeddings.model!r}. "
                "Usa  ingest --full  para reconstruirlo.")

    def _cargar(self) -> None:
        from .index import get_embedder
        self.emb = get_embedder(self.cfg)
        rev = None
        try:
            rev = getattr(self.emb[0].auto_model.config, "_commit_hash", None)
        except Exception:                                  # noqa: BLE001
            pass
        self.info = {"modelo": self.cfg.embeddings.model, "revision": rev, "metrica": "cosine",
                     "normalizacion_v": NORMALIZACION_V, "esquema_v": ESQUEMA_V}
        _comprobar_modelo(self.cab, self.info)

    def encode(self, texts: list[str]):
        if self.emb is None:
            self._cargar()
        bs = 16 if str(self.cfg.embeddings.device) == "cpu" else int(
            getattr(self.cfg.embeddings, "batch_size", 8))
        vecs = self.emb.encode(texts, batch_size=bs, normalize_embeddings=True)
        self.info["dim"] = int(vecs.shape[1])
        _comprobar_modelo(self.cab, {"dim": self.info["dim"]})
        return vecs

    def truncados(self, texts: list[str]) -> int:
        """Fragmentos que superan max_seq_length en TOKENS (se truncarían en silencio)."""
        try:
            tok = self.emb.tokenizer
            lim = int(getattr(self.emb, "max_seq_length", 512))
            return sum(1 for t in texts if len(tok(t)["input_ids"]) > lim)
        except Exception:                                  # noqa: BLE001
            return 0

    def sellar(self) -> None:
        if self.emb is not None:
            self.cab.update(self.info)


def _procesar(col, man: dict, fuentes: dict, objetivo: list[str], emb: _Embebedor,
              por_id: dict, por_fuente: dict, forzar: bool, progress, guardar) -> dict:
    """Reconcilia cada fuente del objetivo con Chroma. NUNCA borra si la extracción falla o es
    anómala; la huella solo se confirma (estado 'completa') cuando todos los lotes terminaron."""
    res = {"nuevos": 0, "actualizados": 0, "borrados": 0, "sin_cambios": 0, "saltadas": 0,
           "fallidas": {}, "truncados": 0}
    avisar = progress or (lambda d: None)
    for k, s in enumerate(objetivo, 1):
        info, ent = fuentes[s], man["fuentes"].get(s, {})
        previos = por_fuente.get(s, set())
        if (ent.get("huella") == info["huella"] and ent.get("estado") == "completa"
                and ent.get("n") == len(previos)):
            res["saltadas"] += 1
            continue
        avisar({"fuente": s, "k": k, "de": len(objetivo)})
        man["fuentes"][s] = {**ent, "estado": "en_proceso"}
        guardar(man)

        def fallar(motivo: str) -> None:
            man["fuentes"][s] = {**ent, "estado": "fallida", "error": motivo}
            res["fallidas"][s] = motivo
            guardar(man)

        try:
            frags = _sellar(info["gen"](), s)
        except Exception as e:                             # noqa: BLE001
            fallar(f"extracción fallida: {str(e)[:150]}")
            continue
        if previos and not forzar:
            if not frags:
                fallar(f"extracción vacía (había {len(previos)} fragmentos indexados)")
                continue
            if len(frags) < _CAIDA_ANOMALA * len(previos):
                fallar(f"caída anómala: {len(previos)} -> {len(frags)} fragmentos")
                continue

        pend, legado = [], []
        for f in frags:
            ex = por_id.get(f["id"])
            if ex and ex["chash"] == f["meta"]["chash"]:
                res["sin_cambios"] += 1
            elif ex and not ex["chash"]:
                legado.append(f)
            else:
                pend.append((f, bool(ex)))
        for i in range(0, len(legado), 500):               # migración: mismo texto -> solo metadatos
            lote = legado[i:i + 500]
            docs = col.get(ids=[f["id"] for f in lote], include=["documents"])
            viejo = dict(zip(docs["ids"], docs["documents"]))
            igual = [f for f in lote if viejo.get(f["id"]) == f["text"]]
            if igual:
                col.update(ids=[f["id"] for f in igual], metadatas=[f["meta"] for f in igual])
                res["sin_cambios"] += len(igual)
            pend += [(f, True) for f in lote if viejo.get(f["id"]) != f["text"]]

        for i in range(0, len(pend), _LOTE_ESCRITURA):
            lote = pend[i:i + _LOTE_ESCRITURA]
            textos = [f["text"] for f, _ in lote]
            vecs = emb.encode(textos)
            res["truncados"] += emb.truncados(textos)
            col.upsert(ids=[f["id"] for f, _ in lote], documents=textos,
                       embeddings=[v.tolist() for v in vecs], metadatas=[f["meta"] for f, _ in lote])
            res["nuevos"] += sum(1 for _, ya in lote if not ya)
            res["actualizados"] += sum(1 for _, ya in lote if ya)
            avisar({"fuente": s, "k": k, "de": len(objetivo), "lote": i // _LOTE_ESCRITURA + 1,
                    "lotes": -(-len(pend) // _LOTE_ESCRITURA)})

        viejos = previos - {f["id"] for f in frags}
        if viejos:
            _borrar_ids(col, viejos)
            res["borrados"] += len(viejos)
        man["fuentes"][s] = {"huella": info["huella"], "estado": "completa", "n": len(frags)}
        guardar(man)
    return res


def _expandir_only(only, fuentes: dict) -> list[str]:
    """Las capturas de un manual forman parte del manual: only=['pdf:X'] incluye 'captura:X'."""
    out: list[str] = []
    for o in only:
        for s in (o, "captura:" + o[4:] if o.startswith("pdf:") else None):
            if s and s in fuentes and s not in out:
                out.append(s)
    return out


def _ejecutar_operacion(col, man: dict, source: str, op: dict) -> int:
    """Borrado controlado y REINTENTABLE: la operación queda registrada en el manifiesto hasta
    que termina (vectores -> fichero -> manifiesto)."""
    fuentes_borrar = [source] + ([f"captura:{source[4:]}"] if source.startswith("pdf:") else [])
    _, por_fuente = _existente(col)
    ids = set().union(*(por_fuente.get(s, set()) for s in fuentes_borrar))
    if ids:
        _borrar_ids(col, ids)
    if op.get("fichero"):
        _borrar_fichero(source)
        if source.startswith("pdf:"):
            purgar_capturas(source[4:], pdf_borrado=True)
    for s in fuentes_borrar:
        man["fuentes"].pop(s, None)
    man["operaciones"].pop(source, None)
    _manifest_guardar(man)
    _tocar_version()
    return len(ids)


def _borrar_fichero(source: str) -> None:
    kind, _, name = source.partition(":")
    rutas: list[Path] = []
    if kind == "pdf":
        if name != Path(name).name:
            raise IngestaError("nombre de manual no válido")
        rutas = [_p(MANUALES) / name]
    elif kind == "video":
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", name):
            raise IngestaError("id de vídeo no válido")
        tdir = _p("sedipualba.transcripts")
        rutas = [tdir / f"{name}.json", tdir / f"{name}.title.txt"]
        if name == VIDEO_ID:
            rutas.append(tdir / "secoin.json")
    elif kind == "md":
        if name != Path(name).name or not name.lower().endswith(".md"):
            raise IngestaError("nombre de fichero markdown no válido")
        rutas = [_p("sedipualba.faq_ayudas") / name]
    for r in rutas:
        r.unlink(missing_ok=True)


def eliminar(source: str, cfg=None, borrar_fichero: bool = True) -> dict:
    """Elimina UNA fuente (vectores, fichero y entrada del manifiesto). Reintentable."""
    cfg = cfg or load_config()
    with _lock():
        col, man = _collection(cfg), _manifest_cargar()
        man["operaciones"][source] = {"op": "eliminar", "fichero": borrar_fichero}
        _manifest_guardar(man)
        return {"source": source, "fragmentos_borrados": _ejecutar_operacion(
            col, man, source, man["operaciones"][source])}


# ------------------------------------------------------------------------------ ingesta
def ingest(cfg=None, full: bool = False, only: list[str] | None = None, device: str | None = None,
           prune: bool = False, forzar: bool = False, progress=None) -> dict:
    """INCREMENTAL por defecto: solo embebe lo nuevo o cambiado y nunca borra fuentes enteras
    (las huérfanas se informan; `prune=True` las borra). `full=True` reconstruye todo en una
    colección nueva y solo la activa si valida. `only=['pdf:X.pdf', 'video:ID', ...]` limita el
    trabajo. `forzar` salta las protecciones (caída anómala, umbral de prune)."""
    cfg = cfg or load_config()
    if device:
        cfg.embeddings.device = device
    with _lock():
        if full:
            return _ingest_full(cfg, progress)
        return _ingest_incremental(cfg, only, prune, forzar, progress)


def _ingest_incremental(cfg, only, prune: bool, forzar: bool, progress) -> dict:
    import time
    t0 = time.time()
    col, man = _collection(cfg), _manifest_cargar()
    for src, op in list(man["operaciones"].items()):       # borrados que se quedaron a medias
        _ejecutar_operacion(col, man, src, op)
    fuentes = _fuentes()
    por_id, por_fuente = _existente(col)
    objetivo = sorted(fuentes) if only is None else _expandir_only(only, fuentes)
    emb = _Embebedor(cfg, man["cabecera"])
    res = _procesar(col, man, fuentes, objetivo, emb, por_id, por_fuente, forzar, progress,
                    _manifest_guardar)
    emb.sellar()

    if only is None:
        alcance = set(por_fuente)
    else:
        alcance = set(por_fuente) & (set(only) | {"captura:" + o[4:] for o in only if o.startswith("pdf:")})
    huerfanas = {s: len(por_fuente[s]) for s in sorted(alcance) if s not in fuentes}
    res["huerfanas"], res["prune_borrados"] = huerfanas, 0
    if prune and huerfanas:
        conocidas = set(por_fuente) | set(man["fuentes"])
        if not forzar and len(huerfanas) > _UMBRAL_PRUNE * len(conocidas):
            res["prune_rechazado"] = (f"{len(huerfanas)} de {len(conocidas)} fuentes quedarían borradas "
                                      "(> 20 %): comprueba rutas/discos o usa --yes")
        else:
            for s in huerfanas:
                _borrar_ids(col, por_fuente[s])
                man["fuentes"].pop(s, None)
                res["prune_borrados"] += len(por_fuente[s])
    for s in [s for s in man["fuentes"] if s not in fuentes and s not in por_fuente]:
        del man["fuentes"][s]
    _manifest_guardar(man)
    if res["nuevos"] + res["actualizados"] + res["borrados"] + res["prune_borrados"]:
        _tocar_version()
    por_id, _ = _existente(col)
    res.update(indexados=len(por_id), **_por_tipo(por_id), tiempo=round(time.time() - t0, 1))
    return res


def _intercambiar(client) -> None:
    try:
        client.delete_collection(COLLECTION_PREV)
    except Exception:                                      # noqa: BLE001
        pass
    try:
        activa = client.get_collection(COLLECTION)
    except Exception:                                      # noqa: BLE001
        activa = None
    if activa is not None:
        activa.modify(name=COLLECTION_PREV)
    try:
        client.get_collection(COLLECTION_NEW).modify(name=COLLECTION)
    except Exception:
        if activa is not None:
            activa.modify(name=COLLECTION)
        raise


def _ingest_full(cfg, progress) -> dict:
    """Blue-green: construye `sedipualba_new`, valida y SOLO ENTONCES sustituye a la activa
    (que se conserva como `sedipualba_prev`). Si algo falla, el índice activo no se toca."""
    import time
    t0 = time.time()
    client = _client(cfg)
    try:
        client.delete_collection(COLLECTION_NEW)
    except Exception:                                      # noqa: BLE001
        pass
    nueva = client.create_collection(COLLECTION_NEW, metadata={"hnsw:space": "cosine"})
    try:
        man = {"cabecera": {}, "fuentes": {}, "operaciones": {}}
        fuentes = _fuentes()
        if not fuentes:
            raise IngestaError("No hay ninguna fuente que indexar: se conserva el índice actual.")
        emb = _Embebedor(cfg, man["cabecera"])
        res = _procesar(nueva, man, fuentes, sorted(fuentes), emb, {}, {}, True, progress,
                        lambda m: None)
        emb.sellar()
        if res["fallidas"]:
            raise IngestaError("Fuentes con extracción fallida, se conserva el índice actual: "
                               + "; ".join(f"{s} ({m})" for s, m in res["fallidas"].items()))
        esperado = sum(e["n"] for e in man["fuentes"].values())
        if nueva.count() != esperado or not esperado:
            raise IngestaError(f"Validación fallida: {nueva.count()} fragmentos en la colección "
                               f"nueva y se esperaban {esperado}. Se conserva el índice actual.")
        muestra = nueva.get(limit=3, include=["embeddings"])
        for mid, e in zip(muestra["ids"], muestra["embeddings"]):
            top = nueva.query(query_embeddings=[list(e)], n_results=1)["ids"][0]
            if not top or top[0] != mid:
                raise IngestaError("Validación fallida: la búsqueda de humo no devuelve el "
                                   "fragmento esperado. Se conserva el índice actual.")
    except BaseException:
        try:
            client.delete_collection(COLLECTION_NEW)
        except Exception:                                  # noqa: BLE001
            pass
        raise
    _intercambiar(client)
    _manifest_guardar(man)
    _tocar_version()
    por_id, _ = _existente(_collection(cfg))
    res.update(indexados=len(por_id), **_por_tipo(por_id), tiempo=round(time.time() - t0, 1))
    return res


def fuentes_indexadas(cfg=None) -> list[dict]:
    """Fuentes presentes en el índice (para la interfaz) con nº de fragmentos y estado en disco."""
    cfg = cfg or load_config()
    por_id, por_fuente = _existente(_collection(cfg))
    en_disco = _fuentes()
    return [{"source": s, "fragmentos": len(ids), "en_disco": s in en_disco,
             "tipo": por_id[next(iter(ids))]["tipo"]}
            for s, ids in sorted(por_fuente.items())]


def fuentes_md(cfg=None) -> list[str]:
    """Fuentes `md:<fichero>` de los markdown presentes ahora en FAQ_ayudas."""
    return sorted(s for s in _fuentes() if s.startswith("md:"))


def md_path(manual: str) -> Path | None:
    """Ruta del markdown citado (para abrirlo desde la interfaz)."""
    safe = Path(manual).name
    if safe != manual or not safe.lower().endswith(".md"):
        return None
    p = _p("sedipualba.faq_ayudas") / safe
    return p if p.exists() else None


def _llm(prompt: str, cfg=None) -> str:
    """Texto por API (orden de proveedores en config.yaml: llm.texto)."""
    from .llm import generate_text
    return generate_text(prompt, timeout=90)


def ask(q: str, k: int = 8, cfg=None, history: list | None = None,
        manual: str | None = None) -> dict:
    """Pregunta -> {respuesta, fuentes[]} con todo lo necesario para citar y enseñar la fuente.

    ``history`` (opcional): turnos previos [{'q','a'},…] para preguntas de SEGUIMIENTO
    («¿y cómo lo firmo?»). Se añade al prompt y, si la pregunta es corta, también enriquece
    la consulta de recuperación con la pregunta anterior (para no buscar sin contexto).
    ``manual`` (opcional): ÁMBITO — restringe la búsqueda de PDF a ese manual (lo coherente
    para el chat de dudas: si se está consultando el manual de SERES, las dudas siguen ahí)."""
    from .index import get_embedder
    cfg = cfg or load_config()
    _load_env()
    col = _collection(cfg)
    if col.count() == 0:
        return {"error": "El índice de manuales está vacío: ejecuta  python -m src.manuales ingest"}
    q_retr = q
    if history and len(q.split()) < 7:               # seguimiento corto -> hereda el tema anterior
        q_retr = history[-1].get("q", "") + " " + q
    qv = get_embedder(cfg).encode([q_retr], normalize_embeddings=True)[0].tolist()
    # prioridad por FUENTE: manual PDF oficial (página citable) > markdown de ayuda (sección)
    # > vídeo (minuto). DOS consultas: una restringida a documentación (garantiza que las
    # páginas del manual y las secciones de ayuda entren aunque el vídeo hable mucho del tema)
    # y una libre para vídeo.
    def _doc_query(where):
        r = col.query(query_embeddings=[qv], n_results=k + 40, where=where)
        return [(d, m, 1.0 - dist) for d, m, dist in
                zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]

    glob_doc = _doc_query({"tipo": {"$in": ["texto", "captura", "md"]}})
    if manual:
        # ÁMBITO BLANDO: manda el manual en contexto, pero se reservan huecos globales para
        # datos transversales de la plataforma (p. ej. Cl@ve vive en Conceptos, no en SERES).
        # Sin esto, el LLM "sabe" el dato pero no tiene fuente que citar -> cita mal atribuida.
        scoped = _doc_query({"$and": [{"tipo": {"$in": ["texto", "captura", "md"]}},
                                      {"manual": manual}]})
        resto = [t for t in glob_doc if t[1].get("manual") != manual]
        doc_of = (scoped[:max(k - 3, 3)] + resto[:3])[:k]
        if not scoped:                               # ámbito sin resultados -> global
            doc_of = glob_doc[:k]
    else:
        doc_of = glob_doc[:k]
    res = col.query(query_embeddings=[qv], n_results=k * 2)
    trios = list(zip(res["documents"][0], res["metadatas"][0],
                     [1.0 - x for x in res["distances"][0]]))
    best = max([s for _, _, s in doc_of + trios] or [0.0])
    video = [t for t in trios if t[1]["tipo"] == "video" and t[2] >= 0.52 and t[2] >= best - 0.12]
    vistos = set()
    elegidos = []
    for d, m, _ in doc_of[:k - 2] + video[:2] + doc_of[k - 2:] + video[2:]:
        key = json.dumps(m, sort_keys=True)
        if key not in vistos:
            vistos.add(key)
            elegidos.append((d, m))
        if len(elegidos) >= k:
            break
    docs, metas = [d for d, _ in elegidos], [m for _, m in elegidos]

    ctx, fuentes = [], []
    for i, (d, m) in enumerate(zip(docs, metas), 1):
        if m["tipo"] == "video":
            src = f"{m.get('title', 'vídeo')}, minuto {int(m['start'] // 60)}:{int(m['start'] % 60):02d}"
        elif m["tipo"] == "md":
            sec = m.get("seccion") or ""
            src = f"{m['manual']}, sección {m['page']}" + (f" «{sec}»" if sec else "")
        else:
            src = f"{m['manual']}, pág. {m['page']}" + (" (captura de pantalla)" if m["tipo"] == "captura" else "")
        ctx.append(f"[{i}] ({src}): {d[:1300]}")
        f = {"n": i, "tipo": m["tipo"], "texto": d[:280]}
        if m["tipo"] == "video":
            f.update(video_id=m["video_id"], start=int(m["start"]),
                     url=f"https://youtu.be/{m['video_id']}?t={int(m['start'])}")
        elif m["tipo"] == "md":
            f.update(manual=m["manual"], page=m["page"], seccion=m.get("seccion", ""),
                     file=m.get("file", ""))
        else:
            f.update(manual=m["manual"], page=m["page"], file=m.get("file", ""))
        fuentes.append(f)
    prompt = _PROMPT.format(q=q, ctx="\n\n".join(ctx))
    if history:
        hist = "\n".join(f"- Usuario: {h.get('q','')}\n  Asistente: {(h.get('a') or '')[:300]}"
                         for h in history[-3:])
        prompt = ("Conversación previa (solo como contexto para resolver referencias como "
                  "«eso», «y cómo lo firmo»):\n" + hist + "\n\n" + prompt)
    respuesta = _llm(prompt, cfg)
    return {"respuesta": respuesta, "fuentes": fuentes}


def _load_env() -> None:
    import os
    env = resolve_path(".env")
    if env.exists():
        for ln in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                kk, v = ln.split("=", 1)
                os.environ.setdefault(kk.strip(), v.strip().strip('"').strip("'"))


def page_png(manual: str, page: int) -> str | None:
    """Renderiza (y cachea) la página citada del manual -> PNG para enseñarla en la UI."""
    import fitz
    safe = Path(manual).name
    pdf = _p(MANUALES) / safe
    if not pdf.exists():
        return None
    out = _p(PAGES_DIR) / f"{pdf.stem}__p{int(page):02d}.png"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(str(pdf))
        if not (1 <= int(page) <= len(doc)):
            return None
        doc[int(page) - 1].get_pixmap(dpi=110).save(str(out))
        doc.close()
    return str(out)


# ------------------------------------------------- feedback "¿te ha servido?"
def feedback(q: str, util: bool, manual: str = "") -> dict:
    """Métrica viva de utilidad: cada voto se acumula en un JSONL local."""
    import datetime
    p = _p("sedipualba.feedback")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                            "q": (q or "")[:300], "util": bool(util),
                            "manual": manual or ""}, ensure_ascii=False) + "\n")
    return feedback_stats()


def feedback_stats() -> dict:
    p = _p("sedipualba.feedback")
    total = si = 0
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                total += 1
                si += 1 if json.loads(ln).get("util") else 0
            except Exception:
                total -= 1
    return {"total": total, "si": si, "pct": round(100 * si / total) if total else None}


# --------------------------------------------------------- catálogo de manuales
def listado(cfg=None) -> list[str]:
    """Manuales PDF indexados."""
    col = _collection(cfg or load_config())
    r = col.get(include=["metadatas"])
    return sorted({m.get("manual") for m in r["metadatas"]
                   if m.get("manual") and m.get("tipo") in ("texto", "captura")})


# --------------------------------------- "qué cambió" entre versiones (diff)
def comparar(manual_viejo: str, manual_nuevo: str, cfg=None, umbral: float = 0.75) -> dict:
    """Diff semántico: fragmentos del manual NUEVO sin equivalente en el viejo.
    Extractivo primero (página + extracto literal); la síntesis LLM solo resume
    esos extractos citándolos."""
    import numpy as np
    cfg = cfg or load_config()
    col = _collection(cfg)

    def _lado(man):
        r = col.get(where={"$and": [{"manual": man}, {"tipo": "texto"}]},
                    include=["documents", "metadatas", "embeddings"])
        E = np.asarray(r["embeddings"]) if r["ids"] else np.zeros((0, 1024))
        n = np.linalg.norm(E, axis=1, keepdims=True); n[n == 0] = 1
        return r["documents"], r["metadatas"], E / n

    da, _, Ea = _lado(manual_viejo)
    db_, mb, Eb = _lado(manual_nuevo)
    if not len(da) or not len(db_):
        return {"error": "uno de los manuales no está indexado (¿nombre exacto?)"}
    sims = (Eb @ Ea.T).max(axis=1)                     # mejor pareja en el viejo, por fragmento
    nuevos = [{"page": mb[i].get("page"), "sim": float(sims[i]),
               "texto": db_[i][:420] + ("…" if len(db_[i]) > 420 else "")}
              for i in np.argsort(sims) if sims[i] < umbral][:12]
    nuevos.sort(key=lambda x: (x["page"] or 0))
    resumen = ""
    if nuevos:
        ctx = "\n\n".join(f"[{i+1}] (pág. {n['page']}) {n['texto']}" for i, n in enumerate(nuevos))
        prompt = (f"Fragmentos que aparecen en «{manual_nuevo}» y NO tienen equivalente en "
                  f"«{manual_viejo}» (numerados, con su página):\n\n{ctx}\n\n"
                  "Resume en español, en 3-6 viñetas, QUÉ HAY DE NUEVO según estos fragmentos. "
                  "Cita cada viñeta con su número [n]. No inventes nada que no esté en ellos.")
        try:
            resumen = _llm(prompt, cfg)
        except Exception as e:                                  # noqa: BLE001
            resumen = f"(síntesis no disponible: {e})"
    return {"viejo": manual_viejo, "nuevo": manual_nuevo,
            "n_viejo": len(da), "n_nuevo": len(db_), "nuevos": nuevos, "resumen": resumen}


# ------------------------------------------- búsqueda por PANTALLAZO (visión)
_PANT_PROMPT = """Esta imagen es una captura de pantalla de un usuario trabajando en la plataforma
de administración electrónica Sedipualb@ (módulos SEGEX, SERES, SECON, SEFACE, SEFYCU, SECOIN...).

Describe en español, en 2-4 frases, QUÉ PANTALLA es para poder localizarla en los manuales:
- qué módulo y qué pantalla o menú se ve (cita los textos literales que se lean),
- qué acción o trámite parece estar haciendo el usuario,
- qué botones, campos o pestañas concretos aparecen.
No especules: si algo no se lee, no lo inventes. Devuelve SOLO la descripción."""


def _describir_pantalla(img_bytes: bytes) -> str:
    """Descripción de la captura del usuario con visión (proveedores de config.yaml: llm.vision),
    cacheada por sha1 del contenido en el MISMO json que la ingesta de manuales."""
    import hashlib
    sha = hashlib.sha1(img_bytes).hexdigest()
    cache_p = _p("sedipualba.descriptions")
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    if sha in cache:                       # la caché de la ingesta guarda dicts {desc, manual…}
        v = cache[sha]
        return v.get("desc", "") if isinstance(v, dict) else v
    from .llm import describe_image_info
    _load_env()
    desc, modelo = describe_image_info(img_bytes, _PANT_PROMPT, timeout=90)
    # mismo formato que la ingesta (dict) para no romper su lectura de la caché
    disco = _json_leer(cache_p)            # releer: la ingesta pudo escribir mientras tanto
    disco[sha] = {"manual": "", "page": 0, "file": "pantallazo_usuario", "desc": desc,
                  "model": modelo}
    _json_guardar(cache_p, disco)

    return desc


def pantallazo(img_bytes: bytes, q: str = "", cfg=None) -> dict:
    """El funcionario sube una captura de DONDE ESTÁ ATASCADO: la visión la describe,
    el match contra las capturas de los manuales identifica la pantalla, y ask()
    (acotado a ese manual) responde el paso siguiente con página citable."""
    from .index import get_embedder
    cfg = cfg or load_config()
    desc = _describir_pantalla(img_bytes)

    emb = get_embedder(cfg)
    col = _collection(cfg)
    qv = emb.encode([desc], normalize_embeddings=True)[0].tolist()
    r = col.query(query_embeddings=[qv], n_results=4, where={"tipo": "captura"})
    pantalla = None
    if r["ids"][0]:
        m, dist = r["metadatas"][0][0], r["distances"][0][0]
        sim = 1.0 - dist
        if sim >= 0.45:                    # por debajo: honestidad antes que adivinar
            pantalla = {"manual": m["manual"], "page": m["page"],
                        "file": m.get("file", ""), "sim": round(sim, 3)}

    pregunta = (q or "").strip() or "¿En qué pantalla estoy y cuál es el paso siguiente?"
    enriquecida = f"{pregunta}\n\n(El usuario está viendo esta pantalla: {desc[:600]})"
    d = ask(enriquecida, cfg=cfg, manual=pantalla["manual"] if pantalla else None)
    d["pantalla"] = pantalla
    d["descripcion"] = desc
    d["pregunta"] = pregunta
    if not pantalla:
        d["nota"] = ("No he reconocido esta pantalla en las capturas de los manuales; "
                     "respondo solo con el texto de la documentación.")
    return d


def _confirmar(msg: str, si: bool) -> bool:
    return si or input(f"{msg} [s/N]: ").strip().lower() in ("s", "si", "sí", "y", "yes")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m src.manuales")
    sub = ap.add_subparsers(dest="cmd")
    a = sub.add_parser("ingest", help="ingesta incremental (por defecto)")
    a.add_argument("--full", action="store_true", help="reconstruir todo desde cero")
    a.add_argument("--prune", action="store_true", help="borrar fuentes huérfanas")
    a.add_argument("--only", nargs="+", help="limitar a estas fuentes (pdf:X, video:ID, md:X.md, ...)")
    a.add_argument("--device", choices=["cuda", "cpu"])
    a.add_argument("--yes", action="store_true", help="no pedir confirmación y saltar protecciones")
    e = sub.add_parser("eliminar", help="eliminar una fuente (vectores + fichero)")
    e.add_argument("source")
    e.add_argument("--yes", action="store_true")
    q = sub.add_parser("ask")
    q.add_argument("pregunta", nargs="*")
    args = ap.parse_args()
    cmd = args.cmd or "ingest"
    try:
        if cmd == "ingest":
            full = getattr(args, "full", False)
            prune = getattr(args, "prune", False)
            yes = getattr(args, "yes", False)
            if full and not _confirmar("Se reconstruirá TODO el índice desde cero (se tardará); "
                                       "el actual se conserva como sedipualba_prev. ¿Continuar?", yes):
                return
            if prune:
                cfg = load_config()
                con_fuentes = _fuentes()
                _, por_fuente = _existente(_collection(cfg))
                huerf = {s: len(i) for s, i in por_fuente.items() if s not in con_fuentes}
                print("Fuentes huérfanas:", huerf or "ninguna")
                if huerf and not _confirmar(f"¿Borrar {sum(huerf.values())} fragmentos de "
                                            f"{len(huerf)} fuentes?", yes):
                    return
            r = ingest(full=full, only=getattr(args, "only", None), device=getattr(args, "device", None),
                       prune=prune, forzar=yes, progress=lambda d: print(
                           "  ", d["fuente"], f"({d['k']}/{d['de']})",
                           f"lote {d['lote']}/{d['lotes']}" if "lote" in d else "", flush=True))
            print(json.dumps(r, ensure_ascii=False, indent=1))
        elif cmd == "eliminar":
            if _confirmar(f"¿Eliminar {args.source} (vectores y fichero)?", args.yes):
                print(eliminar(args.source))
        else:
            r = ask(" ".join(args.pregunta) or "¿Cómo busco un convenio en SECON?")
            print(r.get("respuesta", r))
            for f in r.get("fuentes", []):
                print(" ", f)
    except (IngestaError, IngestaOcupada) as ex:
        raise SystemExit(f"ERROR: {ex}")


if __name__ == "__main__":
    main()
