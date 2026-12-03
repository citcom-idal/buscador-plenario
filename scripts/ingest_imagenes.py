"""Bloque E (extra SEDIPUALBA) — describe las IMÁGENES de los manuales para hacerlas buscables.

Extrae las imágenes de cada PDF (con su página de origen), filtra iconos/logos por tamaño y
genera una DESCRIPCIÓN textual de cada captura con un modelo de visión (proveedores y
orden en config.yaml: llm.vision, vía API de OpenAI/Gemini). La descripción se indexa después como texto normal (espacio BGE-M3
uniforme) con metadatos {manual, página} -> respuesta citable "manual X, pág. Y".

CACHÉ: cada descripción se guarda en data/sedipualba/descripciones.json bajo el sha1 del
CONTENIDO de la imagen -> se paga UNA vez; relanzar la ingesta no repite llamadas (coste 0).

Uso:
  python scripts/ingest_imagenes.py --limit 3          # prueba con 3 imágenes (plantilla)
  python scripts/ingest_imagenes.py                    # todos los manuales (usa caché)
  python scripts/ingest_imagenes.py --manual SECON     # solo los PDF que casen ese nombre
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_path, load_config  # noqa: E402

_CFG = load_config()
MANUALES = get_path(_CFG, "sedipualba.manuales")
IMGDIR = get_path(_CFG, "sedipualba.images")
CACHE = get_path(_CFG, "sedipualba.descriptions")
MIN_W, MIN_H, MIN_KB = 200, 120, 8          # fuera iconos, logos y viñetas
PENDIENTES = get_path(_CFG, "sedipualba.pending")   # capturas SIN describir
MAX_FALLOS_SEGUIDOS = 3                     # tras N fallos seguidos se deja de llamar a la API
EXIT_CON_PENDIENTES = 2                     # código de salida si alguna captura quedó sin describir


# La plantilla: pedimos una descripción ORIENTADA A BÚSQUEDA (qué pantalla es, qué se hace en
# ella, qué botones/menús se ven), con el texto de la página como contexto para anclar términos.
PROMPT = """Esta imagen es una captura de un manual de la plataforma de administración electrónica
Sedipualb@ (módulos SEGEX, SERES, SECON, SEFACE, SEFYCU...). Contexto de la página del manual:
\"\"\"{context}\"\"\"

Describe la captura en español, en 2-4 frases, PARA QUE SE PUEDA ENCONTRAR BUSCANDO:
- qué pantalla o menú de la aplicación se ve (nombre del módulo si se aprecia),
- qué acción o procedimiento ilustra,
- qué botones, campos o menús concretos aparecen (cita sus textos literales si se leen).
No especules: si algo no se lee, no lo inventes. Devuelve SOLO la descripción."""


def _describe(png_bytes: bytes, context: str, timeout: int = 120) -> tuple[str, str]:
    """-> (descripción, 'proveedor:modelo') según el orden de llm.vision en config.yaml."""
    from src.llm import describe_image_info
    return describe_image_info(png_bytes, PROMPT.format(context=context[:600]), timeout=timeout)


def _guardar_entrada(sha: str, entrada: dict) -> int:
    """Añade UNA descripción a la caché en disco y la guarda de forma atómica.
    Relee el fichero antes de escribir para no pisar entradas que haya añadido otro proceso
    (p. ej. los pantallazos de src/manuales.py). Devuelve el nº total de entradas."""
    disco = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    disco[sha] = entrada
    tmp = CACHE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(disco, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, CACHE)                 # atómico: nunca queda un JSON a medias
    return len(disco)

def _marcar_pendiente(sha: str, info: dict | None) -> int:
    """Registro PERSISTENTE de capturas sin describir: info=dict la añade, None la quita
    (cuando por fin se describe). Devuelve cuántas quedan pendientes en total."""
    pend = json.loads(PENDIENTES.read_text(encoding="utf-8")) if PENDIENTES.exists() else {}
    if info is None:
        if sha not in pend:
            return len(pend)
        del pend[sha]
    else:
        pend[sha] = info
    tmp = PENDIENTES.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(pend, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, PENDIENTES)
    return len(pend)


def _motivo(e: Exception) -> tuple[str, bool]:
    """(motivo legible, ¿definitivo?). Definitivo = no tiene sentido seguir llamando a la API."""
    from src.llm import LLMError
    if isinstance(e, LLMError):
        return str(e)[:200], e.definitivo
    return f"{type(e).__name__}: {str(e)[:120]}", False


def main() -> None:
    """Toma el MISMO lock que la ingesta/eliminar: nadie reescribe los JSON a la vez."""
    from src.manuales import IngestaOcupada, _lock
    try:
        with _lock():
            _main()
    except IngestaOcupada as e:
        print(f"MOTIVO_FALLO: {e}", flush=True)
        sys.exit(1)


def _main() -> None:
    import fitz
    from src.llm import load_env
    from src.manuales import purgar_capturas
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="máx. de imágenes NUEVAS a describir")
    ap.add_argument("--manual", default="", help="filtra manuales por subcadena del nombre")
    args = ap.parse_args()
    load_env()
    IMGDIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    pdfs = sorted({p.resolve() for p in list(MANUALES.glob("*.pdf")) + list(MANUALES.glob("*.PDF"))})
    if args.manual:
        pdfs = ([p for p in pdfs if p.name == args.manual]
                or [p for p in pdfs if p.stem == args.manual]
                or [p for p in pdfs if args.manual.lower() in p.name.lower()])

    done = skipped = failed = 0
    motivos: list[str] = []                 # motivo de cada fallo (para el resumen)
    detenido = ""                           # si != "": ya no se llama a la API (fallo definitivo)
    seguidos = 0                            # fallos consecutivos
    for pdf in pdfs:
        doc = fitz.open(str(pdf))
        vistos: set[str] = set()                # sha de las capturas que tiene el PDF AHORA
        incompleto = False                      # alguna imagen no se pudo leer -> no se purga
        for pno, page in enumerate(doc, start=1):
            ctx = " ".join(page.get_text().split())
            for i, im in enumerate(page.get_images(full=True)):
                try:
                    raw = doc.extract_image(im[0])
                except Exception:
                    incompleto = True
                    continue
                w, h, data = raw.get("width", 0), raw.get("height", 0), raw["image"]
                if w < MIN_W or h < MIN_H or len(data) < MIN_KB * 1024:
                    continue                       # icono/logo: fuera
                sha = hashlib.sha1(data).hexdigest()
                vistos.add(sha)
                png = IMGDIR / f"{pdf.stem}__p{pno:02d}__{i}.png"
                #if not png.exists():
                #    png.write_bytes(data)
                if sha in cache:                   # YA descrita en otra pasada -> coste 0
                    skipped += 1
                    _marcar_pendiente(sha, None)   # si figuraba como pendiente, deja de estarlo
                    continue
                if args.limit is not None and done >= args.limit:
                    continue
                info = {"manual": pdf.name, "page": pno, "file": png.name,
                        "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                if detenido:                       # API inservible: se registra sin llamar
                    failed += 1
                    motivos.append(detenido)
                    _marcar_pendiente(sha, {**info, "motivo": detenido})
                    print(f"  [PENDIENTE] {png.name} (pág.{pno}): no intentada", flush=True)
                    continue
                try:
                    desc, modelo = _describe(data, ctx)
                except Exception as e:
                    motivo, definitivo = _motivo(e)
                    failed += 1
                    seguidos += 1
                    motivos.append(motivo)
                    _marcar_pendiente(sha, {**info, "motivo": motivo})
                    print(f"  [FALLO] {png.name} (pág.{pno}): {motivo}", flush=True)
                    if definitivo or seguidos >= MAX_FALLOS_SEGUIDOS:
                        detenido = (motivo if definitivo else
                                    f"{seguidos} fallos seguidos (último: {motivo})")
                        print(f"  [DETENIDO] no se llamará más a la API: {detenido}", flush=True)
                    continue
                seguidos = 0
                png.write_bytes(data)                    # imagen solo si tiene descripción
                entrada = {"manual": pdf.name, "page": pno, "file": png.name,
                           "desc": desc, "model": modelo}
                cache[sha] = entrada                     # memoria: para saltar duplicados en esta pasada
                _guardar_entrada(sha, entrada)           # disco: persistida YA -> reanudable
                _marcar_pendiente(sha, None)             # recuperada: fuera de pendientes
                done += 1
                time.sleep(1)                  # pausa breve entre llamadas
                print(f"  [{done}] {pdf.name} pág.{pno} -> {desc[:110]}...", flush=True)
        doc.close()
        if incompleto:
            print(f"  [AVISO] {pdf.name}: alguna imagen no se pudo leer; "
                  "no se purgan sus descripciones antiguas", flush=True)
        else:
            quitadas = purgar_capturas(pdf.name, vistos)
            for s in quitadas:
                cache.pop(s, None)
            if quitadas:
                print(f"  [PURGA] {pdf.name}: {len(quitadas)} descripciones obsoletas "
                      "(capturas que ya no están en el PDF)", flush=True)

    total = len(json.loads(CACHE.read_text(encoding="utf-8"))) if CACHE.exists() else 0
    print(f"\nDescritas NUEVAS: {done} · en caché (saltadas): {skipped} · fallos: {failed}"
          f"\nCaché: {CACHE} ({total} descripciones)", flush=True)
    if failed:
        # el motivo más frecuente -> lo lee app/server.py y se muestra en la web
        principal = max(set(motivos), key=motivos.count)
        n_pend = len(json.loads(PENDIENTES.read_text(encoding="utf-8")))
        print(f"MOTIVO_FALLO: {principal}", flush=True)
        print(f"AVISO: {failed} capturas SIN describir en esta pasada ({n_pend} pendientes en "
              f"total, ver {PENDIENTES}). Relanza la ingesta cuando se resuelva.",
              file=sys.stderr, flush=True)
        sys.exit(EXIT_CON_PENDIENTES)






if __name__ == "__main__":
    main()
