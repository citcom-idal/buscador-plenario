"""Capa única de LLM por API (OpenAI oficial y Google Gemini). Sin modelos locales.

TODA la configuración (orden de proveedores y modelos) vive SOLO en config.yaml, bloque `llm:`
(se relee en cada llamada, sin reiniciar). Este fichero no contiene nombres de modelo:

    llm:
      vision: [gemini, openai]     # describir imágenes
      texto:  [openai, gemini]     # respuestas, resúmenes, redacción
      timeout: 90
      providers:
        openai: {texto: <modelo>, vision: <modelo>}
        gemini: {texto: <modelo>, vision: <modelo>}

Se prueba cada proveedor por orden. Se pasa al siguiente SOLO ante errores transitorios
(timeout, red, 429 de límite de peticiones, 5xx, respuesta vacía) o si falta la clave. Clave
inválida (401/403), cuota/saldo agotado de OpenAI o petición mal formada (400/404) NO activan
el respaldo: se lanza LLMError con el motivo, para no ocultar un problema de configuración.
Claves: OPENAI_API_KEY y GEMINI_API_KEY (o GOOGLE_API_KEY) en .env o en el entorno.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROVEEDORES = {
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "claves": ("OPENAI_API_KEY",),
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "claves": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    },
}


class LLMError(RuntimeError):
    """Fallo de la capa LLM. `definitivo`=True: no tiene sentido reintentar con más llamadas."""

    def __init__(self, msg: str, definitivo: bool = False):
        super().__init__(msg)
        self.definitivo = definitivo


class _Transitorio(Exception):
    pass


def load_env() -> None:
    """Carga .env (sin pisar variables ya definidas en el entorno)."""
    env = ROOT / ".env"
    if env.exists():
        for ln in env.read_text(encoding="utf-8-sig").splitlines():
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _config() -> dict:
    import yaml
    try:
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get("llm") or {}
    except FileNotFoundError:
        return {}


def _orden(tarea: str, cfg: dict) -> list[str]:
    o = cfg.get(tarea)
    if not o:
        raise LLMError(f"falta llm.{tarea} en config.yaml (lista de proveedores)", True)
    if isinstance(o, str):
        o = [o]
    return [str(p).strip().lower() for p in o]


def _modelo(prov: str, tarea: str, cfg: dict) -> str:
    m = ((cfg.get("providers") or {}).get(prov) or {}).get(tarea)
    if not m:
        raise LLMError(f"falta llm.providers.{prov}.{tarea} en config.yaml (nombre del modelo)", True)
    return str(m)


def _clave(prov: str) -> str | None:
    for n in PROVEEDORES[prov]["claves"]:
        if os.environ.get(n):
            return os.environ[n]
    return None


def _llamar(prov: str, modelo: str, contenido, timeout: int) -> str:
    payload = {"model": modelo, "messages": [{"role": "user", "content": contenido}]}
    req = urllib.request.Request(
        PROVEEDORES[prov]["url"], data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {_clave(prov)}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        corto = f"{prov} HTTP {e.code}: {body[:140] or e.reason}"
        if e.code in (401, 403):
            raise LLMError(f"{prov} HTTP {e.code}: clave de API inválida o sin permisos", True)
        if e.code == 429:
            if "insufficient_quota" in body or "billing" in body.lower():
                raise LLMError(f"{prov} HTTP 429: cuota/saldo agotado (revisar plan y facturación)", True)
            raise _Transitorio(f"{prov} HTTP 429: límite de peticiones")
        if e.code in (408, 409) or e.code >= 500:
            raise _Transitorio(corto)
        raise LLMError(corto, True)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise _Transitorio(f"{prov} {type(e).__name__}: {str(e)[:100]}")
    try:
        txt = (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        txt = ""
    if not txt:
        raise _Transitorio(f"{prov}: respuesta vacía")
    return txt


def _ejecutar(tarea: str, contenido, timeout: int | None) -> tuple[str, str]:
    """-> (texto, 'proveedor:modelo'). Recorre el orden de config.yaml."""
    load_env()
    cfg = _config()
    timeout = timeout or int(cfg.get("timeout") or 90)
    fallos: list[str] = []
    for prov in _orden(tarea, cfg):
        if prov not in PROVEEDORES:
            print(f"[llm] proveedor desconocido '{prov}' en llm.{tarea} (se ignora)",
                  file=sys.stderr, flush=True)
            fallos.append(f"{prov}: proveedor desconocido")
            continue
        if not _clave(prov):
            print(f"[llm] falta la clave de {prov} ({'/'.join(PROVEEDORES[prov]['claves'])}); "
                  "paso al siguiente", file=sys.stderr, flush=True)
            fallos.append(f"{prov}: falta la clave")
            continue
        modelo = _modelo(prov, tarea, cfg)
        try:
            return _llamar(prov, modelo, contenido, timeout), f"{prov}:{modelo}"
        except _Transitorio as e:
            print(f"[llm] {e}; paso al siguiente proveedor", file=sys.stderr, flush=True)
            fallos.append(str(e))
    raise LLMError(f"ningún proveedor respondió para '{tarea}': " + " | ".join(fallos),
                   all("falta la clave" in f or "desconocido" in f for f in fallos))


def generate_text_info(prompt: str, timeout: int | None = None) -> tuple[str, str]:
    return _ejecutar("texto", prompt, timeout)


def generate_text(prompt: str, timeout: int | None = None) -> str:
    return generate_text_info(prompt, timeout)[0]


def describe_image_info(img_bytes: bytes, prompt: str, timeout: int | None = None) -> tuple[str, str]:
    b64 = base64.b64encode(img_bytes).decode()
    contenido = [{"type": "text", "text": prompt},
                 {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]
    return _ejecutar("vision", contenido, timeout)


def describe_image(img_bytes: bytes, prompt: str, timeout: int | None = None) -> str:
    return describe_image_info(img_bytes, prompt, timeout)[0]
