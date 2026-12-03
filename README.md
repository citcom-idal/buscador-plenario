# Buscador RAG Multimodal de Sedipualb@

Asistente que responde preguntas sobre la plataforma de administración electrónica
**Sedipualb@** usando como fuentes los manuales en PDF, los vídeos tutoriales y las
páginas de ayuda y FAQ. Cada respuesta cita la fuente exacta: la página del manual,
la captura o el minuto del vídeo.

Proyecto del **Reto 2** de [IDAL — Intelligent Data Analysis Laboratory](https://www.uv.es/uvweb/servicio-investigacion/es/grupos-investigacion-1285947851930.html?p2=1889),
Escuela Técnica Superior de Ingeniería (ETSE), **Universitat de València**.

## ¿Qué hace?

- **Búsqueda semántica** sobre el corpus documental, con embeddings BGE-M3 en ChromaDB.
- **Citas verificables**: página del PDF, captura extraída o segundo exacto del vídeo.
- **Ingesta incremental**: solo se reindexa lo nuevo o cambiado.
- **Capturas descritas por visión**: las imágenes de los manuales se indexan con su descripción.
- **Vídeos indexados por minutos**: transcripción y troceado en ventanas de ~30 s citables al segundo.
- **Votos de utilidad** para medir la calidad de las respuestas.

## Fuentes de datos

Todo se carga bajo `data/sedipualba/` y las rutas se declaran en `config.yaml`:

| Carpeta | Contenido |
|---|---|
| `manuales/` | Manuales en PDF |
| `videos/` | Vídeos y audio de tutoriales |
| `FAQ_ayudas/` | Páginas de ayuda y FAQ descargadas en markdown |
| `Tickets/` | Tickets resueltos |

## Cómo funciona

| Bloque | Qué hace | Módulos |
|---|---|---|
| Configuración | Rutas y parámetros en un único `config.yaml` | `src/config.py` |
| Ingesta | PDFs, capturas, vídeos y páginas a fragmentos citables | `src/manuales.py` |
| Embeddings | BGE-M3 sobre ChromaDB | `src/index.py` |
| Transcripción | faster-whisper para los vídeos tutoriales | `src/transcribe.py` |
| LLM | Respuestas y descripciones de capturas por API | `src/llm.py` |
| Interfaz | FastAPI + página Tailwind | `app/server.py`, `app/index.html` |

## Instalación y uso

```bash
python -m pip install -r requirements.txt
python -m src.manuales ingest      # indexa lo que haya en data/sedipualba/
python -m app.server               # http://localhost:8000
```

En Windows, `scripts/setup.ps1` prepara el entorno y `arrancar.ps1` lanza la app.

### Ingesta masiva de vídeos

En la pestaña de manuales se puede **subir un `.txt` con un enlace de YouTube por línea**
(o pegar los enlaces). El formato admite título opcional y comentarios:

```
# tutoriales de Sedipualb@
https://www.youtube.com/watch?v=bNEozmtq-9g
https://youtu.be/mFbXnfL6Yw8 | Tutorial SEFACE
```

Los vídeos se procesan **en secuencia** (descarga, transcripción e indexado por minutos);
los ya procesados se saltan solos. Si uno falla, el lote **sigue con el siguiente** y el
enlace se anota en `data/sedipualba/videos/videos_pendientes.txt`; al reintentar, los que
ya van bien desaparecen de ese fichero. Por línea de comandos, lo mismo:

```bash
python scripts/generar_manual.py --desde-fichero data/sedipualba/videos/enlaces_yt.txt
python scripts/generar_manual.py --desde-fichero data/sedipualba/videos/videos_pendientes.txt
```

### Ingesta de ayudas en Markdown

Los ficheros `.md` de `data/sedipualba/FAQ_ayudas/` se indexan por secciones (títulos `#`,
`##`, `###`...) y se citan como **fichero + sección**. La ingesta es incremental, igual que
la de los PDFs: solo se reindexa lo nuevo o cambiado.

```bash
python -m src.manuales ingest                                  # masiva: todos los .md (y lo nuevo del resto)
python -m src.manuales ingest --only md:FAQ_139_dipualba.md    # incremental: un fichero
python -m src.manuales eliminar md:FAQ_139_dipualba.md         # borra vectores + fichero
```

En la pestaña de manuales hay un bloque **«Añadir ayudas en Markdown»** para subir un
fichero o indexar de una vez todos los `.md` de la carpeta; el botón **Eliminar** de
«Fuentes indexadas» aplica la misma lógica reintentable que en PDFs y vídeos.

## Documentación

En [`documentos_explicativos/`](documentos_explicativos/) están la memoria técnica y la
documentación de cada bloque.

## Equipo

David Puertes Santonja, Narcís Casián Romega, Jorge García Pozuelo e Iñaki Martín Sorribes.

---

<sub>Los datos del corpus (manuales, vídeos, capturas y base vectorial) no forman parte de
este repositorio: se generan en local.</sub>
