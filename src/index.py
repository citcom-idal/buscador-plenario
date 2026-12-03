"""Embeddings del corpus (BGE-M3) para la búsqueda semántica."""
from __future__ import annotations

_embedder_cache: dict = {}


def get_embedder(cfg):
    from sentence_transformers import SentenceTransformer
    key = cfg.embeddings.model
    if key not in _embedder_cache:
        # BGE-M3 solo publica pytorch_model.bin (sin safetensors). Con transformers
        # 4.46.3 (FIJADO en requirements) torch.load del .bin esta permitido, asi que
        # NO forzamos safetensors: evita el lio del marcador .no_exist de huggingface_hub
        # que sombrea copias locales tras reorganizarse la cache.
        # fp16 + tope de secuencia para que BGE-M3 quepa en los 4 GB de la RTX 3050.
        dtype = "float16" if cfg.embeddings.device == "cuda" else "float32"
        m = SentenceTransformer(
            key, device=cfg.embeddings.device,
            model_kwargs={"use_safetensors": False, "torch_dtype": dtype},
        )
        m.max_seq_length = 512
        _embedder_cache[key] = m
    return _embedder_cache[key]
