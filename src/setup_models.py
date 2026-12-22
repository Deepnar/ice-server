"""ICE's own small models, at the versions it was measured with. Fetched once, before the first start:

    python -m src.setup_models
"""
from huggingface_hub import snapshot_download, try_to_load_from_cache

from src.api.config import settings

ONLY = ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin", "*.jinja"]
MODELS = [
    (settings.embedding_model_name, "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    (settings.retrieval_rerank_model, settings.retrieval_rerank_revision),
    (settings.source_support_model, settings.source_support_revision),
    *([(settings.background_ner_model, None)] if settings.background_ner_model else []),
]


def cached(repo, revision=None) -> bool:
    return any(isinstance(try_to_load_from_cache(repo, name, revision=revision), str)
               for name in ("model.safetensors", "pytorch_model.bin"))


def main():
    for repo, revision in MODELS:
        if cached(repo, revision):
            print(f"{repo}: on disk")
            continue
        print(f"{repo}: downloading", flush=True)
        path = snapshot_download(repo, revision=revision, allow_patterns=ONLY)
        print(f"{repo}: {path}")


if __name__ == "__main__":
    main()
