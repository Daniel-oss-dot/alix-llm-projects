"""Read validated JSONL or Markdown with a JSON metadata front matter block."""

import json
import shutil
from pathlib import Path

from .models import KnowledgeDocument

SEED_CORPUS_DIR = Path(__file__).resolve().parents[3] / "data/samples/knowledge_corpus"


def load_corpus(path: str | Path = SEED_CORPUS_DIR) -> list[KnowledgeDocument]:
    path = Path(path)
    files = (
        sorted(p for p in path.iterdir() if p.suffix in {".jsonl", ".md"})
        if path.is_dir()
        else [path]
    )
    documents = []
    seen = set()
    for file in files:
        try:
            if file.suffix == ".jsonl":
                records = [
                    json.loads(line)
                    for line in file.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            elif file.suffix == ".md":
                # ---\n{JSON metadata}\n---\nMarkdown body; no optional YAML dependency.
                text = file.read_text(encoding="utf-8")
                if not text.startswith("---\n"):
                    raise ValueError("Markdown requires JSON front matter delimited by ---")
                metadata, body = text[4:].split("\n---\n", 1)
                records = [{**json.loads(metadata), "content_markdown": body.strip()}]
            else:
                raise ValueError("Expected a .jsonl or .md corpus file")
            for record in records:
                document = KnowledgeDocument.model_validate(record)
                if document.doc_id in seen:
                    raise ValueError(f"Duplicate doc_id: {document.doc_id}")
                seen.add(document.doc_id)
                documents.append(document)
        except (ValueError, OSError) as exc:
            raise ValueError(f"Invalid corpus file {file.name}: {exc}") from exc
    if not documents:
        raise ValueError("Corpus contains no documents")
    return documents


def export_corpus(datasets_dir: str | Path, source: str | Path = SEED_CORPUS_DIR) -> Path:
    """Validate first, then copy the small seed files into a datasets snapshot."""
    load_corpus(source)
    source = Path(source)
    target = Path(datasets_dir) / "knowledge_corpus"
    target.mkdir(parents=True, exist_ok=True)
    files = source.iterdir() if source.is_dir() else [source]
    for file in files:
        if file.suffix in {".jsonl", ".md"} and file.resolve() != (target / file.name).resolve():
            shutil.copy2(file, target / file.name)
    return target
