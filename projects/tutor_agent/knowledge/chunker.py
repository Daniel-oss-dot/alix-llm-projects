"""Heading-aware chunks; fenced code and example/dialogue paragraphs are atomic."""

import hashlib
import re

from .models import KnowledgeChunk, KnowledgeDocument, cefr_to_rank


class StructuredKnowledgeChunker:
    def __init__(self, max_chunk_chars: int = 550, chunk_overlap: int = 64):
        if max_chunk_chars < 1 or not 0 <= chunk_overlap < max_chunk_chars:
            raise ValueError("Require 0 <= chunk_overlap < max_chunk_chars")
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _sections(markdown: str) -> list[tuple[str, str]]:
        sections = []
        parent, path, lines, fence = "", "Introduction", [], None
        for line in markdown.splitlines():
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                char = marker[1][0]
                if fence is None:
                    fence = char
                elif char == fence:
                    fence = None
            heading = re.match(r"^(#{2,3})\s+(.+?)\s*#*\s*$", line) if fence is None else None
            if heading:
                if "\n".join(lines).strip():
                    sections.append((path, "\n".join(lines).strip()))
                if len(heading[1]) == 2:
                    parent = heading[2]
                    path = parent
                else:
                    path = f"{parent} > {heading[2]}" if parent else heading[2]
                lines = []
            else:
                lines.append(line)
        if "\n".join(lines).strip():
            sections.append((path, "\n".join(lines).strip()))
        return sections

    @staticmethod
    def _blocks(text: str) -> list[tuple[str, bool]]:
        blocks, lines, fence = [], [], None
        for line in text.splitlines():
            marker = re.match(r"^\s*(`{3,}|~{3,})", line)
            if marker:
                if fence is None:
                    if lines:
                        blocks.append(("\n".join(lines), False))
                        lines = []
                    fence = marker[1][0]
                    lines.append(line)
                else:
                    lines.append(line)
                    if marker[1][0] == fence:
                        blocks.append(("\n".join(lines), True))
                        lines, fence = [], None
            elif not line.strip() and fence is None:
                if lines:
                    block = "\n".join(lines)
                    # A list of examples or speaker turns stays together, even if oversized.
                    atomic = bool(re.search(r"(?m)^(?:\s*[-*]\s|[\w ]{1,24}:\s)", block))
                    blocks.append((block, atomic))
                    lines = []
            else:
                lines.append(line)
        if lines:
            block = "\n".join(lines)
            blocks.append(
                (
                    block,
                    fence is not None
                    or bool(re.search(r"(?m)^(?:\s*[-*]\s|[\w ]{1,24}:\s)", block)),
                )
            )
        return blocks

    def _split(self, text: str) -> list[str]:
        if len(text) <= self.max_chunk_chars:
            return [text]
        units = []
        for block, atomic in self._blocks(text):
            if atomic:
                units.append(block)
            else:
                # Do not cut inside a sentence to meet a nominal size limit.
                units.extend(
                    s.strip()
                    for s in re.split(r"(?<=[。！？.!?])\s+|(?<=[。！？])|\n", block)
                    if s.strip()
                )
        result, current = [], []
        for unit in units:
            if current and len("\n\n".join([*current, unit])) > self.max_chunk_chars:
                result.append("\n\n".join(current))
                overlap = []
                if self.chunk_overlap:
                    for previous in reversed(current):
                        if len("\n\n".join([previous, *overlap])) > self.chunk_overlap:
                            break
                        overlap.insert(0, previous)
                current = overlap
                if current and len("\n\n".join([*current, unit])) > self.max_chunk_chars:
                    current = []
            current.append(unit)
        if current:
            result.append("\n\n".join(current))
        return result

    def chunk_document(self, document: KnowledgeDocument) -> list[KnowledgeChunk]:
        chunks = []
        for path, body in self._sections(document.content_markdown):
            for raw_text in self._split(body):
                index = len(chunks)
                chunk_id = hashlib.sha256(f"{document.doc_id}:{path}:{index}".encode()).hexdigest()[
                    :24
                ]
                breadcrumb = (
                    f"[{document.source_type.value} | CEFR {document.cefr_level.value} | "
                    f"{document.title} > {path}]"
                )
                chunks.append(
                    KnowledgeChunk(
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        source_type=document.source_type,
                        title=document.title,
                        section_path=path,
                        cefr_level=document.cefr_level,
                        cefr_rank=cefr_to_rank(document.cefr_level),
                        grammar_tags=document.grammar_tags,
                        topic_tags=document.topic_tags,
                        raw_text=raw_text,
                        indexed_text=f"{breadcrumb}\n{raw_text}",
                        citation_label=f"{document.doc_id}#{path}",
                    )
                )
        return chunks

    def chunk_documents(self, documents: list[KnowledgeDocument]) -> list[KnowledgeChunk]:
        return [chunk for document in documents for chunk in self.chunk_document(document)]
