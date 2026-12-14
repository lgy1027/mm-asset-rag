"""Pluggable extension points for ``mm-asset-rag``.

Capability Protocols describe the contracts each backend / parser / embedder
may satisfy. The runtime ``Registry`` (in ``registry.py``) provides a single
source of truth for what implementations are available.

New parsers and embedders register against these protocols. Supporting a new
modality end to end also requires the active backend and user-facing routes to
handle that modality.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..ingest.assets import IngestAsset
from .schema import ParsedChunk

# ─── Parser ──────────────────────────────────────────────────────────────


@runtime_checkable
class Parser(Protocol):
    """Parse a single source asset into a flat list of ``ParsedChunk``.

    Each ``ParsedChunk`` carries modality-neutral ``metadata`` — callers
    store ``asset_id`` / ``source_type`` / ``page`` / ``parser`` / etc. and
    downstream embedding / retrieval steps don't need to special-case the
    parser that produced them.

    ``name`` distinguishes implementations of the same ``source_type`` (e.g.
    ``"pymupdf"`` vs ``"paddleocr_vl"`` for ``source_type="pdf"``); the
    registry keys on ``(source_type, name)``.
    """

    name: str
    source_type: str  # "pdf" | "image" | "audio" | "video"

    def parse(self, asset: IngestAsset, **options: object) -> list[ParsedChunk]: ...


# ─── Embedder ────────────────────────────────────────────────────────────


@runtime_checkable
class Embedder(Protocol):
    """Embed content of a single modality into a fixed-dim vector.

    ``dim`` and ``modality`` drive collection naming in any
    ``VectorBackend``: the active collection becomes
    ``{base}_{modality}_{dim}d`` (or similar). ``name`` is the model
    identifier used for logging / debugging.

    Modality-specific helpers live in :class:`TextEmbedderProtocol`
    and :class:`ImageEmbedderProtocol`; an embedder opts into either
    or both as appropriate. The Qdrant adapter uses ``isinstance``
    to check the capability at the call site, so a custom audio
    embedder that implements only :class:`Embedder` is still a
    valid participant in the registry.
    """

    name: str
    modality: str  # "text" | "image" | "audio" | "video_frame"

    def dim(self) -> int: ...

    def embed(self, content: object) -> list[float]: ...

    def embed_batch(self, contents: list[object]) -> list[list[float]]: ...


@runtime_checkable
class TextEmbedderProtocol(Protocol):
    """Mixin protocol an :class:`Embedder` implements to handle text.

    ``qdrant_text_search`` and ``build_qdrant_text_index`` call
    ``embed_text`` directly when the registered embedder conforms to
    this Protocol; otherwise they fall back to the generic
    ``embed_batch`` path.

    Optional sparse / ColBERT capabilities are *not* declared as
    Protocol methods (default implementations would break
    ``runtime_checkable``). Instead, call sites probe with
    ``getattr(embedder, "embed_text_sparse", None)`` /
    ``getattr(embedder, "embed_text_colbert", None)`` so an embedder
    that only emits dense vectors (the OpenAI-compatible
    :class:`TextEmbedder`) is still a valid participant. The
    Some optional embedders may expose these methods when
    its model supports them (e.g. ``BAAI/bge-m3``).
    """

    def embed_text(self, text: str) -> list[float]: ...


@runtime_checkable
class ImageEmbedderProtocol(Protocol):
    """Mixin protocol an :class:`Embedder` implements to handle images.

    ``qdrant_image_to_image_search`` / ``build_qdrant_image_index`` use
    ``embed_image`` / ``embed_image_batch`` when the registered
    embedder conforms; the helper returns ``None`` for files the
    underlying model cannot process (e.g. non-image paths), letting
    the caller skip them without a hard error.
    """

    def embed_image(self, path: Path) -> list[float] | None: ...

    def embed_image_batch(self, paths: list[Path]) -> list[list[float] | None]: ...


# ─── Backend capabilities ────────────────────────────────────────────────


@dataclass(frozen=True)
class SearchFilter:
    """Policy predicates that a vector backend applies before ranking.

    ``source_types`` and ``path_prefixes`` are *file-management* filters:
    both must be satisfied when supplied (AND), and multiple values inside
    one field are OR-ed. An empty tuple means "no constraint" — this keeps
    existing callers unchanged. Backends that lack the corresponding
    payload fields should ignore them (or return no hits); see each
    adapter's translation layer for details.
    """

    collection: str = "default"
    metadata: Mapping[str, object] = field(default_factory=dict)
    principal: str | None = None
    source_types: tuple[str, ...] = ()
    path_prefixes: tuple[str, ...] = ()
    # Inclusive epoch-second bounds on the asset's ingest timestamp. ``None``
    # on either side leaves that bound open. Assets indexed before the
    # ``created_at`` payload field existed never match a bounded query, so
    # time-scoped search needs a reindex once.
    created_after: float | None = None
    created_before: float | None = None
    # Coarse-to-fine stage 2: restrict the chunk search to these document
    # ids (the candidate files picked by the file-level index). Empty means
    # "no constraint", so single-level deployments are unaffected.
    document_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.collection:
            raise ValueError("collection is required")
        object.__setattr__(self, "metadata", dict(self.metadata))


@runtime_checkable
class SearchBackend(Protocol):
    """Backend capability required by the retrieval application service."""

    name: str

    def search_text(
        self, *, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[object]: ...

    def search_text_image_sources(
        self, *, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[object]: ...

    def search_text_to_image(
        self, *, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[object]: ...

    def search_image(
        self, *, image_path: Path, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[object]: ...

    def search_file_candidates(
        self, *, query: str, top_k: int, search_filter: SearchFilter | None = None
    ) -> list[str] | None:
        """Coarse stage of the two-level index: candidate document ids.

        Optional capability. ``None`` means "no file-level index available";
        the service then runs single-level retrieval instead of returning an
        empty page, so a backend without this method (or a deployment that
        never built the file index) keeps working unchanged.
        """
        ...


@runtime_checkable
class IndexBackend(Protocol):
    """Backend capability required by ingest and collection lifecycle workflows."""

    name: str

    def ensure_collection(
        self,
        *,
        name: str,
        dim: int,
        sparse: bool = False,
    ) -> None: ...

    def drop_collection(self, name: str) -> None: ...

    def upsert(
        self,
        *,
        collection: str,
        points: list[object],
        wait: bool = True,
    ) -> int: ...

    def retrieve_existing_ids(self, *, collection: str, ids: list[str]) -> set[str]: ...

    def upsert_text(
        self, *, progress_cb: object | None = None, force_recreate: bool = False
    ) -> tuple[int, str]: ...

    def upsert_image(
        self, *, progress_cb: object | None = None, force_recreate: bool = False
    ) -> tuple[int, str]: ...

    def delete_documents(self, document_ids: set[str]) -> dict[str, int]:
        """Delete documents from all backend-native index representations."""
        ...

    def index_exists(self, kind: str) -> bool:
        """Return whether a backend-native text or image index is available."""
        ...

    def invalidate_caches(self) -> None:
        """Discard backend-derived in-process caches after a corpus mutation."""
        ...

    def close(self) -> None:
        """Release backend-owned process resources during application shutdown."""
        ...


@runtime_checkable
class KnowledgeBackend(SearchBackend, IndexBackend, Protocol):
    """Backend capability used by both retrieval and ingestion workflows."""
