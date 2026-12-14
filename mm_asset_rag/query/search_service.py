"""Transport-neutral application service for retrieval requests."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from time import perf_counter

from ..core.observability import Span, get_tracer, runtime_metrics
from ..core.paths import get_assets_dir
from ..core.protocols import SearchBackend, SearchFilter
from ..core.registry import get_active_backend
from ..core.schema import SearchHit
from ..core.settings import get_settings
from .evidence_policy import _terms, lexical_coverage
from .query_rewrite import hybrid_search_with_rewrite, text_search_with_rewrite
from .retrieval import merge_hits

log = logging.getLogger(__name__)


class SearchMode(str, Enum):
    """Supported retrieval routes."""

    TEXT = "text"
    TEXT_TO_IMAGE = "text-to-image"
    IMAGE_TO_IMAGE = "image-to-image"
    HYBRID = "hybrid"
    AUTO = "auto"


@dataclass(frozen=True)
class SearchCommand:
    """A transport-neutral request to retrieve matching assets."""

    query: str
    mode: SearchMode = SearchMode.HYBRID
    image_path: str | Path | None = None
    top_k: int = 5
    min_score: float | None = None
    collection: str | None = None
    metadata_filter: dict[str, object] | None = None
    principal: str | None = None
    source_types: tuple[str, ...] = ()
    path_prefixes: tuple[str, ...] = ()
    created_after: float | None = None
    created_before: float | None = None


class SearchInputError(ValueError):
    """An invalid input supplied to the search application service."""


def _matches_access_policy(hit: SearchHit, command: SearchCommand) -> bool:
    metadata = hit.metadata
    collection = command.collection or "default"
    if metadata.get("collection") != collection:
        return False
    policy_metadata = metadata.get("metadata")
    if not isinstance(policy_metadata, dict):
        policy_metadata = {}
    for key, expected in (command.metadata_filter or {}).items():
        if policy_metadata.get(key) != expected:
            return False
    if command.source_types and metadata.get("source_type") not in command.source_types:
        return False
    if command.path_prefixes:
        source_path = str(metadata.get("source_path") or "")
        if not any(
            source_path == prefix or source_path.startswith(prefix + "/")
            for prefix in command.path_prefixes
        ):
            return False
    if command.created_after is not None or command.created_before is not None:
        raw_created = metadata.get("created_at")
        if not isinstance(raw_created, (int, float)) or isinstance(raw_created, bool):
            return False
        created_at = float(raw_created)
        if command.created_after is not None and created_at < command.created_after:
            return False
        if command.created_before is not None and created_at > command.created_before:
            return False
    principals = metadata.get("allowed_principals")
    if not isinstance(principals, (list, tuple)):
        return False
    return not principals or (command.principal is not None and command.principal in principals)


def _aggregate_documents(hits: list[SearchHit], top_k: int) -> list[SearchHit]:
    """Collapse chunk/version hits to their logical document without copying corpus data."""
    best: dict[str, SearchHit] = {}
    for hit in hits:
        document_id = hit.metadata.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            continue
        current = best.get(document_id)
        if current is None or hit.score > current.score:
            metadata = {**hit.metadata, "document_id": document_id}
            best[document_id] = replace(hit, asset_id=document_id, metadata=metadata)
    return sorted(
        best.values(), key=lambda hit: (-hit.score, str(hit.metadata.get("document_id", "")))
    )[:top_k]


_IMAGE_LABELS = ("图片标题", "图片标签", "VLM 描述", "OCR 文本", "原图")
_IMAGE_SEMANTIC_LABELS = ("VLM 描述", "OCR 文本")


def _split_image_label(line: str) -> tuple[str | None, str]:
    for label in _IMAGE_LABELS:
        for colon in ("：", ":"):
            prefix = f"{label}{colon}"
            if line.startswith(prefix):
                return label, line[len(prefix) :]
    return None, line


def _image_text_evidence(evidence: str) -> str:
    """Return only an image chunk's caption + OCR text.

    ``parsers.image_parser`` renders an image chunk as one labelled block::

        <title> / 图片标题 / 图片标签 / VLM 描述 / OCR 文本 / 原图 <path>

    Title, tags and the source path are all derived from the filename, so
    they must not count as evidence for the negative gate: on a CLIP-only
    corpus they are the *only* text an image has, a Chinese query then
    covers 0% of it, and gating would drop every correct image.
    """
    kept: list[str] = []
    in_ocr = False
    for raw_line in evidence.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        label, value = _split_image_label(line)
        if label is None:
            if in_ocr:
                kept.append(line)
            continue
        in_ocr = label == "OCR 文本"
        if label in _IMAGE_SEMANTIC_LABELS and value.strip():
            kept.append(value.strip())
    return " ".join(kept)


def _image_has_gate_evidence(hit: SearchHit, min_chars: int) -> bool:
    """Whether a hit carries enough caption/OCR text for the gate to be sound."""
    text = _image_text_evidence(hit.evidence)
    return sum(1 for char in text if char.isalpha()) >= min_chars


def _apply_knowledge_policy(hits: list[SearchHit], command: SearchCommand) -> list[SearchHit]:
    candidates = [hit for hit in hits if _matches_access_policy(hit, command)]
    # Image CLIP scores are always positive, so without a lexical floor even
    # an off-topic query returns a full page of unrelated pictures. Apply the
    # floor only to image hits: text/audio/video chunks already have their
    # own evidence gate inside the hybrid/text routes. image-to-image is
    # exempt — its query is an image, not words — and so is any image whose
    # caption+OCR text is too thin to cover a query at all.
    settings = get_settings()
    threshold = float(settings.image_min_lexical_coverage)
    if threshold > 0.0 and command.mode is not SearchMode.IMAGE_TO_IMAGE and _terms(command.query):
        evidence_floor = int(settings.image_gate_min_evidence_chars)
        candidates = [
            hit
            for hit in candidates
            if hit.source_type != "image"
            or not _image_has_gate_evidence(hit, evidence_floor)
            or lexical_coverage(
                command.query,
                [hit],
                max_terms=settings.retrieval_lexical_coverage_max_terms,
            )
            >= threshold
        ]
    return _aggregate_documents(candidates, command.top_k)


class _PolicyFilteredBackend:
    """Attach one immutable native policy filter to every backend route."""

    def __init__(self, backend: SearchBackend, search_filter: SearchFilter) -> None:
        self._backend = backend
        self._search_filter = search_filter
        self.name = getattr(backend, "name", "filtered")

    def search_text(self, *, query: str, top_k: int) -> list[SearchHit]:
        return self._backend.search_text(
            query=query, top_k=top_k, search_filter=self._search_filter
        )

    def search_text_image_sources(self, *, query: str, top_k: int) -> list[SearchHit]:
        return self._backend.search_text_image_sources(
            query=query, top_k=top_k, search_filter=self._search_filter
        )

    def search_text_to_image(self, *, query: str, top_k: int) -> list[SearchHit]:
        return self._backend.search_text_to_image(
            query=query, top_k=top_k, search_filter=self._search_filter
        )

    def search_image(self, *, image_path: Path, top_k: int) -> list[SearchHit]:
        return self._backend.search_image(
            image_path=image_path, top_k=top_k, search_filter=self._search_filter
        )


def resolve_sandboxed_image_path(image_path: str | Path | None) -> Path | None:
    """Resolve an image path strictly inside the configured ``assets/`` directory."""
    if not image_path:
        return None
    assets_dir = get_assets_dir().resolve()
    raw = Path(image_path)
    if raw.is_absolute():
        raise SearchInputError("image_path must be relative to assets/")
    try:
        resolved = (assets_dir / raw).resolve()
    except OSError as exc:
        raise SearchInputError(f"image_path cannot be resolved: {exc}") from exc
    if not resolved.is_relative_to(assets_dir):
        raise SearchInputError("image_path resolves outside assets/")
    if not resolved.is_file():
        raise SearchInputError(f"image_path not found or not a regular file: {raw}")
    return resolved


def coerce_search_mode(mode: str | SearchMode) -> SearchMode:
    """Parse a route mode while retaining the legacy input-error message."""
    try:
        return SearchMode(mode)
    except ValueError as exc:
        raise SearchInputError(
            f"unknown mode {mode!r}; expected one of "
            "'auto', 'text', 'text-to-image', 'image-to-image', 'hybrid'"
        ) from exc


def dispatch_search(
    *,
    query: str,
    mode: str | SearchMode,
    image_path: str | Path | None,
    top_k: int,
    collection: str | None = None,
    metadata_filter: dict[str, object] | None = None,
    principal: str | None = None,
    source_types: tuple[str, ...] = (),
    path_prefixes: tuple[str, ...] = (),
    created_after: float | None = None,
    created_before: float | None = None,
) -> list[SearchHit]:
    """Execute one primitive request through the typed search command boundary."""
    return get_search_service().execute(
        SearchCommand(
            query=query,
            mode=coerce_search_mode(mode),
            image_path=image_path,
            top_k=top_k,
            collection=collection,
            metadata_filter=metadata_filter,
            principal=principal,
            source_types=source_types,
            path_prefixes=path_prefixes,
            created_after=created_after,
            created_before=created_before,
        )
    )


def _image_source_lexical_hits(
    backend: SearchBackend, *, query: str, top_k: int
) -> list[SearchHit]:
    """Lexical/BM25 recall restricted to image-source chunk text.

    Feeds the ``TEXT_TO_IMAGE`` route: CLIP handles visual semantics while
    this pass matches OCR text, VLM captions and tags — the text that lives
    *inside* an image and that CLIP cannot recall reliably. Returns an empty
    list when the fusion switch is off, its weight is non-positive, or the
    route fails: the caller then keeps CLIP-only behaviour, so a lexical
    outage never breaks image search.
    """
    settings = get_settings()
    if not settings.text_to_image_lexical_fusion:
        return []
    if float(settings.text_to_image_lexical_weight) <= 0.0:
        return []
    try:
        hits = backend.search_text_image_sources(query=query, top_k=top_k)
        return [hit for hit in hits if isinstance(hit, SearchHit)]
    except Exception as exc:  # best-effort enhancement, never fatal
        log.warning("text-to-image lexical fusion unavailable (%s): %s", type(exc).__name__, exc)
        return []


def _coarse_candidates(
    backend: SearchBackend, command: SearchCommand, policy: SearchFilter
) -> tuple[str, ...] | None:
    """Stage 1 of the two-level index: candidate document ids.

    ``None`` means "no file-level stage" — the backend has no such
    capability, the collection was never built, or the lookup failed. The
    caller then keeps single-level retrieval, so a missing file index
    degrades instead of emptying every result page.
    """
    search = getattr(backend, "search_file_candidates", None)
    if search is None:
        return None
    settings = get_settings()
    try:
        found = search(
            query=command.query,
            top_k=int(getattr(settings, "two_level_candidate_files", 200)),
            search_filter=policy,
        )
    except Exception as exc:  # coarse stage is an optimisation, never fatal
        log.warning("two-level coarse stage unavailable (%s): %s", type(exc).__name__, exc)
        return None
    if found is None:
        return None
    return tuple(str(document_id) for document_id in found if document_id)


class SearchService:
    """Execute typed retrieval commands through the active search backend."""

    def __init__(self, backend: SearchBackend | None = None) -> None:
        self._backend = backend if backend is not None else get_active_backend()

    def execute(self, command: SearchCommand) -> list[SearchHit]:
        """Execute one typed retrieval command (traced at this boundary)."""
        # Instrument at the typed-command boundary, not at ``dispatch_search``:
        # eval harnesses and the answer pipeline call ``execute`` directly, so
        # a span here covers every entry path.
        with get_tracer().start_span(
            "search.dispatch",
            attributes={
                "mode": str(command.mode),
                "top_k": command.top_k,
                "collection": command.collection or "default",
            },
            input=command.query,
        ) as span:
            return self._execute(command, span)

    def _execute(self, command: SearchCommand, span: Span) -> list[SearchHit]:
        started_at = perf_counter()
        mode = coerce_search_mode(command.mode)
        if mode is SearchMode.AUTO:
            if command.image_path:
                mode = SearchMode.IMAGE_TO_IMAGE
            elif any(
                token in command.query.lower()
                for token in ("图片", "照片", "海报", "图像", "image", "photo")
            ):
                mode = SearchMode.HYBRID
            else:
                mode = SearchMode.HYBRID
        image_path = (
            resolve_sandboxed_image_path(command.image_path)
            if mode in {SearchMode.IMAGE_TO_IMAGE, SearchMode.HYBRID}
            else None
        )
        policy = SearchFilter(
            collection=command.collection or "default",
            metadata=command.metadata_filter or {},
            principal=command.principal,
            source_types=command.source_types,
            path_prefixes=command.path_prefixes,
            created_after=command.created_after,
            created_before=command.created_before,
        )
        # Two-level index: pick candidate files first, then run the chunk
        # search inside them. ``None`` means the file-level stage is not
        # available (flag off, or the collection was never built) and the
        # request runs single-level exactly as before.
        candidate_ids: tuple[str, ...] | None = None
        two_level = bool(getattr(get_settings(), "two_level_index", False))
        if two_level and mode in {SearchMode.TEXT, SearchMode.HYBRID}:
            candidate_ids = _coarse_candidates(self._backend, command, policy)
            if candidate_ids is not None:
                policy = replace(policy, document_ids=candidate_ids)
        native_backend = _PolicyFilteredBackend(self._backend, policy)

        def finish(candidates: list[SearchHit]) -> list[SearchHit]:
            if candidate_ids is not None:
                allowed = set(candidate_ids)
                candidates = [hit for hit in candidates if hit.asset_id in allowed]
            hits = _apply_knowledge_policy(candidates, command)
            reason = (
                "" if hits else ("no_candidates" if not candidates else "access_policy_filtered")
            )
            elapsed_ms = int((perf_counter() - started_at) * 1000)
            # Trace tags replace the whole list, so set them exactly once at
            # the single point where the final route is known.
            span.set_tags([f"route:{mode.value}", f"collection:{command.collection or 'default'}"])
            span.update(
                output={
                    "returned": len(hits),
                    "candidates": len(candidates),
                    "route": mode.value,
                    "reason": reason or "none",
                }
            )
            runtime_metrics.record_retrieval(
                route=mode.value,
                elapsed_ms=elapsed_ms,
                candidates=len(candidates),
                returned=len(hits),
                reason=reason or "none",
            )
            log.info(
                "retrieval_event route=%s elapsed_ms=%d candidates=%d returned=%d reason=%s",
                mode.value,
                elapsed_ms,
                len(candidates),
                len(hits),
                reason or "none",
            )
            return hits

        # The coarse stage ran and matched no file at all: the answer is an
        # empty page, and running the chunk search would be wasted work.
        if candidate_ids == ():
            return finish([])

        if mode is SearchMode.TEXT:
            hits = text_search_with_rewrite(
                command.query,
                top_k=command.top_k,
                min_score=command.min_score,
                backend=native_backend,
            )
            return finish(hits)
        if mode is SearchMode.TEXT_TO_IMAGE:
            clip_hits = native_backend.search_text_to_image(
                query=command.query, top_k=command.top_k
            )
            lexical_hits = _image_source_lexical_hits(
                native_backend, query=command.query, top_k=command.top_k
            )
            if not lexical_hits:
                return finish(clip_hits)
            settings = get_settings()
            effective_min = settings.min_score if command.min_score is None else command.min_score
            return finish(
                merge_hits(
                    [clip_hits, lexical_hits],
                    [1.0, float(settings.text_to_image_lexical_weight)],
                    top_k=command.top_k,
                    min_score=effective_min,
                )
            )
        if mode is SearchMode.IMAGE_TO_IMAGE:
            if image_path is None:
                raise SearchInputError("image_path required for image-to-image")
            return finish(native_backend.search_image(image_path=image_path, top_k=command.top_k))
        hits = hybrid_search_with_rewrite(
            command.query,
            image_path=image_path,
            top_k=command.top_k,
            min_score=command.min_score,
            backend=native_backend,
        )
        return finish(hits)


def get_search_service() -> SearchService:
    """Return the production search application service."""
    return SearchService()
