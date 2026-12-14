"""Tests for the transport-neutral search application service."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from mm_asset_rag.core.protocols import SearchFilter
from mm_asset_rag.core.schema import SearchHit
from mm_asset_rag.query import search_service
from mm_asset_rag.query.search_service import (
    SearchCommand,
    SearchInputError,
    SearchMode,
    SearchService,
    dispatch_search,
)


def test_search_service_has_no_concrete_qdrant_dependency() -> None:
    source = Path("mm_asset_rag/query/search_service.py").read_text(encoding="utf-8")

    assert "backends.qdrant_backend" not in source
    assert "qdrant_text_search" not in source


def test_dispatch_search_builds_one_transport_neutral_command(monkeypatch) -> None:
    commands = []
    monkeypatch.setattr(
        search_service, "get_search_service", lambda: SimpleNamespace(execute=commands.append)
    )

    assert (
        search_service.dispatch_search(query="needle", mode="hybrid", image_path=None, top_k=3)
        is None
    )
    assert commands == [SearchCommand(query="needle", mode=SearchMode.HYBRID, top_k=3)]


def test_dispatch_search_builds_file_management_filters(monkeypatch) -> None:
    commands: list[SearchCommand] = []
    monkeypatch.setattr(
        search_service, "get_search_service", lambda: SimpleNamespace(execute=commands.append)
    )

    dispatch_search(
        query="合同",
        mode="hybrid",
        image_path=None,
        top_k=3,
        source_types=("document", "video"),
        path_prefixes=("contracts/2024",),
    )
    assert commands[0].source_types == ("document", "video")
    assert commands[0].path_prefixes == ("contracts/2024",)


def test_execute_filters_candidates_by_created_at_window(monkeypatch) -> None:
    """Time-scoped search must exclude assets outside the requested window."""

    def _hit(document_id: str, created_at: float | None) -> SearchHit:
        metadata: dict[str, object] = {
            "document_id": document_id,
            "collection": "default",
            "metadata": {},
            "allowed_principals": [],
        }
        if created_at is not None:
            metadata["created_at"] = created_at
        return SearchHit(
            route="qdrant_text",
            score=0.9,
            asset_id=document_id,
            title=document_id,
            source_type="document",
            source_path=f"docs/{document_id}.pdf",
            evidence="body",
            metadata=metadata,
        )

    hits = [
        _hit("old", 1_700_000_000.0),
        _hit("new", 1_720_000_000.0),
        _hit("untimed", None),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: hits)

    result = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(query="needle", mode=SearchMode.TEXT, created_after=1_710_000_000.0)
    )
    assert [hit.asset_id for hit in result] == ["new"]

    windowed = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(
            query="needle",
            mode=SearchMode.TEXT,
            created_after=1_690_000_000.0,
            created_before=1_710_000_000.0,
        )
    )
    assert [hit.asset_id for hit in windowed] == ["old"]


def _image_parser_evidence(document_id: str, caption: str, ocr: str = "") -> str:
    """Render an image chunk exactly like ``parsers.image_parser.parse_image``."""
    return (
        f"{document_id}\n\n"
        f"图片标题：{document_id}\n"
        f"图片标签：\n"
        f"VLM 描述：{caption}\n"
        f"OCR 文本：\n{ocr}\n"
        f"原图：images/{document_id}.jpg"
    )


def _image_hit(document_id: str, evidence: str) -> SearchHit:
    return SearchHit(
        route="qdrant_text_to_image",
        score=0.31,
        asset_id=document_id,
        title=document_id,
        source_type="image",
        source_path=f"images/{document_id}.jpg",
        evidence=evidence,
        metadata={
            "document_id": document_id,
            "collection": "default",
            "metadata": {},
            "allowed_principals": [],
        },
    )


def test_image_negative_gate_drops_unrelated_images(monkeypatch) -> None:
    """Off-topic queries must be able to return zero image results.

    The gate is opt-in (default 0.0) because it is only sound when images
    carry OCR/caption text; this test pins the enabled behaviour.
    """
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            image_min_lexical_coverage=0.2,
            image_gate_min_evidence_chars=4,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )

    def _image(document_id: str, caption: str) -> SearchHit:
        return _image_hit(document_id, _image_parser_evidence(document_id, caption))

    hits = [
        _image("brain", "a photo of a human brain scan"),
        _image("panda", "大熊猫 黑白 动物"),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: hits)
    service = SearchService(backend=SimpleNamespace())

    # Chinese query with no matching OCR/caption → empty (ask for "熊猫" but
    # the only matching image is labelled 大熊猫, whose bigrams don't cover it).
    off_topic = service.execute(SearchCommand(query="强化学习", mode=SearchMode.TEXT, top_k=5))
    assert off_topic == []

    # A query whose terms do appear in the caption survives the gate.
    on_topic = service.execute(SearchCommand(query="大熊猫 黑白", mode=SearchMode.TEXT, top_k=5))
    assert [hit.asset_id for hit in on_topic] == ["panda"]

    # image-to-image is exempt: its query is a picture, not words.
    monkeypatch.setattr(search_service, "resolve_sandboxed_image_path", lambda _: Path("q.png"))
    backend = SimpleNamespace(
        search_image=lambda *, image_path, top_k, search_filter: hits,
    )
    i2i = SearchService(backend=backend).execute(
        SearchCommand(
            query="brain.jpg", mode=SearchMode.IMAGE_TO_IMAGE, image_path="q.png", top_k=5
        )
    )
    assert {hit.asset_id for hit in i2i} == {"brain", "panda"}  # two distinct documents


@pytest.mark.parametrize(
    "evidence",
    [
        pytest.param(
            _image_parser_evidence("Caltech Panda 01", ""),
            id="filename-only",
        ),
        pytest.param(
            _image_parser_evidence("Caltech Panda 01", "", "è\n70.44"),
            id="ocr-noise",
        ),
    ],
)
def test_image_gate_exempts_images_without_caption_text(monkeypatch, evidence) -> None:
    """A gate that fires on filename-only images kills recall for free.

    Enabling IMAGE_MIN_LEXICAL_COVERAGE on a CLIP-only corpus used to drop
    every Chinese query (zh text->image hit_rate 1.000 -> 0.000): title,
    tags and path are filename-derived, so coverage is 0 by construction.
    Such hits carry no text the gate could score, so they stay.
    """
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            image_min_lexical_coverage=0.2,
            image_gate_min_evidence_chars=4,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )
    hit = _image_hit("Caltech Panda 01", evidence)
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: [hit])

    hits = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(query="熊猫", mode=SearchMode.TEXT, top_k=5)
    )

    assert [result.asset_id for result in hits] == ["Caltech Panda 01"]


def test_image_gate_still_fires_when_a_caption_exists(monkeypatch) -> None:
    """The evidence floor must not disarm the gate on captioned corpora."""
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            image_min_lexical_coverage=0.2,
            image_gate_min_evidence_chars=4,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )
    hits = [
        _image_hit("panda", _image_parser_evidence("panda", "大熊猫 黑白 动物")),
        _image_hit("brain", _image_parser_evidence("brain", "human brain scan")),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: hits)

    matched = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(query="强化学习", mode=SearchMode.TEXT, top_k=5)
    )

    assert matched == []


def test_image_text_evidence_excludes_filename_fields() -> None:
    """Only caption and OCR count; title, tags and path never do."""
    evidence = _image_parser_evidence("Caltech Panda 01", "大熊猫在吃竹子", "熊猫 100")
    text = search_service._image_text_evidence(evidence)

    assert "大熊猫在吃竹子" in text
    assert "熊猫 100" in text
    assert "Caltech" not in text
    assert "images/" not in text
    assert search_service._image_text_evidence("brain.jpg") == ""


def test_image_negative_gate_is_off_by_default(monkeypatch) -> None:
    """Default 0.0 keeps CLIP top-k — the gate is opt-in.

    On a CLIP-only corpus image evidence is just an English filename, so a
    default-on gate would silently drop every correct hit for Chinese
    queries (measured: zh text->image hit_rate 1.000 -> 0.000 at 0.2).
    """
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            image_min_lexical_coverage=0.0,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )
    hit = SearchHit(
        route="qdrant_text_to_image",
        score=0.31,
        asset_id="brain",
        title="brain",
        source_type="image",
        source_path="images/brain.jpg",
        evidence="a photo of a human brain scan",
        metadata={
            "document_id": "brain",
            "collection": "default",
            "metadata": {},
            "allowed_principals": [],
        },
    )
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: [hit])

    hits = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(query="强化学习", mode=SearchMode.TEXT, top_k=5)
    )

    assert [hit.asset_id for hit in hits] == ["brain"]


def test_execute_applies_file_management_filters_to_candidates(monkeypatch) -> None:
    """Service-layer filter is the backstop when a backend ignores native predicates."""

    def _hit(document_id: str, source_type: str, path: str) -> SearchHit:
        return SearchHit(
            route="qdrant_text",
            score=0.9,
            asset_id=document_id,
            title=document_id,
            source_type=source_type,
            source_path=path,
            metadata={
                "document_id": document_id,
                "collection": "default",
                "source_type": source_type,
                "source_path": path,
                "metadata": {},
                "allowed_principals": [],
            },
        )

    hits = [
        _hit("wanted", "document", "contracts/2024/a.pdf"),
        _hit("wrong-type", "image", "contracts/2024/a.jpg"),
        _hit("wrong-folder", "document", "notes/a.pdf"),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *a, **k: hits)

    result = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(
            query="合同",
            mode=SearchMode.TEXT,
            source_types=("document",),
            path_prefixes=("contracts/2024",),
        )
    )
    assert [hit.asset_id for hit in result] == ["wanted"]


def test_execute_forwards_per_call_min_score_to_text_and_hybrid_rewrite(monkeypatch) -> None:
    calls: list[tuple] = []
    backend = SimpleNamespace()

    monkeypatch.setattr(
        search_service,
        "text_search_with_rewrite",
        lambda query, *, top_k, min_score, backend: (
            calls.append(("text", query, top_k, min_score, backend)) or []
        ),
    )
    monkeypatch.setattr(
        search_service,
        "hybrid_search_with_rewrite",
        lambda query, *, image_path, top_k, min_score, backend: (
            calls.append(("hybrid", query, image_path, top_k, min_score, backend)) or []
        ),
    )
    search = SearchService(backend=backend)

    assert (
        search.execute(SearchCommand(query="needle", mode=SearchMode.TEXT, top_k=3, min_score=0.01))
        == []
    )
    assert search.execute(SearchCommand(query="needle", top_k=2, min_score=0.02)) == []
    assert calls[0][:4] == ("text", "needle", 3, 0.01)
    assert calls[1][:5] == ("hybrid", "needle", None, 2, 0.02)
    assert calls[0][-1]._backend is backend
    assert calls[1][-1]._backend is backend


def test_execute_uses_backend_for_image_modes_and_requires_image_for_image_to_image() -> None:
    calls: list[tuple] = []
    backend = SimpleNamespace(
        search_text_to_image=lambda *, query, top_k, search_filter: (
            calls.append(("text-to-image", query, top_k)) or []
        ),
        search_text_image_sources=lambda *, query, top_k, search_filter: (
            calls.append(("image-source-text", query, top_k)) or []
        ),
        search_image=lambda *, image_path, top_k, search_filter: (
            calls.append(("image-to-image", image_path, top_k)) or []
        ),
    )
    search = SearchService(backend=backend)

    assert (
        search.execute(SearchCommand(query="needle", mode=SearchMode.TEXT_TO_IMAGE, top_k=3)) == []
    )
    with pytest.raises(SearchInputError, match="image_path required for image-to-image"):
        search.execute(SearchCommand(query="needle", mode=SearchMode.IMAGE_TO_IMAGE, top_k=3))
    assert calls == [
        ("text-to-image", "needle", 3),
        ("image-source-text", "needle", 3),
    ]


def test_text_to_image_fuses_clip_hits_with_image_source_lexical_hits(monkeypatch) -> None:
    """OCR/caption text must be able to surface an image CLIP ranked lower."""

    def _hit(document_id: str, route: str, score: float) -> SearchHit:
        return SearchHit(
            route=route,
            score=score,
            asset_id=document_id,
            title=document_id,
            source_type="image",
            source_path=f"images/{document_id}.jpg",
            evidence="quarterly revenue chart",
            metadata={
                "document_id": document_id,
                "collection": "default",
                "metadata": {},
                "allowed_principals": [],
            },
        )

    backend = SimpleNamespace(
        search_text_to_image=lambda *, query, top_k, search_filter: [_hit("clip-only", "t2i", 0.9)],
        search_text_image_sources=lambda *, query, top_k, search_filter: [
            _hit("ocr-match", "image_source_text", 12.0)
        ],
    )
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            text_to_image_lexical_fusion=True,
            text_to_image_lexical_weight=0.5,
            min_score=0.0,
            image_min_lexical_coverage=0.2,
            image_gate_min_evidence_chars=4,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )

    hits = SearchService(backend=backend).execute(
        SearchCommand(query="quarterly revenue", mode=SearchMode.TEXT_TO_IMAGE, top_k=5)
    )

    assert [hit.asset_id for hit in hits] == ["clip-only", "ocr-match"]

    # Switching the fusion off restores the historical CLIP-only route.
    monkeypatch.setattr(
        search_service,
        "get_settings",
        lambda: SimpleNamespace(
            text_to_image_lexical_fusion=False,
            text_to_image_lexical_weight=0.5,
            min_score=0.0,
            image_min_lexical_coverage=0.2,
            image_gate_min_evidence_chars=4,
            retrieval_lexical_coverage_max_terms=12,
        ),
    )
    clip_only = SearchService(backend=backend).execute(
        SearchCommand(query="quarterly revenue", mode=SearchMode.TEXT_TO_IMAGE, top_k=5)
    )
    assert [hit.asset_id for hit in clip_only] == ["clip-only"]


def test_auto_mode_routes_picture_requests_to_image_search(monkeypatch) -> None:
    calls: list[str] = []
    backend = SimpleNamespace(
        search_text_to_image=lambda **kwargs: calls.append("image") or [],
    )
    monkeypatch.setattr(
        search_service,
        "hybrid_search_with_rewrite",
        lambda *args, **kwargs: calls.append("hybrid") or [],
    )
    search = SearchService(backend=backend)

    search.execute(SearchCommand(query="找 KO 活动照片", mode=SearchMode.AUTO))
    search.execute(SearchCommand(query="联宝发展史是什么", mode=SearchMode.AUTO))

    assert calls == ["hybrid", "hybrid"]


def test_search_service_logs_route_latency_candidates_and_empty_reason(monkeypatch, caplog) -> None:
    import logging

    monkeypatch.setattr(search_service, "hybrid_search_with_rewrite", lambda *_args, **_kwargs: [])
    with caplog.at_level(logging.INFO, logger="mm_asset_rag.query.search_service"):
        result = SearchService(backend=SimpleNamespace()).execute(
            SearchCommand(
                query="不存在", mode=SearchMode.AUTO, collection="team", principal="alice"
            )
        )

    assert result == []
    assert "retrieval_event" in caplog.text
    assert "route=hybrid" in caplog.text
    assert "candidates=0" in caplog.text
    assert "reason=no_candidates" in caplog.text


def test_execute_filters_policy_and_aggregates_chunks_by_document(monkeypatch) -> None:
    hits = [
        SearchHit(
            route="qdrant_text",
            score=0.8,
            asset_id="report_v2",
            title="Report",
            source_type="pdf",
            source_path="pdfs/report.pdf",
            evidence="best",
            metadata={
                "document_id": "report",
                "collection": "team",
                "metadata": {"department": "eng"},
                "allowed_principals": ["alice"],
            },
        ),
        SearchHit(
            route="qdrant_text",
            score=0.4,
            asset_id="report_v1",
            title="Report",
            source_type="pdf",
            source_path="pdfs/report.pdf",
            evidence="older",
            metadata={
                "document_id": "report",
                "collection": "team",
                "metadata": {"department": "eng"},
                "allowed_principals": ["alice"],
            },
        ),
        SearchHit(
            route="qdrant_text",
            score=0.9,
            asset_id="private",
            title="Private",
            source_type="pdf",
            source_path="pdfs/private.pdf",
            evidence="no",
            metadata={
                "document_id": "private",
                "collection": "team",
                "metadata": {"department": "eng"},
                "allowed_principals": ["bob"],
            },
        ),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *args, **kwargs: hits)

    result = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(
            query="needle",
            mode=SearchMode.TEXT,
            collection="team",
            metadata_filter={"department": "eng"},
            principal="alice",
        )
    )

    assert [hit.asset_id for hit in result] == ["report"]
    assert result[0].metadata["document_id"] == "report"


def test_execute_fails_closed_for_missing_or_malformed_acl(monkeypatch) -> None:
    """Only an explicit empty ACL is public at the service defense layer."""
    hits = [
        SearchHit(
            route="qdrant_text",
            score=0.9,
            asset_id="public-list",
            title="Public list",
            source_type="pdf",
            source_path="pdfs/public-list.pdf",
            metadata={
                "document_id": "public-list",
                "collection": "team",
                "metadata": {},
                "allowed_principals": [],
            },
        ),
        SearchHit(
            route="qdrant_text",
            score=0.8,
            asset_id="public-tuple",
            title="Public tuple",
            source_type="pdf",
            source_path="pdfs/public-tuple.pdf",
            metadata={
                "document_id": "public-tuple",
                "collection": "team",
                "metadata": {},
                "allowed_principals": (),
            },
        ),
        SearchHit(
            route="qdrant_text",
            score=1.0,
            asset_id="missing-acl",
            title="Missing ACL",
            source_type="pdf",
            source_path="pdfs/missing.pdf",
            metadata={"document_id": "missing-acl", "collection": "team", "metadata": {}},
        ),
        SearchHit(
            route="qdrant_text",
            score=1.0,
            asset_id="malformed-acl",
            title="Malformed ACL",
            source_type="pdf",
            source_path="pdfs/malformed.pdf",
            metadata={
                "document_id": "malformed-acl",
                "collection": "team",
                "metadata": {},
                "allowed_principals": "alice",
            },
        ),
    ]
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *args, **kwargs: hits)

    result = SearchService(backend=SimpleNamespace()).execute(
        SearchCommand(query="needle", mode=SearchMode.TEXT, collection="team")
    )

    assert [hit.asset_id for hit in result] == ["public-list", "public-tuple"]


def test_execute_drops_hit_without_document_identity(monkeypatch) -> None:
    """A physical asset ID must not establish a v2 retrieval identity."""
    hit = SearchHit(
        route="qdrant_text",
        score=1.0,
        asset_id="physical-asset",
        title="Legacy",
        source_type="pdf",
        source_path="pdfs/legacy.pdf",
        metadata={"collection": "team", "metadata": {}, "allowed_principals": []},
    )
    monkeypatch.setattr(search_service, "text_search_with_rewrite", lambda *args, **kwargs: [hit])

    assert (
        SearchService(backend=SimpleNamespace()).execute(
            SearchCommand(query="needle", mode=SearchMode.TEXT, collection="team")
        )
        == []
    )


def test_execute_passes_policy_filter_to_every_native_route(monkeypatch) -> None:
    """SearchService wraps all route calls with the requested native policy filter."""
    calls: list[tuple[str, SearchFilter]] = []

    class Backend:
        name = "capture"

        def search_text(self, *, query, top_k, search_filter):
            calls.append(("text", search_filter))
            return []

        def search_text_to_image(self, *, query, top_k, search_filter):
            calls.append(("text-to-image", search_filter))
            return []

        def search_text_image_sources(self, *, query, top_k, search_filter):
            calls.append(("image-source-text", search_filter))
            return []

        def search_image(self, *, image_path, top_k, search_filter):
            calls.append(("image-to-image", search_filter))
            return []

    backend = Backend()
    monkeypatch.setattr(
        search_service,
        "text_search_with_rewrite",
        lambda query, *, top_k, backend, **kwargs: backend.search_text(query=query, top_k=top_k),
    )
    monkeypatch.setattr(
        search_service,
        "hybrid_search_with_rewrite",
        lambda query, *, image_path, top_k, backend, **kwargs: (
            backend.search_text(query=query, top_k=top_k)
            + backend.search_text_to_image(query=query, top_k=top_k)
            + (
                backend.search_image(image_path=image_path, top_k=top_k)
                if image_path is not None
                else []
            )
        ),
    )
    monkeypatch.setattr(search_service, "resolve_sandboxed_image_path", lambda _: Path("image.png"))
    command = SearchCommand(
        query="needle",
        mode=SearchMode.TEXT,
        collection="engineering",
        metadata_filter={"department": "search"},
        principal="alice",
    )
    search = SearchService(backend=backend)
    search.execute(command)
    search.execute(SearchCommand(**{**command.__dict__, "mode": SearchMode.TEXT_TO_IMAGE}))
    search.execute(
        SearchCommand(
            **{**command.__dict__, "mode": SearchMode.IMAGE_TO_IMAGE, "image_path": "image.png"}
        )
    )
    search.execute(
        SearchCommand(**{**command.__dict__, "mode": SearchMode.HYBRID, "image_path": "image.png"})
    )

    expected = SearchFilter("engineering", {"department": "search"}, "alice")
    assert calls == [
        ("text", expected),
        ("text-to-image", expected),
        ("image-source-text", expected),
        ("image-to-image", expected),
        ("text", expected),
        ("text-to-image", expected),
        ("image-to-image", expected),
    ]


def _two_level_settings(**overrides):
    base = dict(
        two_level_index=True,
        two_level_candidate_files=200,
        image_min_lexical_coverage=0.0,
        image_gate_min_evidence_chars=4,
        retrieval_lexical_coverage_max_terms=12,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _text_hit(document_id: str) -> SearchHit:
    return SearchHit(
        route="qdrant_text",
        score=0.9,
        asset_id=document_id,
        title=document_id,
        source_type="document",
        source_path=f"documents/{document_id}.csv",
        evidence="body",
        metadata={
            "document_id": document_id,
            "collection": "docs",
            "metadata": {},
            "allowed_principals": ["alice"],
        },
    )


def _patch_text_route(monkeypatch) -> None:
    monkeypatch.setattr(
        search_service,
        "text_search_with_rewrite",
        lambda query, *, top_k, min_score, backend: backend.search_text(query=query, top_k=top_k),
    )


def test_two_level_index_restricts_chunk_search_to_candidate_files(monkeypatch) -> None:
    """Stage 2 must only see the files the coarse stage picked."""
    seen: dict = {}

    def _search_text(*, query, top_k, search_filter):
        seen["filter"] = search_filter
        return [_text_hit("doc-a"), _text_hit("doc-b")]

    backend = SimpleNamespace(
        name="stub",
        search_file_candidates=lambda *, query, top_k, search_filter: ["doc-a"],
        search_text=_search_text,
    )
    monkeypatch.setattr(search_service, "get_settings", lambda: _two_level_settings())
    _patch_text_route(monkeypatch)

    hits = SearchService(backend=backend).execute(
        SearchCommand(
            query="needle", mode=SearchMode.TEXT, top_k=5, collection="docs", principal="alice"
        )
    )

    assert [hit.asset_id for hit in hits] == ["doc-a"]
    assert seen["filter"].document_ids == ("doc-a",)


def test_two_level_index_falls_back_when_no_file_index(monkeypatch) -> None:
    """A missing file-level collection keeps single-level retrieval intact."""
    seen: dict = {}

    def _search_text(*, query, top_k, search_filter):
        seen["filter"] = search_filter
        return [_text_hit("doc-a"), _text_hit("doc-b")]

    backend = SimpleNamespace(
        name="stub",
        search_file_candidates=lambda *, query, top_k, search_filter: None,
        search_text=_search_text,
    )
    monkeypatch.setattr(search_service, "get_settings", lambda: _two_level_settings())
    _patch_text_route(monkeypatch)

    hits = SearchService(backend=backend).execute(
        SearchCommand(
            query="needle", mode=SearchMode.TEXT, top_k=5, collection="docs", principal="alice"
        )
    )

    assert {hit.asset_id for hit in hits} == {"doc-a", "doc-b"}
    assert seen["filter"].document_ids == ()


def test_two_level_index_skips_the_chunk_search_without_candidates(monkeypatch) -> None:
    calls: list[str] = []
    backend = SimpleNamespace(
        name="stub",
        search_file_candidates=lambda *, query, top_k, search_filter: [],
        search_text=lambda **kwargs: calls.append("search"),
    )
    monkeypatch.setattr(search_service, "get_settings", lambda: _two_level_settings())
    _patch_text_route(monkeypatch)

    hits = SearchService(backend=backend).execute(
        SearchCommand(
            query="needle", mode=SearchMode.TEXT, top_k=5, collection="docs", principal="alice"
        )
    )

    assert hits == []
    assert calls == []


def test_two_level_index_is_ignored_when_disabled(monkeypatch) -> None:
    calls: list[str] = []

    def _search_file_candidates(**kwargs):
        calls.append("coarse")
        return ["doc-a"]

    backend = SimpleNamespace(
        name="stub",
        search_file_candidates=_search_file_candidates,
        search_text=lambda *, query, top_k, search_filter: [_text_hit("doc-b")],
    )
    monkeypatch.setattr(
        search_service, "get_settings", lambda: _two_level_settings(two_level_index=False)
    )
    _patch_text_route(monkeypatch)

    hits = SearchService(backend=backend).execute(
        SearchCommand(
            query="needle", mode=SearchMode.TEXT, top_k=5, collection="docs", principal="alice"
        )
    )

    assert calls == []
    assert [hit.asset_id for hit in hits] == ["doc-b"]
