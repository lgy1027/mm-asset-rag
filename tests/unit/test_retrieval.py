"""Tests for mm_asset_rag.query.retrieval.

The Qdrant client is replaced with a MagicMock that returns deterministic
hits so the merge / RRF fusion logic can be exercised offline.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mm_asset_rag.core.schema import SearchHit
from mm_asset_rag.query import retrieval

RRF_K = retrieval.RRF_K


def _make_hit(asset_id: str, route: str, score: float, source_type: str = "pdf") -> SearchHit:
    return SearchHit(
        route=route,
        score=score,
        asset_id=asset_id,
        title=asset_id,
        source_type=source_type,
        source_path=f"{asset_id}.pdf",
        evidence=f"evidence-for-{asset_id}",
        metadata={"document_id": asset_id},
    )


def _search_backend(
    *,
    text_hits: list[SearchHit] | None = None,
    text_to_image_hits: list[SearchHit] | None = None,
    search_image=None,
) -> SimpleNamespace:
    return SimpleNamespace(
        search_text=lambda *, query, top_k: list(text_hits or []),
        search_text_to_image=lambda *, query, top_k: list(text_to_image_hits or []),
        search_image=search_image or (lambda *, image_path, top_k: []),
    )


# ─── RRF fusion (rank-based) ──────────────────────────────────────────────


def test_merge_hits_rrf_combines_routes_for_same_asset() -> None:
    """An asset surfacing in two routes sums the per-route RRF contributions."""
    groups = [
        [_make_hit("a", "text", 1.0)],
        [_make_hit("a", "text_to_image", 1.0)],
    ]
    weights = [0.6, 0.4]
    merged = retrieval.merge_hits(groups, weights, top_k=5)
    assert len(merged) == 1
    assert merged[0].asset_id == "a"
    assert sorted(merged[0].metadata["routes"]) == ["text", "text_to_image"]
    # rank=1 in each route: 0.6/(60+1) + 0.4/(60+1) = 1.0/61
    assert merged[0].score == pytest.approx(1.0 / (RRF_K + 1))


def test_merge_hits_aggregates_versions_and_chunks_by_document_id() -> None:
    """A document result retains the best representative version/chunk evidence."""
    version_one = _make_hit("old-asset", "text", 0.6)
    version_one.metadata.update({"document_id": "report", "chunk_id": "old"})
    version_two = _make_hit("new-asset", "text_to_image", 0.9)
    version_two.evidence = "new representative evidence"
    version_two.metadata.update({"document_id": "report", "chunk_id": "new"})

    merged = retrieval.merge_hits([[version_one], [version_two]], [0.5, 0.5], top_k=5)

    assert len(merged) == 1
    assert merged[0].metadata["document_id"] == "report"
    assert merged[0].metadata["chunk_id"] == "new"
    assert merged[0].evidence == "new representative evidence"


def test_merge_hits_preserves_internal_cache_id_for_answer_images() -> None:
    hit = _make_hit("public-document", "text", 0.9)
    hit.cache_id = "physical-cache-key"
    hit.images = [{"path": "images/figure.png"}]

    [merged] = retrieval.merge_hits([[hit]], [1.0], top_k=5)

    assert merged.cache_id == "physical-cache-key"
    assert merged.images == [{"path": "images/figure.png"}]


def test_merge_hits_drops_missing_or_empty_document_identity() -> None:
    """Fusion must never group a v2 hit by its physical asset ID fallback."""
    missing = _make_hit("physical-asset", "text", 1.0)
    missing.metadata.pop("document_id")
    empty = _make_hit("another-asset", "text", 0.9)
    empty.metadata["document_id"] = ""
    valid = _make_hit("compatibility-slot", "text", 0.8)
    valid.metadata["document_id"] = "report"

    merged = retrieval.merge_hits([[missing, empty, valid]], [1.0], top_k=5)

    assert [hit.asset_id for hit in merged] == ["report"]


def test_merge_hits_preserves_raw_score_for_reranker() -> None:
    """``merge_hits`` overwrites ``hit.score`` with the RRF contribution, so
    the original route score (CLIP cosine for image routes) is preserved in
    ``metadata['raw_score']`` for the reranker to read."""
    groups = [[_make_hit("img", "text_to_image", 0.35, source_type="image")]]
    merged = retrieval.merge_hits(groups, [1.0], top_k=5)
    assert merged[0].metadata["raw_score"] == 0.35
    # The fused score is the RRF contribution, not the raw CLIP cosine.
    assert merged[0].score == pytest.approx(1.0 / (RRF_K + 1))
    assert merged[0].score != 0.35


def test_filter_low_evidence_hits_rejects_unrelated_document() -> None:
    hit = _make_hit("policy", "text", 0.9)
    hit.evidence = "年度预算和行政审批流程。" + "本节介绍行政经费的审批与预算管理流程。" * 12

    assert retrieval.filter_low_evidence_hits("量子电池材料研究", [hit]) == []


def test_filter_low_evidence_hits_keeps_matching_document() -> None:
    hit = _make_hit("battery", "text", 0.9)
    hit.evidence = "量子电池材料研究介绍了电极材料与储能性能。"

    assert retrieval.filter_low_evidence_hits("量子电池材料研究", [hit]) == [hit]


def test_filter_low_evidence_hits_drops_individual_weak_hits() -> None:
    weak = _make_hit("weak", "text", 0.9)
    weak.evidence = "行政审批流程。" + "本节介绍行政经费的审批与预算管理流程。" * 12
    strong = _make_hit("strong", "text", 0.8)
    strong.evidence = "量子电池材料研究介绍了电极材料。" + "量子点与储能性能的关系详见下文。" * 12

    filtered = retrieval.filter_low_evidence_hits("量子电池材料研究", [weak, strong])

    assert [hit.asset_id for hit in filtered] == ["strong"]


def test_merge_hits_rrf_top_rank_scores_higher_than_second() -> None:
    """Within a single route the rank-1 hit scores above the rank-2 hit."""
    groups = [[_make_hit(f"id{i}", "text", 1.0 / (i + 1)) for i in range(5)]]
    merged = retrieval.merge_hits(groups, [1.0], top_k=5)
    assert len(merged) == 5
    # highest raw score -> rank 1 -> highest RRF contribution
    assert merged[0].asset_id == "id0"
    assert merged[0].score > merged[1].score
    assert merged[0].score == pytest.approx(1.0 / (RRF_K + 1))
    assert merged[1].score == pytest.approx(1.0 / (RRF_K + 2))


def test_merge_hits_top_k() -> None:
    groups = [[_make_hit(f"id{i}", "text", 1.0 / (i + 1)) for i in range(5)]]
    merged = retrieval.merge_hits(groups, [1.0], top_k=2)
    assert len(merged) == 2
    # highest score first
    assert merged[0].score >= merged[1].score


def test_merge_hits_rrf_decouples_score_scales() -> None:
    """A route with small raw scores can still contribute high ranks.

    The old ``score/max`` normalisation coupled routes' scales: a route
    whose max was 0.3 would be normalised to 1.0 and dominate. RRF uses
    rank only, so a hit at rank 1 in a low-score route contributes the
    same as rank 1 in a high-score route.
    """
    groups = [
        [_make_hit("low_scale", "text", 0.05)],  # tiny score but rank 1
        [_make_hit("high_scale", "text_to_image", 0.99)],  # rank 1 too
    ]
    weights = [1.0, 1.0]
    merged = retrieval.merge_hits(groups, weights, top_k=5)
    # Both rank-1 hits get the same RRF contribution; two distinct assets.
    assert {h.asset_id for h in merged} == {"low_scale", "high_scale"}
    assert merged[0].score == merged[1].score  # equal RRF contributions


def test_merge_hits_same_asset_across_routes_sums_contributions() -> None:
    """An asset at rank 1 in both routes sums two 1/61 contributions."""
    groups = [
        [_make_hit("shared", "text", 0.8), _make_hit("other", "text", 0.7)],
        [_make_hit("shared", "text_to_image", 0.5)],
    ]
    merged = retrieval.merge_hits(groups, [0.5, 0.5], top_k=5)
    # shared: rank1 route1 + rank1 route2 = 0.5/61 + 0.5/61 = 1/61
    # other: rank2 route1 = 0.5/62
    shared = next(h for h in merged if h.asset_id == "shared")
    other = next(h for h in merged if h.asset_id == "other")
    assert shared.score == pytest.approx(0.5 / (RRF_K + 1) + 0.5 / (RRF_K + 1))
    assert other.score == pytest.approx(0.5 / (RRF_K + 2))
    assert shared.score > other.score


def test_merge_hits_skips_zero_score_hits() -> None:
    """A zero-score hit is skipped so it doesn't pollute the rank space."""
    groups = [[_make_hit("zero", "text", 0.0), _make_hit("real", "text", 0.5)]]
    merged = retrieval.merge_hits(groups, [1.0], top_k=5)
    # zero is skipped; real becomes rank 1
    assert {h.asset_id for h in merged} == {"real"}
    assert merged[0].score == pytest.approx(1.0 / (RRF_K + 1))


def test_merge_hits_skips_zero_weight_routes() -> None:
    """A route with weight 0 contributes nothing."""
    groups = [
        [_make_hit("a", "text", 1.0)],
        [_make_hit("b", "text_to_image", 1.0)],
    ]
    weights = [1.0, 0.0]
    merged = retrieval.merge_hits(groups, weights, top_k=5)
    # b's route is skipped entirely
    assert {h.asset_id for h in merged} == {"a"}


def test_merge_hits_min_score_soft_floor() -> None:
    """``min_score`` is a soft low-end guard on the tiny RRF score.

    RRF scores are ~0.0164, so a floor of 0.001 trims only the
    smallest contributions. The default 0.0 keeps everything.
    """
    groups = [
        [
            _make_hit("top", "text", 1.0),
            _make_hit("tail", "text", 0.0001),
        ]
    ]
    # default 0.0 keeps both
    merged_default = retrieval.merge_hits(groups, [1.0], top_k=5)
    assert {h.asset_id for h in merged_default} == {"top", "tail"}

    # floor above tail's contribution drops only tail
    tail_score = 1.0 / (RRF_K + 2)
    merged_floored = retrieval.merge_hits(groups, [1.0], top_k=5, min_score=tail_score + 1e-9)
    assert {h.asset_id for h in merged_floored} == {"top"}


def test_merge_hits_empty_groups() -> None:
    assert retrieval.merge_hits([], [], top_k=5) == []


def test_merge_hits_does_not_mutate_input() -> None:
    hit = _make_hit("a", "text", 1.0)
    groups = [[hit]]
    retrieval.merge_hits(groups, [1.0], top_k=5)
    assert hit.score == 1.0  # unchanged


def test_merge_hits_deterministic_tie_break() -> None:
    """Ties on raw score are broken by asset_id so ranking is stable."""
    groups = [[_make_hit("b", "text", 1.0), _make_hit("a", "text", 1.0)]]
    merged = retrieval.merge_hits(groups, [1.0], top_k=5)
    # Both rank 1 by score; asset_id "a" wins the tie-break.
    assert merged[0].asset_id == "a"


# ─── hybrid_search wiring ─────────────────────────────────────────────────


def test_hybrid_search_forwards_min_score(monkeypatch, fixed_vector) -> None:
    """``hybrid_search`` reads ``Settings.min_score`` and passes it to ``merge_hits``.

    RRF scores are tiny (~0.0164 for rank 1). The default ``min_score=0.0``
    keeps everything; a floor above the top hit's RRF score drops all.
    """
    backend = _search_backend(
        text_hits=[
            _make_hit("a", "qdrant_text", 1.0),
            _make_hit("b", "qdrant_text", 0.3),
        ],
    )
    settings = retrieval.get_settings()
    monkeypatch.setattr(settings, "hybrid_weight_text", 0.8)
    monkeypatch.setattr(settings, "hybrid_weight_text_to_image", 0.2)
    # Disable reranker so we test the merge path directly.
    monkeypatch.setattr(settings, "reranker_enabled", False)
    monkeypatch.setattr(settings, "retrieval_min_lexical_coverage", 0.0)

    # Default 0.0 keeps both a (rank 1) and b (rank 2).
    monkeypatch.setattr(settings, "min_score", 0.0)
    hits = retrieval.hybrid_search("evidence-for-a", backend=backend)
    assert {h.asset_id for h in hits} == {"a", "b"}

    # Floor above a's RRF score drops everything.
    a_score = 0.8 / (RRF_K + 1)
    monkeypatch.setattr(settings, "min_score", a_score + 0.001)
    hits = retrieval.hybrid_search("evidence", backend=backend)
    assert hits == []


def test_hybrid_search_uses_search_backend_port(monkeypatch, fixed_vector) -> None:
    text_hits = [_make_hit("a", "qdrant_text", 0.9)]
    text_to_image_hits = [_make_hit("b", "qdrant_text_to_image", 0.7)]

    # Disable reranker so the merge path is the only thing exercised.
    settings = retrieval.get_settings()
    monkeypatch.setattr(settings, "reranker_enabled", False)
    monkeypatch.setattr(settings, "retrieval_min_lexical_coverage", 0.0)

    backend = SimpleNamespace(
        search_text=lambda *, query, top_k: text_hits,
        search_text_to_image=lambda *, query, top_k: text_to_image_hits,
        search_image=lambda *, image_path, top_k: [],
    )

    hits = retrieval.hybrid_search("evidence-for-a", backend=backend)
    assert {hit.asset_id for hit in hits} == {"a", "b"}


def test_hybrid_search_uses_settings_weights(monkeypatch, fixed_vector) -> None:
    """Weights passed to merge_hits must come from ``Settings``."""
    text_hits = [_make_hit("a", "qdrant_text", 1.0)]
    text_to_image_hits = [_make_hit("b", "qdrant_text_to_image", 1.0)]

    settings = retrieval.get_settings()
    monkeypatch.setattr(settings, "reranker_enabled", False)

    backend = _search_backend(
        text_hits=text_hits,
        text_to_image_hits=text_to_image_hits,
    )

    captured: dict[str, list[float]] = {}

    # Capture the real merge_hits before monkeypatching it so the fake
    # wrapper doesn't recurse into itself.
    real_merge = retrieval.merge_hits

    def _fake_merge(groups, weights, top_k, **kwargs):
        captured["weights"] = list(weights)
        return real_merge(groups, weights, top_k, **kwargs)

    monkeypatch.setattr("mm_asset_rag.query.retrieval.merge_hits", _fake_merge)

    # Tighten text-to-image so a different score from the default is observable.
    monkeypatch.setattr(settings, "hybrid_weight_text", 0.70)
    monkeypatch.setattr(settings, "hybrid_weight_text_to_image", 0.30)

    retrieval.hybrid_search("anything", backend=backend)

    assert captured["weights"] == [0.70, 0.30]


def test_hybrid_search_skips_image_route_when_weight_zero(monkeypatch, fixed_vector) -> None:
    """Image-to-image route must not be called when its weight is <= 0."""
    text_hits = [_make_hit("a", "qdrant_text", 1.0)]
    text_to_image_hits = [_make_hit("b", "qdrant_text_to_image", 1.0)]

    settings = retrieval.get_settings()
    monkeypatch.setattr(settings, "reranker_enabled", False)

    called = {"i2i": 0}

    def _track(*, image_path, top_k):
        called["i2i"] += 1
        return []

    backend = _search_backend(
        text_hits=text_hits,
        text_to_image_hits=text_to_image_hits,
        search_image=_track,
    )

    from pathlib import Path

    # Set image-to-image weight to 0.0; even when an image_path is
    # supplied, the route should be skipped to avoid wasted round-trips.
    monkeypatch.setattr(settings, "hybrid_weight_image_to_image", 0.0)

    retrieval.hybrid_search("q", image_path=Path("/tmp/nonexistent.png"), backend=backend)

    assert called["i2i"] == 0


def test_hybrid_search_calls_image_route_when_weight_positive(monkeypatch, fixed_vector) -> None:
    """Image-to-image route is consulted when its weight is > 0 and an image_path is given."""
    settings = retrieval.get_settings()
    monkeypatch.setattr(settings, "reranker_enabled", False)

    called = {"i2i": 0}

    def _track(*, image_path, top_k):
        called["i2i"] += 1
        return [_make_hit("c", "qdrant_image_to_image", 1.0)]

    backend = _search_backend(
        text_hits=[_make_hit("a", "qdrant_text", 1.0)],
        text_to_image_hits=[_make_hit("b", "qdrant_text_to_image", 1.0)],
        search_image=_track,
    )

    from pathlib import Path

    monkeypatch.setattr(settings, "hybrid_weight_image_to_image", 0.10)

    retrieval.hybrid_search("q", image_path=Path("/tmp/nonexistent.png"), backend=backend)

    assert called["i2i"] == 1


def test_hybrid_search_default_image_to_image_weight_is_positive(monkeypatch, fixed_vector) -> None:
    """The default image-to-image weight is now 0.15 so the route is consulted."""
    settings = retrieval.get_settings()
    assert settings.hybrid_weight_image_to_image == 0.15
    monkeypatch.setattr(settings, "reranker_enabled", False)

    called = {"i2i": 0}

    def _track(*, image_path, top_k):
        called["i2i"] += 1
        return []

    backend = _search_backend(search_image=_track)

    from pathlib import Path

    # Use the default weight (don't monkeypatch it).
    retrieval.hybrid_search("q", image_path=Path("/tmp/nonexistent.png"), backend=backend)
    assert called["i2i"] == 1


def test_filter_low_evidence_hits_caps_denominator_for_long_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verbose NL queries expand to many CJK bigrams; a long relevant
    chunk may still fail a fixed fraction of the full term set. The
    denominator cap keeps such hits while still suppressing lexically
    unsupported long evidence."""
    from mm_asset_rag.core.settings import get_settings

    monkeypatch.setattr(get_settings(), "retrieval_lexical_coverage_max_terms", 12, raising=False)
    pad = "这是一段用于撑长证据文本的填充说明，确保文本长度超过过滤门限。"
    relevant = _make_hit("consult", "text", 0.9)
    relevant.title = "空腹力_52_第四章_（5）需要向主治医师咨询的情况"
    relevant.evidence = "服用降血糖药物的人请务必先向主治医生咨询再开始轻松断食。" + pad * 6
    unrelated = _make_hit("bath", "text", 0.8)
    unrelated.title = "空腹力_59_第五章_（6）泡澡的惊人功效"
    unrelated.evidence = "泡澡的水压可以收紧腰围促进代谢。" + pad * 6

    long_query = "那本讲断食的书里，提醒说吃降血糖药的人不能擅自断食，必须要先问医生的音频"

    filtered = retrieval.filter_low_evidence_hits(long_query, [relevant, unrelated])

    assert [hit.asset_id for hit in filtered] == ["consult"]


def test_filter_low_evidence_hits_bypasses_short_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short segments (audio windows, bullets) are correct answers too
    sparse to gate lexically — the filter must not reject them."""
    from mm_asset_rag.core.settings import get_settings

    monkeypatch.setattr(get_settings(), "retrieval_min_evidence_chars", 200, raising=False)
    short_hit = _make_hit("clip", "text", 0.9)
    short_hit.evidence = "每天晒被二十分钟排出体内寒气"  # < 200 chars, paraphrase-only

    kept = retrieval.filter_low_evidence_hits("夏天怎么去寒气", [short_hit])

    assert kept == [short_hit]


def test_merge_hits_one_chunk_per_document_per_group() -> None:
    """Many chunks of one document must not stack RRF contributions.

    Regression: a video asset with 13 VLM-frame chunks occupied ~10 of
    the per-variant top-k slots, so its asset-level RRF score scaled
    with min(chunk_count, top_k) instead of relevance and it out-ranked
    exact-match single-chunk assets on every query. Within one group a
    document contributes exactly one term — its best rank.
    """
    spam_chunks = [_make_hit(f"spam-chunk-{i}", "text", 0.5 - i * 0.01) for i in range(5)]
    for chunk in spam_chunks:
        chunk.metadata["document_id"] = "spam-doc"
    relevant = _make_hit("relevant-doc-chunk", "text", 0.4)

    merged = retrieval.merge_hits([spam_chunks + [relevant]], [1.0], top_k=5)

    by_id = {hit.asset_id: hit for hit in merged}
    # spam-doc appears at ranks 1-5 in the group but must contribute once.
    assert by_id["spam-doc"].score == pytest.approx(1.0 / (RRF_K + 1))
    assert by_id["relevant-doc-chunk"].score == pytest.approx(1.0 / (RRF_K + 6))
    # And the document still appears once in the output, not five times.
    assert [hit.asset_id for hit in merged].count("spam-doc") == 1


def test_filter_low_evidence_hits_drops_short_segments_with_zero_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short hit sharing no query term at all is off-topic, not a paraphrase.

    Measured on docs100: a 164-char Docker chunk with 0% coverage was the
    only hit returned for "怎样配置家用路由器的 Wi-Fi 7 加密?".
    """
    from mm_asset_rag.core.settings import get_settings

    monkeypatch.setattr(get_settings(), "retrieval_min_evidence_chars", 200, raising=False)
    short_hit = _make_hit("docker", "text", 0.9)
    short_hit.evidence = "7、安装docker\n\n7、安装docker\n\n```txt\n1 docker run"

    kept = retrieval.filter_low_evidence_hits("怎样配置家用路由器的Wi-Fi 7加密？", [short_hit])

    assert kept == []


def test_filter_low_rerank_hits_drops_text_below_raw_score_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blended scores are min-maxed per pool; only the raw score is calibrated."""
    from mm_asset_rag.core.settings import get_settings

    monkeypatch.setattr(get_settings(), "retrieval_min_rerank_score", 0.002)
    weak = _make_hit("weak", "qdrant_text", 0.9)
    weak.metadata["rerank_score"] = 0.001
    strong = _make_hit("strong", "qdrant_text", 0.8)
    strong.metadata["rerank_score"] = 0.5
    unscored = _make_hit("fallback", "qdrant_text", 0.7)
    image = _make_hit("picture", "qdrant_text_to_image", 0.6, source_type="image")
    image.metadata["rerank_score"] = 0.0001  # CLIP cosine, never gated here

    kept = retrieval.filter_low_rerank_hits([weak, strong, unscored, image])

    assert [hit.asset_id for hit in kept] == ["strong", "fallback", "picture"]


def test_hybrid_search_applies_rerank_score_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reranked pool whose best raw score is near zero must come back empty."""
    from mm_asset_rag.core.settings import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "retrieval_min_rerank_score", 0.01)
    monkeypatch.setattr(settings, "retrieval_min_lexical_coverage", 0.0)

    candidate = _make_hit("candidate", "qdrant_text", 1.0)
    irrelevant = _make_hit("irrelevant", "qdrant_text", 1.0)
    irrelevant.metadata["rerank_score"] = 0.0001
    candidate.metadata["rerank_score"] = 0.6

    class _FakeReranker:
        def rerank(self, query, hits, *, top_k):
            return [irrelevant, candidate][:top_k]

    monkeypatch.setattr(retrieval, "get_default_reranker", lambda: _FakeReranker())
    backend = _search_backend(text_hits=[candidate])

    hits = retrieval.hybrid_search("quantum battery", top_k=5, backend=backend)

    assert [hit.asset_id for hit in hits] == ["candidate"]
