# Examples

## `api_client.py`

A minimal HTTP client for a running local server.

```bash
# Terminal 1
mmrag-api

# Terminal 2
python examples/api_client.py
```

The project is upload-first: use the web UI or `/upload/preview` + `/upload/confirm` before running search/answer examples. The `image-to-image` block in the script is commented out — uncomment and supply a real `image_path` to try it.

## Eval case sets

`eval_cases_chapter11_v{1,2}.json` are **archived legacy fixtures** (the project's internal chapter11 baseline), kept only for historical comparison with the chapter11 reports. The default `mmrag eval` does **not** use them — it loads the small generic sample shipped with the package. They use the removed `expected_asset_ids` schema, so the qrels-only v2 evaluator intentionally **rejects them — they cannot be loaded via `--cases`**. Do not use these files as templates; see [`eval_cases_README.md`](eval_cases_README.md) for the current schema and the corpus requirement.

### Audio retrieval validation set

`eval_cases_audio_v1.json` is a 211-query, file-level audio retrieval set.
It covers narration, health, relationship lessons, Chinese music, family
English, and Three Kingdoms recordings. Each qrel uses the document ID derived
from the source filename, so ingest the corresponding media files through
`mmrag parse` before evaluating.

```bash
mmrag eval --cases examples/eval_cases_audio_v1.json \
  --collection audio-eval --principal local-user
```

This is a document-level baseline: it measures whether the correct audio file
is retrieved, not whether the returned timestamp is the correct passage.

`eval_cases_audio_smoke_v1.json` is the fast, stratified smoke set: five
shorter files per category (30 queries total). Use it for routine Docker-backed
verification before running the full corpus.

```bash
mmrag eval --cases examples/eval_cases_audio_smoke_v1.json \
  --collection audio-eval-smoke --principal local-user
```

`eval_cases_audio_sanity_v1.json` is the smallest end-to-end check: one short
file per category (6 queries total). It is suitable when transcription time is
the limiting factor.

```bash
mmrag eval --cases examples/eval_cases_audio_sanity_v1.json \
  --collection audio-eval-sanity --principal local-user
```
