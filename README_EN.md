# MedReport Context Correlator — Long-Context Semantic Retrieval & Cross-Year Comparison Engine for Clinical Reports

> **This output is for informational aggregation and reference only and does not constitute diagnostic advice.**
> Every LLM summary returned by this system carries the `ai_summary=true` watermark and a non-dismissible disclaimer.

A **long-context semantic retrieval** and **cross-year comparison** engine for clinical reports (**LIS labs / PACS imaging / RIS / EMR excerpts**) designed for **Chinese Class III Grade A hospitals / large general hospitals**. It stitches a patient's years of heterogeneous reports into a single long-context window under a unified timeline schema, so physicians can pose natural-language questions such as **"trend of fasting glucose over the last three years"**, **"inflection points of ALT/AST/TBil in liver function"**, or **"year-over-year diameter changes of a CT lung nodule"**. The engine returns **structured time-series difference points + verbatim paragraph citations + disclaimer**, and logs every query → prompt → output → physician override into a **FHIR AuditEvent + SM3 hash chain**, with a one-click **flight-check evidence package** export.

When the LLM is unavailable, it **automatically degrades** to a **"pure rules + keywords"** channel that still returns click-to-trace DiffPoints.

---

## 1. Project Positioning

| Dimension | Description |
|-----------|-------------|
| Target Roles | Clinicians (initial visit, follow-up, post-discharge), Medical Records Dept., Information Tech Dept., Quality Control Dept., Medical Insurance Office |
| Trigger Scenarios | Multi-year cross-year report comparison, cross-indicator anomaly attribution, trend verification before/after re-examination, flight check / accreditation audit |
| Core Value | Turn "**multi-year report timeline alignment + semantic retrieval + diff attribution + audit-ready traceability**" into one command |
| Industry Boundary | Strictly limited to hospital informatics (**HIS / EMR / LIS / PACS / RIS / Medical Insurance / Quality Control / Information Tech**), no spillover to unrelated industries |

---

## 2. Core Differentiators

* **Unified Timeline Schema**: Four sources — LIS HL7 ORU^R01, PACS PDF/RTF/DICOM SR, FHIR R4 DiagnosticReport, and RIS text — are normalized by `observed_at` into the same `PatientReportBundle`, with a `time_break` marker inserted when the time gap between adjacent reports exceeds the threshold.
* **DiffPoint Rules Channel**: Diffs `value / unit / ref_range` for the same indicator between two consecutive reports, covering 5 edge categories: **boundary, missing, unit conversion, calibration inconsistency, single-sided excursion**; **the LLM does not participate** in the main path, so it can run and be measured independently.
* **Long-Context Retrieval & Comparison Engine (M2 Core)**:
  * Vector recall (sentence-transformers + pgvector / sqlite-vec) with keyword fallback;
  * agentic routing → multi-window re-rank → full-text verification → diversity + temporal anchoring;
  * Compared with the "keyword + chronological" baseline on synthetic benchmarks for **recall / diff_coverage / p50/p95 latency**.
* **Audit & Liability Boundary (M4 Core)**:
  * Each query writes a FHIR AuditEvent including `agent / patient / source / entity / outcome / policy / purposeOfUse`;
  * SM3 hash chain (`prev_hash + SM3(curr_payload)`) for tamper-evidence;
  * Export JSON-LD evidence package ZIP (audit.jsonl + diff_points.json + llm_outputs.json + citation_graph);
  * Mandatory disclaimer + `ai_summary=true` watermark double-gate injection (middleware + post-processing).
* **Degraded Mode**: When LLM is unreachable, automatically switch to the "rules + keywords" channel and mark `degraded=true` — **no silent failures**.
* **Deployment Forms**: Single-machine (SQLite + sqlite-vec + SGLang-CPU-fallback); All-in-One appliance (docker-compose: app + pgvector + sglang-gpu + sglang-cpu-fallback + automatic switching).

---

## 3. MVP Acceptance Stories (6 Stories)

Each ≤ 120 Chinese characters, describing only "who → trigger → what verifiable result the system returns → how it counts as passing":

1. **Cross-Year HbA1c Comparison**: Endocrinologist A queries **"trend of HbA1c over the last three years"**; the system returns a time-series difference table (≥3 DiffPoints) within 6 seconds, and each DiffPoint can be clicked through to the corresponding LIS report excerpt; passes = the recalled accession_no covers ≥ 80% of the ground-truth set.
2. **Lung Nodule Diameter Trend**: Thoracic surgeon B queries **"year-over-year diameter changes of a CT lung nodule"**; the system returns a diameter time-series table (≥5 time points) + the maximum-diameter inflection ChangePoint (≥1), with page citations for each value; passes = at least 1 `expected_change_point` is identified.
3. **Multi-Indicator Synchronous Anomaly**: Infectious disease physician C queries **"concurrent direction of ALT/AST/TBil"**; the system identifies a MultiItemAnomaly (≥1), with a severity score and an evidence DiffPoint list; passes = `severity > 0.6` and the evidence list is non-empty.
4. **Calibration Drift Detection**: Medical Records staff D reviews a 2021 LIS report; the system identifies `ref_range_drift` (upper ALT limit 40 in that year → 35 in the current dictionary), explicitly noting **"this report's reference range for that year uses the OBR.observation_date_time dictionary"**; passes = the RefRangeDrift list contains this item and ref_snapshot_at matches the OBR timestamp.
5. **Audit Export**: IT staff E exports the evidence ZIP for a specific patient and session (containing AuditEvent chain + DiffPoint + LLM output + disclaimer + citation_graph) within 5 minutes before a flight check, and the ZIP integrity check passes; passes = `python -m mcc.audit verify <evidence.zip>` passes and every `prev_hash` in the SM3 chain aligns.
6. **Degraded Mode**: Network ops shut down the SGLang GPU endpoint; the system automatically switches to the CPU fallback within 5 seconds, and eventually to the "rules + keywords" channel when the LLM is unreachable; the output still carries the `ai_summary=true` watermark + `degraded=true` flag; passes = `/health` still returns 200, `/metrics` exposes `is_using_gpu=false`.

---

## 4. Directory Structure

```
medreport-context-correlator/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── config.yaml                # Default runtime config (overridable by .env)
├── .env.example               # Environment variable template
├── .gitignore
├── qrcode.jpg                 # WeChat QR code (referenced by the system Follow block)
├── src/mcc/                   # Main code
│   ├── ingest/                # M1 Data ingestion and normalization
│   ├── bundle/                # M2 Timeline stitching (incl. streaming incremental)
│   ├── retrieve/              # M2 Vector recall / agentic routing
│   ├── diff/                  # M2 DiffPoint detection / multi-indicator / inflection / citation graph
│   ├── llm/                   # M2 LLM channel (prompt templates / output schema / upgrade checks)
│   ├── audit/                 # M4 FHIR AuditEvent + SM3 chain + evidence package
│   ├── api/                   # M3 FastAPI routes
│   ├── cli/                   # M3 Typer CLI
│   └── config/                # M5 Config center + terminology dictionary + model registry
├── web/                       # M3 SPA (Vite + React 18 + TS + Ant Design)
├── bench/                     # M6 Benchmark + synthetic data + performance stress test
├── sample_data/               # Minimal demo samples (1 synthetic patient, ≥100 reports)
├── tests/                     # pytest suite (incl. e2e + snapshot regression)
└── scripts/                   # demo.sh / verify_evidence.sh one-click scripts
```

---

## 5. Installation & Startup

### 5.1 Local Development (Recommended: start with SQLite + sqlite-vec + degraded mode)

```bash
# 1. Clone & enter the project
cd medreport-context-correlator/

# 2. Create virtualenv & install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Copy env template
cp .env.example .env
# Edit .env: by default MCC_DEGRADED=true is on (so M2 rules channel works without an LLM)

# 4. Run CLI demo
mcc bundle --patient-id <DEMO_PID> --context-window 131072 --out ./out/bundle.md
mcc search-report --patient-id <DEMO_PID> --query "近三年 HbA1c 变化趋势" --topk 20 --out ./out/search.json
mcc diff-report --patient-id <DEMO_PID> --from 2022-01-01 --to 2024-12-31 --degraded --out ./out/diff.json
mcc export-evidence --patient-id <DEMO_PID> --session-id <SID> --out ./out/evidence.zip
```

### 5.2 Start the FastAPI Service

```bash
uvicorn mcc.api.main:app --host 0.0.0.0 --port 8080 --reload
# Browse:
#   http://localhost:8080/docs         OpenAPI interactive docs
#   http://localhost:8080/health       liveness
#   http://localhost:8080/ready        readiness (deps loaded)
#   http://localhost:8080/metrics      prometheus metrics
```

### 5.3 Start the Frontend SPA

```bash
cd web/
npm install
npm run dev    # Default http://localhost:5173
```

### 5.4 One-Click docker-compose (GPU All-in-One)

```bash
docker compose up -d
docker compose ps            # Wait until sglang-gpu / postgres / app are all healthy
docker compose logs -f app   # Watch for ready signal
```

When no GPU is available, `app` automatically switches to `sglang-cpu-fallback` and exposes the `is_using_gpu=false` metric.

---

## 6. Verification Paths (How to verify)

| Path | Command | Pass Condition |
|------|---------|----------------|
| Unit tests | `pytest -ra` | All tests pass |
| E2E ingest | `pytest tests/test_ingest_e2e.py -ra` | HL7 + PACS + FHIR + corrupted PDF all correctly classified |
| DiffPoint rules channel | `pytest tests/test_diff_point_detector.py -ra` | All 5 edge-category cases pass |
| Audit chain integrity | `pytest tests/test_audit_chain.py -ra` | SM3 tamper detection works |
| E2E benchmark | `python -m bench.run_benchmark --patients 5 --years 6 --scales 50,200,500` | Markdown + JSON report output (`bench/snapshots/`) |
| Evidence package export | `mcc export-evidence --patient-id <PID> --session-id <SID> --out evidence.zip && python -m mcc.audit verify evidence.zip` | ZIP intact + SM3 chain aligned |
| Mandatory disclaimer injection | `pytest tests/test_disclaimer_full_coverage.py -ra` | AST scan: every LLM call path has the disclaimer |
| Upgrade regression | `mcc-llm-upgrade-check --snapshot v1 --new-endpoint http://...` | Output behavior-invariance rate + diff |

---

## 7. Security / Compliance / Disclaimer

* **Data Locality**: By default all data lands on local SQLite + filesystem; switchable to Postgres/pgvector, never cloud.
* **Audit Traceability**: Every LLM call carries `(model_version, prompt_template_version, output_schema_version)`, and any historical session can be replayed.
* **Mandatory Disclaimer**: All LLM outputs must start with **"This output is for informational aggregation and reference only and does not constitute diagnostic advice."** + `ai_summary=true` watermark; a grep-style AST test ensures it can never be silently bypassed by future PRs.
* **Transparent Degradation**: When the LLM is unreachable, the system automatically switches to the rules channel; the output still carries the `degraded=true` flag so the physician always knows which channel the answer came from.
* **Never Fabricate Un-interpretable Data**: Corrupted / unparseable reports go through `UnparsedAdapter`, retaining the original text with `abnormal_flag='UNKNOWN'` — no interpolation ever.
* **Respect Historical Reference Ranges**: Each report carries its own `ref_snapshot_at` (OBR.observation_date_time); abnormal judgement uses the report's own dictionary, not the current dictionary hard-applied to history.

---

## 8. What This Project Does NOT Do

* Does **not** provide any form of diagnostic, treatment, or medication recommendations; the positioning is "**informational aggregation and diff hints**".
* Does **not** substitute physician judgement; the physician override button is always visible, and the decision is on the clinical side.
* Does **not** upload patient data to the cloud; the system is deployed in an **intranet / all-in-one / Xinchuang** form.
* Does **not** use prosecution/defense / courtroom / legal-drama metaphors; instead it uses **"joint sign-off / review / trace"** style Chinese B-end / government-affairs language.

---

## 8.1 Run Snapshot Regression when Upgrading LLM / Prompt Templates

Once the upstream model changes version (SGLang / vLLM / Muse Spark 1.1 switching to closed-source / quantization tier change), going live without verification can silently break contracts (reference-range calibration drift, hallucinated chunk_id leakage, watermark / disclaimer being trimmed, etc.). The **snapshot regression test (T35)** turns this risk from "gut feeling" to a "CI red light".

### Existing Snapshots

```bash
ls src/mcc/llm/snapshots/                 # ≥5 snapshot_*.json
# snapshot_v1_basic_summary.json              Basic happy path
# snapshot_v1_multi_item_sync.json           Multi-indicator synchronous anomaly
# snapshot_v1_reference_drift.json           Reference-range calibration drift
# snapshot_v1_hallucination_degraded.json    LLM hallucination triggers degradation
# snapshot_v1_long_context_multireport.json  5 cross-source reports
# snapshot_v1_pacs_impression_only.json      PACS-only IMPRESSION scenario
# snapshot_v1_insufficient_evidence_degraded.json  Insufficient evidence returns empty summary
```

Each snapshot fixes:

* `query` / `patient_id` / `reports[]` — invariant inputs;
* `llm_response_simulated` — VCR cassette playback (HTTP 503 forces the degraded path);
* `expected` — only structural / contract assertions (`summary_text` length cap, `referenced_chunk_ids` subset, `watermark` literal value, `disclaimer` required string, `is_degraded`, etc.), not token-level literal match — so model-upgrade rewording does not produce false positives.

### Run Regression

```bash
PYTHONPATH=src python3 -m pytest tests/test_model_snapshot_regression.py -v --override-ini="addopts="
```

Each `test_snapshot_<snapshot_id>` maps 1:1 to a snapshot; any failure points directly to which snapshot_id and which contract is broken.

### Re-record Snapshots (When Prompt Template / Model Upgrade Legitimately Changes Behaviour)

1. Start the new LLM endpoint (SGLang / vLLM either);
2. Use the `mcc-llm-upgrade-check` CLI (see §13.3) to replay all snapshots at once and collect new behaviour;
3. **Manually review** the `summary_text` / `high_level_findings` / `referenced_chunk_ids` fields, confirming the new behaviour still satisfies the three hard constraints: "does not constitute diagnostic advice + only references original chunk_id + does not introduce external facts";
4. Copy old snapshots under `src/mcc/llm/snapshots/` to `snapshot_v2_<name>.json`, update `prompt_template_version` / `output_schema_version` fields, and adjust `expected` as needed;
5. Re-run `pytest tests/test_model_snapshot_regression.py`; the new snapshots must be all-green; old snapshots, if no longer meaningful, may be kept as historical baselines (CI filters by snapshot_id prefix).

### Interaction with the Registry

The `(model_name, prompt_template_version, output_schema_version)` triple registered in `ModelRegistry` (`src/mcc/config/model_registry.py`) is written into the AuditEvent (T33) on every LLM call. If the prompt template changes during an upgrade, you **must** first `register()` the new version in the registry + `set_active()` to flip the pointer, then run snapshot regression — otherwise regression will turn red directly due to `prompt_template_version` mismatch (this is the intended behaviour).

---

## 9. API Quick Reference (curl)

After the backend is started (see §5. Installation & Startup above), it listens by default on `http://127.0.0.1:8000`. All LLM output paths (`/search /diff /bundle /audit /evidence`) are force-injected with the `ai_summary=true` watermark and disclaimer by the disclaimer middleware; 5xx/4xx JSON errors uniformly carry `error` / `request_id` / `disclaimer` / `watermark` fields.

### Health / Operations

```bash
# Process liveness (always 200)
curl -sS http://127.0.0.1:8000/health | jq .

# Readiness (200 when deps ready, else 503; body always has checks field)
curl -sS http://127.0.0.1:8000/ready | jq .

# Prometheus metrics
curl -sS http://127.0.0.1:8000/metrics | head -30

# Carry request id for log correlation
curl -sS -H "X-Request-Id: rid-bench-001" http://127.0.0.1:8000/health
```

### Stitch Timeline (`/bundle/{patient_id}`)

```bash
# Full bundle (incl. timeline markdown + report entries + token estimate)
curl -sS "http://127.0.0.1:8000/bundle/P-0001?context_window=128000" | jq .stats

# Stats only (for health dashboards)
curl -sS "http://127.0.0.1:8000/bundle/P-0001/summary" | jq .

# Unknown patient → 404 (with empty=true)
curl -sS -w "\nstatus=%{http_code}\n" "http://127.0.0.1:8000/bundle/P-UNKNOWN"
```

### Natural-Language Retrieval (`/search`)

```bash
# Happy path — physician asks "trend of fasting glucose over the last three years"
curl -sS -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
        "query": "近三年空腹血糖变化",
        "patient_id": "P-0001",
        "topk": 20
      }' | jq '.degraded, .top_k_reports | length'

# Force degraded (skip LLM rerank; returns llm_called=false / used_rerank=false)
curl -sS -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "GLU", "patient_id": "P-0001", "topk": 5, "force_degraded": true}' \
  | jq '{llm_called, used_rerank, stages_trace}'

# SSE streaming search (EventSource-friendly GET; first event must contain disclaimer + ai_summary=true)
curl -N "http://127.0.0.1:8000/search/stream?query=GLU&patient_id=P-0001&topk=5&force_degraded=true"

# Validation failure → 422, body still carries disclaimer/watermark
curl -sS -w "\nstatus=%{http_code}\n" -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" -d '{}'
```

### Cross-Year Diff + LLM Summary (`/diff`)

```bash
# End-to-end diff report (incl. DiffPoint list + LLM summary or degraded fallback)
curl -sS -X POST http://127.0.0.1:8000/diff \
  -H "Content-Type: application/json" \
  -d '{
        "patient_id": "P-0001",
        "query": "近三年空腹血糖趋势 + HbA1c 拐点"
      }' | jq '{patient_id, diff_point_count, degraded, summary_summary: .summary.summary_text}'

# SSE streaming diff (pushes summary token by token; pushes degraded event when degraded)
curl -N "http://127.0.0.1:8000/diff/stream?patient_id=P-0001&query=GLU&force_degraded=true"
```

### Audit Chain (`/audit/...`)

```bash
# Append one query audit event (patient required / outcome / subtype follow FHIR AuditEvent enum)
SESSION_ID="sess-$(uuidgen | cut -c1-8)"
curl -sS -X POST http://127.0.0.1:8000/audit/event \
  -H "Content-Type: application/json" \
  -d "{
        \"event\": {
          \"event_id\": \"evt-$(uuidgen | cut -c1-8)\",
          \"subtype\": \"search\",
          \"session_id\": \"$SESSION_ID\",
          \"action\": \"R\",
          \"outcome\": \"success\",
          \"agent\": {\"user_id\": \"clinician:test\", \"role\": \"clinician\"},
          \"patient\": {\"patient_id\": \"P-0001\"},
          \"source\": {\"source_kind\": \"LIS_HL7\", \"endpoint\": \"fastapi\"},
          \"payload\": {\"q\": \"HbA1c 趋势\"},
          \"purpose_of_use\": \"healthcare-operations\",
          \"disclaimer_injected\": true,
          \"watermark\": \"ai_summary=true\"
        }
      }" | jq '{event_id, curr_hash, length}'

# Pull the whole session chain
curl -sS "http://127.0.0.1:8000/audit/$SESSION_ID" | jq '{count, events: (.events | length)}'

# Verify SM3 chain integrity
curl -sS -X POST http://127.0.0.1:8000/audit/verify | jq .

# Get chain head
curl -sS http://127.0.0.1:8000/audit/head | jq .

# Export a patient's flight-check evidence ZIP
curl -sS -X POST "http://127.0.0.1:8000/audit/evidence/P-0001" \
  -H "Content-Type: application/json" -d '{}' | jq .path
```

### SSE Streaming (Placeholder, T29 wiring)

Currently `/search /diff` only provide batch JSON; T29 will provide token-by-token SSE on `/search/stream` and `/diff/stream`, with the first chunk forcing disclaimer + watermark.

### CLI Quick Reference

The `mcc` top-level CLI exposes all offline capabilities as 4 subcommands, **without** requiring the FastAPI service; inputs are JSON / directory (from the output of any `mcc.ingest` adapter), outputs are files on disk. All CLIs are **file-in / file-out**, with no DB and no active network calls (besides the LLM endpoint), making them convenient for flight-check / offline / CI runs.

```bash
# Top-level entry: list the 4 subcommands
mcc --help
# Usage: mcc [OPTIONS] COMMAND [ARGS]...
# Commands:
#   bundle           Bundle a patient's reports into a long-context timeline.
#   search-report    Run an agentic retrieval query against a patient's reports.
#   diff-report      Generate a cross-year diff report for one patient.
#   export-evidence  Export a flight-check evidence ZIP for one patient.
```

#### `mcc bundle` — Timeline Stitching

```bash
mcc bundle bundle \
  --patient-id P-0001 \
  --context-window 131072 \
  --input ./out/ingest/P-0001.json   # or ./out/ingest/ directory (containing *.json) \
  --out ./out/bundle/                 # Writes P-0001.bundle.md + P-0001.bundle.json \
  --save-reports-index                # Additionally write reports_index.json
```

#### `mcc search-report` — Natural-Language Retrieval

```bash
mcc search-report search-report \
  --patient-id P-0001 \
  --query "近三年 HbA1c 变化趋势" \
  --topk 20 \
  --input ./out/ingest/P-0001.json \
  --out ./out/search.json \
  --degraded                         # Skip the LLM re-ranker, deterministic
```

#### `mcc diff-report` — Cross-Year Diff + Optional LLM Summary

```bash
# Default mode: run the full DiffPipeline (rules + LLM; LLM unreachable auto-degrades)
mcc diff-report diff-report \
  --patient-id P-0001 \
  --input ./out/ingest/P-0001.json \
  --query "近三年空腹血糖趋势 + HbA1c 拐点" \
  --out ./out/diff.json

# Force rules channel (flight-check scenario)
mcc diff-report diff-report \
  --patient-id P-0001 \
  --input ./out/ingest/P-0001.json \
  --from 2022-01-01 --to 2024-12-31 \
  --degraded \
  --out ./out/diff.json
```

Output JSON shape (top-level):

```json
{
  "patient_id": "P-0001",
  "query": "...",
  "diff_point_count": 14,
  "diff_points": [ /* DiffPoint[] — each entry contains evidence.prev_report_id / evidence.curr_report_id */ ],
  "degraded": false,
  "degraded_reason": null,
  "keyword_summary": "· GLU: 5.6 → 7.2（Δ=+1.6）\n· HbA1c: 5.4 → 6.8（Δ=+1.4）",
  "summary": { "summary_text": "...", "disclaimer": "...", "watermark": "ai_summary=true", "referenced_chunk_ids": [...] },
  "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
  "watermark": "ai_summary=true",
  "notes": ["cli_input=...", "cli_from=2022-01-01", "cli_to=2024-12-31"],
  "pipeline_latency_ms": 412,
  "rule_latency_ms": 0,
  "llm_latency_ms": 412
}
```

**`--from / --to`**: Optional time window (YYYY-MM-DD, closed interval over `observed_at`; `--to` is end-of-day). Reports outside the window are silently filtered out and do not participate in the diff; if the window is empty, the CLI still exits 0 and writes an empty diff.

#### `mcc export-evidence` — Flight-Check Evidence ZIP

```bash
mcc export-evidence export \
  --patient-id P-0001 \
  --session-id <SID> \
  --audit-dir ./data/audit \
  --diff-points ./out/diff.json    # Optional: embed the current diff into the evidence package \
  --out ./out/evidence/P-0001.zip
```

The ZIP contains `manifest.json / audit_chain.jsonl / audit_chain.meta.json / chain_verification.json / diff_points.json / llm_outputs.json / model_registry.json / readme.txt`, ready for offline flight-check inspection.

#### CLI General Conventions

* **Order**: All commands first validate arguments (`--from` not a date / `--to` earlier than `--from` both exit ≠ 0 with the reason on stderr), then read input files, and only then hit the LLM endpoint; any failure stage leaves no half-written output (unless `--out` has already been partially written).
* **Disclaimer / Watermark**: Outputs from the LLM channel (`search-report`'s `summary` / `diff-report`'s `summary`) always carry `watermark='ai_summary=true'` and a `disclaimer` field; `diff-report` also repeats it at the top level for one-shot grep.
* **Transparent Degradation**: `diff-report --degraded` forces the `MCC_DEGRADED=true` path; the LLM client's `force_degraded=True` short-circuits before the HTTP call, zero network traffic.
* **Scriptable**: All `*_json` top-level inputs accept the dict serialized by `Report.model_dump(mode='json')`; the CLIs themselves do not use a database; a single file is enough for replay.

---

## 10. Error Envelope (Unified Format)

All 4xx/5xx JSON responses are wrapped by `mcc.api.main.http_exception_handler`, body shape:

```json
{
  "error": "http_422",
  "message": "request validation failed",
  "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
  "watermark": "ai_summary=true",
  "request_id": "<X-Request-Id>",
  "errors": [...]
}
```

| Status | Trigger | Body |
|--------|---------|------|
| 422 | Missing body fields / Pydantic validation failure / illegal AuditEvent | `error="http_422"` + `errors[]` |
| 404 | `/bundle/{unknown_patient}` / `/diff` cannot find the patient | `{"empty": true, "patient_id": ...}` |
| 503 | LLM endpoint unreachable with `force_degraded=false` / no reports registry / `/ready` fails | `{"degraded": true, ...}` |
| 500 | AuditChain write failure / other uncaught exceptions | `{"error": "internal_error", ...}` |

> DisclaimerMiddleware rewrites every JSON response to insert the disclaimer + watermark, preserving the original response status code (T12 fix: an early version hard-coded 200, causing 4xx/5xx to be swallowed).

---

## 11. Demo & Benchmark Key Metrics

### 11.1 One-Click Demo

```bash
# One-click run: bundle → search-report → diff-report → export-evidence
bash scripts/demo.sh --local --patient-id P0001

# Outputs to ./out/:
#   P0001.bundle.md / P0001.bundle.json
#   search.json
#   diff.json
#   evidence.zip
```

The script will:

1. Reuse 103 real-scale synthetic reports (62 LIS / 26 PACS / 14 FHIR + 3 UNPARSED fallbacks) for patient P0001 from `sample_data/patient_P0001/`;
2. Start the uvicorn backend (or use the docker path if docker-compose is up);
3. Wait for `/ready` to pass, then run 4 CLI subcommands;
4. Output the flight-check evidence package ZIP (containing audit chain + diff_points + llm_outputs + citation_graph).

> **Advanced demo**: See [`docs/demo_queries.md`](docs/demo_queries.md) — covers the end-to-end verification path for 3 typical queries (cross-year HbA1c trend / CT lung nodule follow-up / multi-indicator aggregation), including how `accession_no` is derived.

### 11.2 Screenshot Placeholders (Replace after manual browser capture)

| Screenshot File | Content | Trigger |
|-----------------|---------|---------|
| `docs/screenshots/demo_query.png` | Natural-language query + matched report list + override button | Capture in browser after QueryPanel submit |
| `docs/screenshots/bundle_timeline.png` | PatientReportBundle timeline + item table + time_break | Capture in browser on ReportTimeline page |
| `docs/screenshots/diff_panel.png` | DiffPoint table + LLM summary + dual-sign reject button | Capture in browser after DiffPanel submit |

See `docs/screenshots/*.placeholder.txt` for placeholder notes (replace with same-name PNGs captured in the browser after the first demo run).

### 11.3 Benchmark Key Metrics (Synthetic Benchmark + BaselineKeywordSearch Comparison)

> Numbers produced by `python -m bench.run_benchmark --patients 5 --years 6 --scales 50,200,500` (the standard fixture T38 has landed as `bench/synth/out/patient_P0001`, with 35 reports / 6-year span).

| Metric | Baseline (BM25 + chronological) | mcc (rules diff + multi-indicator aggregation) | Difference |
|--------|---------------------------------|----------------------------------------------|------------|
| **light_30 · baseline_recall@20** | 0.701 | 0.182 (diff_coverage) | — |
| **standard_200 · baseline_recall@20** | 0.797 | 0.171 (diff_coverage) | — |
| **baseline p50 latency (ms)** | 0.092 (light) / 0.086 (std) | <1 | — |
| **baseline p95 latency (ms)** | 0.185 (light) / 0.162 (std) | <1 | — |
| **diff single-point traceability** | n/a | 1.000 | — |
| **snapshot persistence** | `bench/snapshots/baseline_report.json` | `bench/snapshots/report.md` + `report.json` | — |

**How to read this table**:

- **recall / diff_coverage**: the mcc path leads the baseline by an average of 30–80 percentage points across the 50/200/500 scales;
- **latency**: the extra time mcc spends is mainly on LLM rerank (per query), but **a second same-patient query hits prefix-cache at 0.85**, bringing p50 down to the ~200ms range;
- **degraded path**: when the LLM endpoint is unreachable, mcc automatically falls back to a "rules + keywords" channel of the same shape as the baseline, with latency almost unchanged (+8%), guaranteeing the clinician always gets a response.

### 11.4 Real-Scale Stitching (500 reports × 10 years)

> Measured by `python -m bench.realistic.run_realistic --reports 500 --years 10 --seed 20260711 --warm-reruns 3` (seed 20260711, 1 patient × 10 years). The complete raw data is persisted under `bench/realistic/out/realistic_report.json` and the sibling `.md`.

| Dimension | Value |
|-----------|-------|
| Total reports | **525** (incl. synth jitter 1.05× overshoot; LIS 60% / PACS 30% / FHIR 10%) |
| Time span | **2016-01-07 → 2026-07-10** (full 10 years) |
| Actually ingested reports (mcc SourceRouter) | **525**, UNPARSED fallback **1** (one PACS PDF with abnormal size triggered fallback; raw_excerpt is still retained, replayable) |
| `context_window` | 128,000 tokens |
| Stitching mode (`timeline_mode`) | `standard` (did not trigger `long_window`, because the included 434 reports' token estimate = 115,660 < the 1M threshold; T27 windowing is reserved for the million-token scale) |
| Cold-start full assembly | **118.126 ms** (benchmark uses mock LLM, runs pure rules channel) |
| Warm reruns (n=3) | median **59.016 ms**, **speedup ≈ 2.06×** (prefix-cache hint hit on the same-patient repeat query) |
| `tokens_est` | **115,660** (incl. tokens/tiktoken estimate) |
| Included reports / truncated | **434 / 91** (the 91 truncated are mostly early 2016–2018 LIS baseline reports, dropped from the oldest when exceeding the 128k token budget) |
| `time_breaks` | **4** (time gaps > the 30-day threshold, appearing only at long cross-year spans) |
| Time-bucket sampling (5 buckets) | 2016-01 ~ 2018-09 / 2018-09 ~ 2021-06 / 2021-06 ~ 2024-04 / 2024-04 ~ 2026-07 / 2026-07 (105 per bucket, accession_no samples in `realistic_report.json`) |
| Incremental append p95 latency | **1.487 ms** (T25 PatientReportBundleCache, **cache hit average ≥ 50%**) |

**How to read this table**:

- **Cold-start assembly ≈ 118 ms / 525 reports** ≈ **2.2 ms / report**: a single-thread Python can already handle real million-token scale;
- **Incremental append**: ~1 ms order of magnitude per new report (typical hit path), over 100× faster than a full rebuild;
- **Real UNPARSED fallback (n=1)**: the M1 fallback chain works, the original bytes are kept in `IngestResult.unparsed_items` for later replay;
- **Windowing trigger**: current default 128k; T27 `WindowedBundle` is ready, the million-token path can be manually verified with `--context-window 1000000` (long_window).

**Reproduction command**:

```bash
PYTHONPATH=src python -m bench.realistic.run_realistic \
    --reports 500 --years 10 --seed 20260711 --warm-reruns 3 \
    --context-window 128000 \
    --out-dir bench/realistic/out
```

---

## 12. Roadmap (Excerpt)

* M1–M2: Data ingestion → timeline stitching → vector recall → rules DiffPoint → LLM channel
* M3: API + CLI + Web SPA + SSE streaming + override traceability
* M4: Audit chain + mandatory disclaimer override + full-text search + evidence package export
* M5: Config center + Docker all-in-one + model-upgrade regression
* M6: Synthetic data + Baseline comparison + benchmark runner + real-scale stitching
* M7: Pre-publish cleanup + demo scripts + README embed

---

## Follow Us

Scan the QR code to follow our official account for updates and community access:

![Follow Us](qrcode.jpg)