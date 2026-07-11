#!/usr/bin/env bash
# scripts/demo.sh — 端到端 demo 脚本
#
# 跑通：bundle → search-report → diff-report → export-evidence
# 截图输出到 docs/screenshots/
# 优先 docker-compose 启停；若无 docker 则 fallback 到本地 venv + uvicorn。
#
# Usage:
#   bash scripts/demo.sh                        # 默认：docker compose up（如有）
#   bash scripts/demo.sh --local                # 强制本地 venv 路径（无需 docker）
#   bash scripts/demo.sh --patient-id P-0001    # 自定义患者 ID
#   bash scripts/demo.sh --skip-screenshots     # 只跑 CLI，不写截图
#
# 输出（位于 ./out/）：
#   bundle.md       — PatientReportBundle markdown
#   bundle.json     — PatientReportBundle JSON（含 token 估算 / 时间断点）
#   search.json     — AgenticRetriever 召回报告清单
#   diff.json       — DiffPipeline 结果（rule + LLM summary）
#   evidence.zip    — 飞检证据包（AuditEvent 链 + DiffPoint + LLM 输出）
#   screenshots/    — 文档截图占位（真实截图由浏览器手动截屏覆盖）

set -euo pipefail

# -------- 参数解析 --------
USE_DOCKER=auto
PATIENT_ID="P-DEMO-001"
SESSION_ID="demo-$(date -u +%Y%m%dT%H%M%SZ)"
SKIP_SCREENSHOTS=0
SKIP_DOCKER=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --local)             USE_DOCKER=off; shift ;;
        --docker)            USE_DOCKER=on;  shift ;;
        --patient-id)        PATIENT_ID="$2"; shift 2 ;;
        --session-id)        SESSION_ID="$2"; shift 2 ;;
        --skip-screenshots)  SKIP_SCREENSHOTS=1; shift ;;
        --skip-docker)       SKIP_DOCKER=1; shift ;;
        -h|--help)
            sed -n '2,25p' "$0"; exit 0 ;;
        *)  echo "ERROR: 未知参数 $1" >&2; exit 2 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="$REPO_ROOT/out"
SCREENSHOT_DIR="$REPO_ROOT/docs/screenshots"
mkdir -p "$OUT_DIR" "$SCREENSHOT_DIR"

# Detect docker
if [[ "$USE_DOCKER" == "auto" ]]; then
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        USE_DOCKER=on
    else
        USE_DOCKER=off
    fi
fi
if [[ "$SKIP_DOCKER" == "1" ]]; then
    USE_DOCKER=off
fi

# Activate venv if present
if [[ -f "$REPO_ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.venv/bin/activate"
fi

# Step 1: 合成 sample_data（若为空）→ 落到 sample_data/P-DEMO-001.jsonl
SAMPLE_JSONL="$REPO_ROOT/sample_data/${PATIENT_ID}.jsonl"
if [[ ! -s "$SAMPLE_JSONL" ]]; then
    echo "[demo] sample_data/$PATIENT_ID.jsonl 不存在 → 合成 30 份 HL7 ORU^R01"
    PYTHONPATH=src python - <<'PY'
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mcc.ingest.schema import Report, ReportItem, TextChunk, RefSnapshot, SourceKind, AbnormalFlag

patient_id = sys.argv[1] if len(sys.argv) > 1 else "P-DEMO-001"
out = Path("sample_data")
out.mkdir(parents=True, exist_ok=True)
path = out / f"{patient_id}.jsonl"

base = datetime(2022, 1, 15, 9, 0, tzinfo=timezone.utc)
items_template = [
    ("HbA1c", "%", 5.7, 6.5),
    ("FPG",   "mmol/L", 4.5, 6.1),
    ("ALT",   "U/L", 7, 40),
    ("AST",   "U/L", 13, 35),
    ("TBil",  "μmol/L", 5, 21),
]

reports = []
for i in range(30):
    obx = base + timedelta(days=i * 60)
    delta = (i - 15) * 0.05  # gentle drift
    items = [
        ReportItem(
            name=name, value=round(mid + delta, 2), unit=unit,
            ref_low=lo, ref_high=hi,
            abnormal_flag=AbnormalFlag.NORMAL if (lo <= mid + delta <= hi) else AbnormalFlag.HIGH,
            code=name,
        )
        for (name, unit, lo, hi) in items_template
        for mid in [(lo + hi) / 2]
    ]
    rep = Report(
        source_kind=SourceKind.LIS_HL7,
        patient_id=patient_id,
        accession_no=f"ACC-2024-{i:04d}",
        observed_at=obx,
        ref_snapshot_at=obx,
        items=items,
        text_chunks=[
            TextChunk(chunk_id=f"HL7::{i}::COMMENT::0", section="COMMENT",
                      text=f"实验室例行检查 #{i}; HbA1c 与 FPG 同期随访。"),
        ],
    )
    reports.append(rep)

with path.open("w", encoding="utf-8") as fp:
    for r in reports:
        fp.write(r.model_dump_json() + "\n")
print(f"[demo] wrote {len(reports)} reports → {path}")
PY
fi

# Step 2: 启动后端（docker 或本地）
API_BASE="http://127.0.0.1:8000"
BACKEND_PID=""

if [[ "$USE_DOCKER" == "on" && -f "$REPO_ROOT/docker-compose.yml" ]]; then
    echo "[demo] docker compose up -d --wait"
    docker compose up -d --wait --wait-timeout 120
    API_BASE="${MCC_API_BASE:-http://127.0.0.1:8080}"
else
    echo "[demo] 启动 uvicorn (本地)"
    PYTHONPATH=src \
    MCC_DISABLE_LIFESPAN_WARMUP=1 \
    MCC_DEGRADED=true \
    nohup python -m uvicorn mcc.api.main:app \
        --host 127.0.0.1 --port 8000 --log-level warning \
        > "$OUT_DIR/uvicorn.log" 2>&1 &
    BACKEND_PID=$!
fi

# 等待 /ready
wait_for_ready() {
    local url="$1"
    local timeout="${2:-60}"
    local i=0
    while [[ $i -lt $timeout ]]; do
        if curl -fsS "$url" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
        i=$((i+1))
    done
    return 1
}

if ! wait_for_ready "$API_BASE/ready" 60; then
    echo "[demo] ERROR: $API_BASE/ready 超时" >&2
    [[ -n "$BACKEND_PID" ]] && kill "$BACKEND_PID" 2>/dev/null || true
    exit 1
fi

cleanup() {
    if [[ "$USE_DOCKER" == "on" && -f "$REPO_ROOT/docker-compose.yml" ]]; then
        docker compose down -v --remove-orphans >/dev/null 2>&1 || true
    fi
    if [[ -n "$BACKEND_PID" ]]; then
        kill "$BACKEND_PID" 2>/dev/null || true
        wait "$BACKEND_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Step 3: bundle — Typer 嵌套命令 → `mcc bundle bundle ...`
echo "[demo] (1/4) bundle"
PYTHONPATH=src python -m mcc.cli bundle bundle \
    --patient-id "$PATIENT_ID" \
    --context-window 131072 \
    --input "$SAMPLE_JSONL" \
    --out "$OUT_DIR"

# Step 4: search-report
echo "[demo] (2/4) search-report"
PYTHONPATH=src python -m mcc.cli search-report search-report \
    --patient-id "$PATIENT_ID" \
    --query "近三年 HbA1c 变化趋势" \
    --input "$SAMPLE_JSONL" \
    --topk 20 \
    --degraded \
    --out "$OUT_DIR/search.json"

# Step 5: diff-report
echo "[demo] (3/4) diff-report"
PYTHONPATH=src python -m mcc.cli diff-report diff-report \
    --patient-id "$PATIENT_ID" \
    --from 2022-01-01 \
    --to 2024-12-31 \
    --query "HbA1c 与 FPG 同向变化" \
    --degraded \
    --input "$SAMPLE_JSONL" \
    --out "$OUT_DIR/diff.json"

# Step 6: export-evidence
echo "[demo] (4/4) export-evidence"
PYTHONPATH=src python -m mcc.cli export-evidence export-evidence \
    --patient-id "$PATIENT_ID" \
    --session-id "$SESSION_ID" \
    --audit-dir "${MCC_AUDIT_DIR:-./data/audit}" \
    --diff-points "$OUT_DIR/diff.json" \
    --out "$OUT_DIR/evidence.zip"

# Step 7: 截图占位（实际截图由浏览器手动截屏覆盖 .placeholder.txt）
if [[ "$SKIP_SCREENSHOTS" == "0" ]]; then
    echo "[demo] screenshots → $SCREENSHOT_DIR"
    for shot in demo_query bundle_timeline diff_panel; do
        if [[ -f "$SCREENSHOT_DIR/${shot}.placeholder.txt" ]]; then
            # placeholder.txt 是真实截图的说明；首次跑通后由用户用浏览器截屏替换为 PNG
            echo "[demo]   - ${shot}: 占位文件存在 → 浏览器截屏后覆盖为 ${shot}.png"
        else
            echo "[demo]   - ${shot}: 占位缺失 → 浏览器截屏后存为 ${shot}.png"
        fi
    done
fi

# Step 8: 体检
echo
echo "[demo] ============== summary =============="
echo "[demo] patient_id       : $PATIENT_ID"
echo "[demo] session_id       : $SESSION_ID"
echo "[demo] bundle           : $OUT_DIR/${PATIENT_ID}.bundle.md"
echo "[demo] search           : $OUT_DIR/search.json"
echo "[demo] diff             : $OUT_DIR/diff.json"
echo "[demo] evidence         : $OUT_DIR/evidence.zip"
echo "[demo] backend          : $API_BASE  ($([[ "$USE_DOCKER" == "on" ]] && echo docker || echo local))"
echo "[demo] ====================================="