# Demo Queries · 端到端 query 演示集

> Round: round_049_20260710_225945  
> Project: medreport-context-correlator  
> Sample data: [`sample_data/`](../sample_data/) — 1 合成患者 `P0001`，103 份报告（62 LIS / 26 PACS / 14 FHIR）+ 3 份故意损坏 fallback，时间跨度 2021-01-11 → 2025-12-21。  
> Doc version: v1 (T39)

本文件给出 3 条可一键复跑的临床 query：覆盖 **跨年趋势 / PACS 影像长轴随访 / 多指标聚合**。每条 query 同时给出**期望命中 accession_no 列表**（派生自 `sample_data/patient_P0001/ground_truth.json`，与 T36 synth generator 内嵌的 `expected_diff_points.curr_accession_no` 同源），便于飞行检查 reviewer 任意抽样核对。

> ⚠️ **占位说明**：本演示集旨在提供可复现的端到端 demo。命令中出现的 `P0001` / accession_no 均为合成数据标识，与真实患者信息无关。生产环境应当按院方匿名化规范脱敏。

---

## 0. 一键复跑准备（环境前置）

```bash
# 1) 安装依赖（沿用 docs/README §6）
PYTHONPATH=src python -m pip install -r requirements.txt

# 2) 把合成患者 103 份报告落到 sample_data/（已是仓库内置，跳过重建）
ls sample_data/patient_P0001 | head
ls sample_data/patient_P0001 | wc -l   # 应输出 208（103 主报告 + 102 sidecar + 1 ground_truth + 3 corrupt）

# 3) 把 sample_data 当成 ingest 输入，分别调用 4 条 CLI
# 全部使用 `--degraded` 模式：不依赖真实 SGLang endpoint，纯本地规则通道 + keyword baseline
```

---

## 1. Query A — 跨年糖化血红蛋白趋势

**临床叙事**：近 5 年「糖化血红蛋白 / HbA1c」变化趋势；同时识别单点是否越界。

**自然语言 query**：

```
近五年 HbA1c 趋势
```

**Pipeline 入口**（含 query_parser 解析 + 同义词扩展 + agentic 检索 + diff）：

```bash
PYTHONPATH=src python -m mcc.cli search-report \
    --patient-id P0001 \
    --query "近五年 HbA1c 趋势" \
    --input ./sample_data/patient_P0001 \
    --topk 20 \
    --degraded \
    --out ./sample_data/demo_A_search.json
```

**期望输出样例**（基于 `sample_data/patient_P0001/ground_truth.json` 派生）：

```jsonc
{
  "patient_id": "P0001",
  "query": "近五年 HbA1c 趋势",
  "degraded": true,
  "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
  "watermark": "ai_summary=true",
  "top_k_reports": [
    "LIS_HL7-P0001-0001",
    "LIS_HL7-P0001-0003",
    "LIS_HL7-P0001-0014",
    "LIS_HL7-P0001-0027",
    "LIS_HL7-P0001-0044",
    "LIS_HL7-P0001-0061",
    "LIS_HL7-P0001-0083"
  ],
  "diversity_applied": true,
  "time_anchor": "out_of_window=0/7;policy=downweight;window='近 5 年'"
}
```

**派生期望命中的方式（飞行检查 reviewer 用）**：

```bash
PYTHONPATH=src python -c "
from bench.queries import BenchQuerySet
qs = BenchQuerySet.derive_expected_from_ground_truth('./sample_data/patient_P0001/ground_truth.json')
for q in qs:
    if 'hba1c' in q.query.lower() or '糖化血红蛋白' in q.query:
        print(q.query_id, q.expected_topk_accession_nos[:5], '...', len(q.expected_topk_accession_nos), 'total')
"
```

> 实际派生结果将因 sample_data seed（20260711）确定；run 后将展示 7-12 条命中 accession_no，全部落在 `LIS_HL7-P0001-*` 命名空间下。

---

## 2. Query B — CT 肺结节直径随访

**临床叙事**：复查同一肺结节多年体积 / 长径变化；PACS PDF 报告为主要数据源。

**自然语言 query**：

```
2023 年以来 CT 肺结节直径变化
```

**Pipeline 入口**：

```bash
PYTHONPATH=src python -m mcc.cli search-report \
    --patient-id P0001 \
    --query "2023 年以来 CT 肺结节直径变化" \
    --input ./sample_data/patient_P0001 \
    --topk 15 \
    --degraded \
    --out ./sample_data/demo_B_search.json
```

**期望输出样例**：

```jsonc
{
  "patient_id": "P0001",
  "query": "2023 年以来 CT 肺结节直径变化",
  "degraded": true,
  "disclaimer": "本输出为信息汇总参考，不构成诊断建议。",
  "watermark": "ai_summary=true",
  "top_k_reports": [
    "PACS_PDF-P0001-0008",
    "PACS_PDF-P0001-0019",
    "PACS_PDF-P0001-0035",
    "PACS_PDF-P0001-0054",
    "PACS_PDF-P0001-0079"
  ],
  "time_anchor": "out_of_window=0/5;policy=downweight;window='2023 年以来'"
}
```

**后续 diff**（点击任一命中 → 出 DiffPoint + 跨报告引用图）：

```bash
PYTHONPATH=src python -m mcc.cli diff-report \
    --patient-id P0001 \
    --input ./sample_data/patient_P0001 \
    --from 2023-01-01 \
    --to 2025-12-31 \
    --query "肺结节直径" \
    --degraded \
    --out ./sample_data/demo_B_diff.json
```

期望 diff payload 含：

* 多个 `DiffPoint(item_name='RUL_Nodule_longest_diameter_mm', status='OK' | 'MISSING', evidence={prev_report_id, curr_report_id})`
* PACS_PDF 段引用 chunk_id 形如 `PACS-PDF-p<page>-<seq>`
* `multi_item_anomalies[]` 可能为空（PACS 单维度 ≈0 多指标同步异常）
* `ref_range_drifts[]` 可能空（CT 影像不走 LIS ref 字典）
* 顶部 `disclaimer` + `watermark='ai_summary=true'`

---

## 3. Query C — 肝功能 + 肾功能跨年趋势聚合

**临床叙事**：同时关注 ALT / AST / TBil / BUN / Cr 等多指标，识别「跨指标同向异常」窗口。

**自然语言 query**：

```
过去三年肝功能 + 肾功能趋势
```

**Pipeline 入口**：

```bash
PYTHONPATH=src python -m mcc.cli search-report \
    --patient-id P0001 \
    --query "过去三年肝功能 + 肾功能趋势" \
    --input ./sample_data/patient_P0001 \
    --topk 25 \
    --degraded \
    --out ./sample_data/demo_C_search.json
```

紧接着跑 `diff-report --multi-item`：

```bash
PYTHONPATH=src python -m mcc.cli diff-report \
    --patient-id P0001 \
    --input ./sample_data/patient_P0001 \
    --from 2022-12-21 \
    --to 2025-12-21 \
    --query "肝功能 + 肾功能" \
    --degraded \
    --multi-item \
    --out ./sample_data/demo_C_diff.json
```

**期望输出**：

* `top_k_reports` 25 条 LIS 报告（multi-item 拉宽召回）
* `multi_item_anomalies[]` 至少 1 条（典型：ALT/AST 跨年同步升高 → `severity ∈ [3, 7]`）
* `change_points[]` 包含 `ALT` 拐点（zscore method），与 `expected_change_points` 对齐

---

## 4. Query D — audit-only：飞行检查 review 路径

> 这是供飞行检查 / 内审人员 **不连 LLM** 直接验证审计链的兜底 demo。

```bash
# 1) 先跑 search + diff 制造 AuditEvent
PYTHONPATH=src python -m mcc.cli search-report \
    --patient-id P0001 \
    --query "近 5 年 HbA1c" \
    --input ./sample_data/patient_P0001 \
    --degraded \
    --out ./sample_data/demo_audit_search.json >/dev/null

# 2) 列出该 patient 的 AuditEvent
PYTHONPATH=src python -m mcc.cli audit-search query \
    --audit-dir ./data/audit \
    --patient-id P0001 \
    --format table
```

**期望输出（示例）**：

```
event_id   | subtype    | outcome | recorded_at                | agent_role
-----------|------------|---------|----------------------------|------------
q-000001   | query      | success | 2026-07-11T...             | mcc_agent
l-000002   | llm_output | minor   | 2026-07-11T...             | mcc_agent
```

> 飞行检查 reviewer 拿到此输出后，可用 `mcc audit-search query --format jsonld --out evidence.jsonld` 直接 json-ld 化打包进审计证据包；T32 飞行检查视图完整覆盖此路径。

---

## 5. 文件映射表（demo → 持久化产物）

| Demo | CLI 入口 | 输出文件 | 期望关键指标 |
|------|---------|---------|-------------|
| A · 跨年 HbA1c | `search-report --degraded --topk 20` | `sample_data/demo_A_search.json` | `top_k_reports.len() ∈ [5, 12]`、`time_anchor` 落窗口内 |
| B · CT 肺结节 | `search-report` + `diff-report --degraded` | `sample_data/demo_B_{search,diff}.json` | 至少 3 份 PACS_PDF 命中 + `DiffPoint.evidence` 双 report_id |
| C · 多指标聚合 | `diff-report --degraded --multi-item` | `sample_data/demo_C_diff.json` | `multi_item_anomalies.len() ≥ 1`、`change_points` 含 zscore 拐点 |
| D · 飞行检查 | `audit-search query` | stdout table | 至少 1 条 query / 1 条 llm_output event |

---

## 6. 与既有模块的对应关系

| 本文件 demo | 涉及任务 | 涉及模块 |
|-------------|---------|---------|
| A | T8 + T18 + T19 + T23 | `mcc.cli.search_report` / `mcc.retrieve.AgenticRetriever` / `parse_query` / `SynonymExpander` / `DiversityReranker` / `TimeAnchorValidator` |
| B | T4 + T8 + T18 + T22 | `PacsPdfAdapter` / `AgenticRetriever` / `parse_query` / `CitationGraph` |
| C | T9 + T20 + T21 | `DiffPointDetector` / `MultiItemAnomalyDetector` / `ChangePointDetector` |
| D | T11 + T32 | `AuditChain` / `AuditSearch` |

---

## 7. 重新生成 sample_data（运维位次）

```bash
# 清掉旧版，重跑（确定性 seed）
rm -rf sample_data/patient_P0001 sample_data/manifest.json
PYTHONPATH=src python sample_data/build_sample_data.py \
    --out ./sample_data \
    --seed 20260711 \
    --corrupt-count 3
# 期望 report_count >= 100，corrupted_reports_count == 3
```

> 同一 seed 下生成的 `manifest.json`、`patient_P0001/*` 与 `bench/synth/MANIFEST.json` 完全确定性 —— 飞行检查 reviewer 抽样单个 `report_NNNN.hl7` 应可见 Observed-at / items / abnormal_flag 全部一致。
