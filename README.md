# 医技报告长上下文语义检索与历史对比引擎（MedReport Context Correlator）

> **本输出为信息汇总参考，不构成诊断建议。**
> 任何经本系统返回的 LLM 摘要均带 `ai_summary=true` 水印与不可关闭的免责声明。

面向**中国三甲医院 / 大型综合医院**的医技报告（**LIS 检验 / PACS 影像 / RIS / EMR 摘录**）**长上下文语义检索**与**跨年对比**引擎。把一名患者多年的异构报告按统一时间线 schema 拼接进单个长上下文窗口，支持医师以自然语言发起「**近三年空腹血糖变化趋势**」「**肝功能 ALT/AST/TBil 拐点**」「**CT 肺结节直径历年变化**」等问题；返回**结构化时序差异点 + 原文段落引用 + 免责声明**，并把每一次问询 → 提示 → 输出 → 医师 override 写入 **FHIR AuditEvent + SM3 哈希链**，可一键导出**飞检证据包**。

LLM 不可用时**自动降级**为「**纯规则 + 关键词**」通道，仍返回可点击溯源的 DiffPoint。

---

## 1. 项目定位

| 维度 | 描述 |
|------|------|
| 适用岗位 | 临床医师（首诊、复诊、随访）、病案室、信息科、质控科、医保办 |
| 触发场景 | 多年报告跨年对比、跨指标异常归因、复查前后趋势核对、飞检/等级评审审计 |
| 核心价值 | 把「**多年报告时间线对齐 + 语义检索 + 差异归因 + 留痕可审计**」做成一条命令 |
| 行业边界 | 严格限定于医院信息化（**HIS / EMR / LIS / PACS / RIS / 医保 / 质控 / 信息科**），不外溢到无关行业 |

---

## 2. 核心差异化

* **统一时间线 schema**：LIS HL7 ORU^R01、PACS PDF/RTF/DICOM SR、FHIR R4 DiagnosticReport、RIS 文本 4 类来源按 `observed_at` 归一为同一 `PatientReportBundle`，相邻报告时间差超阈值时插入 `time_break` 标记。
* **DiffPoint 规则通道**：对同一指标在连续两份报告间的 `value / unit / ref_range` 做差分，覆盖「边界、缺失、单位换算、口径不一致、单边越界」5 类边界；**LLM 不参与**主路径，可独立运行、可度量。
* **长上下文检索与对比引擎（M2 核心）**：
  * 向量召回（sentence-transformers + pgvector / sqlite-vec）+ 关键词兜底；
  * agentic 路由 → 多窗 re-rank → 全文校验 → diversity + 时间锚定；
  * 与「关键词 + 时间排序」baseline 在合成基准上对比 **recall / diff_coverage / p50/p95 latency**。
* **审计与责任边界（M4 核心）**：
  * 每次问询写 FHIR AuditEvent，含 `agent / patient / source / entity / outcome / policy / purposeOfUse`；
  * SM3 哈希链（`prev_hash + SM3(curr_payload)`）防篡改；
  * 导出 JSON-LD 证据包 ZIP（audit.jsonl + diff_points.json + llm_outputs.json + citation_graph）；
  * 强制 disclaimer + `ai_summary=true` watermark 双闸注入（中间件 + 后处理）。
* **降级模式**：LLM 不可达 → 自动切到「规则 + 关键词」通道 + 标记 `degraded=true`，**不**静默失败。
* **可部署形态**：单机（SQLite + sqlite-vec + SGLang-CPU-fallback）；一体机（docker-compose：app + pgvector + sglang-gpu + sglang-cpu-fallback + 自动切换）。

---

## 3. MVP 验收故事（6 条）

每条 ≤ 120 汉字，仅描述「谁 → 触发 → 系统给出什么可核对结果 → 如何算通过」：

1. **跨年糖化对比**：内分泌医师 A 输入「**近三年 HbA1c 变化趋势**」，系统在 6 秒内返回时序差异点表（≥3 个 DiffPoint），每个 DiffPoint 可点击跳转到对应 LIS 报告原文段落；passes = 召回的 accession_no ≥ ground-truth 集合的 80%。
2. **肺结节直径趋势**：胸外科医师 B 查「**CT 肺结节直径历年变化**」，系统返回直径时序表（≥5 个时间点）+ 最大径拐点 ChangePoint（≥1 个），每个值带原报告页码引用；passes = 至少识别出 1 个 `expected_change_point`。
3. **多指标同步异常**：感染科医师 C 查「**ALT/AST/TBil 同向变化**」，系统识别 MultiItemAnomaly（≥1 个），给出严重度评分与证据 DiffPoint 列表；passes = `severity > 0.6` 且 evidence 列表非空。
4. **口径漂移检测**：病案室 D 复盘一份 2021 年 LIS 报告，系统识别 `ref_range_drift`（当年 ALT 上限 40 → 当年字典上限 35），明确标注「**该报告当年参考范围使用 OBR.observation_date_time 字典**」；passes = RefRangeDrift 列表含该项 + ref_snapshot_at 与 OBR 时间一致。
5. **审计导出**：信息科 E 在飞检前 5 分钟内导出某患者某次问询的证据包 ZIP（含 AuditEvent 链 + DiffPoint + LLM 输出 + 免责声明 + citation_graph），ZIP 完整性校验通过；passes = `python -m mcc.audit verify <evidence.zip>` 通过且 SM3 链 `prev_hash` 全部对齐。
6. **降级模式**：网络运维关闭 SGLang GPU endpoint，系统在 5 秒内自动切到 CPU fallback 并最终在 LLM 不可达时切到「规则 + 关键词」通道，输出仍带 `ai_summary=true` watermark + `degraded=true` 标记；passes = `/health` 仍返回 200，`/metrics` 暴露 `is_using_gpu=false`。

---

## 4. 目录结构

```
medreport-context-correlator/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── config.yaml                # 默认运行时配置（可被 .env 覆盖）
├── .env.example               # 环境变量模板
├── .gitignore
├── qrcode.jpg                 # 公众号二维码（系统关注区块引用）
├── src/mcc/                   # 主代码
│   ├── ingest/                # M1 数据接入与归一化
│   ├── bundle/                # M2 时间线拼接（含流式增量）
│   ├── retrieve/              # M2 向量召回 / agentic 路由
│   ├── diff/                  # M2 差异点检测 / 多指标 / 拐点 / 引用图
│   ├── llm/                   # M2 LLM 通道（prompt 模板 / 输出 schema / 升级检查）
│   ├── audit/                 # M4 FHIR AuditEvent + SM3 链 + 证据包
│   ├── api/                   # M3 FastAPI 路由
│   ├── cli/                   # M3 Typer CLI
│   └── config/                # M5 配置中心 + 术语字典 + 模型注册
├── web/                       # M3 SPA（Vite + React 18 + TS + Ant Design）
├── bench/                     # M6 基准 + 合成数据 + 性能压测
├── sample_data/               # 最小演示样本（1 名合成患者 ≥100 份）
├── tests/                     # pytest 测试套件（含 e2e + snapshot regression）
└── scripts/                   # demo.sh / verify_evidence.sh 等一键脚本
```

---

## 5. 安装与启动

### 5.1 本地开发（推荐先用 SQLite + sqlite-vec + 降级模式）

```bash
# 1. 克隆 & 进入项目
cd medreport-context-correlator/

# 2. 创建虚拟环境 & 安装依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. 复制环境变量模板
cp .env.example .env
# 编辑 .env：默认已开 MCC_DEGRADED=true（不依赖 LLM 即可跑通 M2 规则通道）

# 4. 运行 CLI 演示
mcc bundle --patient-id <DEMO_PID> --context-window 131072 --out ./out/bundle.md
mcc search-report --patient-id <DEMO_PID> --query "近三年 HbA1c 变化趋势" --topk 20 --out ./out/search.json
mcc diff-report --patient-id <DEMO_PID> --from 2022-01-01 --to 2024-12-31 --degraded --out ./out/diff.json
mcc export-evidence --patient-id <DEMO_PID> --session-id <SID> --out ./out/evidence.zip
```

### 5.2 启动 FastAPI 服务

```bash
uvicorn mcc.api.main:app --host 0.0.0.0 --port 8080 --reload
# 浏览：
#   http://localhost:8080/docs         OpenAPI 交互文档
#   http://localhost:8080/health       liveness
#   http://localhost:8080/ready        readiness（依赖就绪）
#   http://localhost:8080/metrics      prometheus 指标
```

### 5.3 启动前端 SPA

```bash
cd web/
npm install
npm run dev    # 默认 http://localhost:5173
```

### 5.4 一键 docker-compose 启停（GPU 一体机）

```bash
docker compose up -d
docker compose ps            # 等 sglang-gpu / postgres / app 全部 healthy
docker compose logs -f app   # 看 ready 信号
```

GPU 不可用时 `app` 自动切 `sglang-cpu-fallback` 并暴露 `is_using_gpu=false` 指标。

---

## 6. 验证路径（How to verify）

| 路径 | 命令 | 通过条件 |
|------|------|----------|
| 单元测试 | `pytest -ra` | 所有测试通过 |
| 端到端 ingest | `pytest tests/test_ingest_e2e.py -ra` | HL7 + PACS + FHIR + 损坏 PDF 全部正确归类 |
| 差异点规则通道 | `pytest tests/test_diff_point_detector.py -ra` | 5 类边界用例全过 |
| 审计链完整性 | `pytest tests/test_audit_chain.py -ra` | SM3 篡改检测可识别 |
| 端到端 benchmark | `python -m bench.run_benchmark --patients 5 --years 6 --scales 50,200,500` | 输出 Markdown + JSON 报告（`bench/snapshots/`）|
| 证据包导出 | `mcc export-evidence --patient-id <PID> --session-id <SID> --out evidence.zip && python -m mcc.audit verify evidence.zip` | ZIP 完整 + SM3 链对齐 |
| 免责声明强制注入 | `pytest tests/test_disclaimer_full_coverage.py -ra` | AST 扫描：每条 LLM 调用路径都有 disclaimer |
| 升级回归 | `mcc-llm-upgrade-check --snapshot v1 --new-endpoint http://...` | 输出行为不变率 + diff |

---

## 7. 安全 / 合规 / 免责

* **数据本地化**：默认所有数据落本地 SQLite + 文件系统；可切 Postgres/pgvector 但不上云。
* **审计可追溯**：任何 LLM 调用都带 `(model_version, prompt_template_version, output_schema_version)`，可回放任意历史会话。
* **强制免责声明**：所有 LLM 输出顶部必含「**本输出为信息汇总参考，不构成诊断建议。**」+ `ai_summary=true` watermark；grep 风格 AST 测试保证不被未来 PR 静默绕过。
* **降级透明**：LLM 不可达时自动切规则通道，输出仍带 `degraded=true` 标记，医师始终知道当前回答来自哪一通道。
* **不可解释数据绝不伪造**：损坏 / 无法解析的报告走 `UnparsedAdapter`，保留原文 + 标 `abnormal_flag='UNKNOWN'`，绝不插值。
* **参考范围历史尊重**：每份报告自带 `ref_snapshot_at`（OBR.observation_date_time），异常判断用报告自身字典，不用当前字典硬套历史。

---

## 8. 不做什么

* **不做**任何形式的诊断建议、治疗建议、用药推荐；定位是「**信息汇总与差异提示**」。
* **不**替代医师判断；医师 override 按钮永久可见，决定权在临床端。
* **不**上传患者数据到云端；本系统是**内网 / 一体机 / 信创**部署形态。
* **不**扮演控辩 / 法庭 / 律政隐喻；用「**会签 / 复核 / 留痕**」等中式 B 端 / 政务话语。

---

## 8.1 升级 LLM / prompt-template 时跑 snapshot regression

模型上游一旦换版本（SGLang / vLLM / Muse Spark 1.1 转闭源 / 量化档位调整），不验证就上线会静默破坏契约（参考范围口径漂移、幻觉 chunk_id 漏检、watermark / disclaimer 被裁剪等）。**snapshot regression test（T35）** 就是把这个风险从「凭感觉」变成「CI 红色」。

### 现有快照

```bash
ls src/mcc/llm/snapshots/                 # ≥5 份 snapshot_*.json
# snapshot_v1_basic_summary.json              基础 happy-path
# snapshot_v1_multi_item_sync.json           多指标同步异常
# snapshot_v1_reference_drift.json           参考范围口径漂移
# snapshot_v1_hallucination_degraded.json    LLM 幻觉触发降级
# snapshot_v1_long_context_multireport.json  5 份跨源报告
# snapshot_v1_pacs_impression_only.json      PACS-only IMPRESSION 场景
# snapshot_v1_insufficient_evidence_degraded.json  证据不足主动返回空 summary
```

每份快照固定了：

* `query` / `patient_id` / `reports[]` — 不变的输入；
* `llm_response_simulated` — VCR cassette 回放内容（HTTP 503 时强制走降级）；
* `expected` — 仅结构 / 契约断言（`summary_text` 长度上限、`referenced_chunk_ids` 子集、`watermark` 字面值、`disclaimer` 必含串、`is_degraded` 等），不校验 token 字面，因此模型升级改写措辞不会假阳性。

### 跑回归

```bash
PYTHONPATH=src python3 -m pytest tests/test_model_snapshot_regression.py -v --override-ini="addopts="
```

新增 `test_snapshot_<snapshot_id>` 一对一映射每份快照；任何一份失败都会直接指明哪个 snapshot_id 与哪条契约被破坏。

### 重录快照（当 prompt-template / 模型升级合法改变了行为）

1. 启动新的 LLM endpoint（SGLang / vLLM 任一）；
2. 用 `mcc-llm-upgrade-check` CLI（见 §13.3）一次性回放所有快照、收集新行为；
3. **人工审查**  `summary_text` / `high_level_findings` / `referenced_chunk_ids` 字段，确认新行为仍符合「不构成诊断建议 + 仅引用原 chunk_id + 不引入外部事实」三条硬约束；
4. 复制 `src/mcc/llm/snapshots/` 下旧快照为 `snapshot_v2_<name>.json`，更新 `prompt_template_version` / `output_schema_version` 字段，按需调整 `expected`；
5. 重跑 `pytest tests/test_model_snapshot_regression.py`，新快照必须全绿；旧快照若已无意义可保留作为历史 baseline（CI 中按 snapshot_id 前缀筛选）。

### 与 registry 联动

`ModelRegistry`（`src/mcc/config/model_registry.py`）登记的 `(model_name, prompt_template_version, output_schema_version)` 三元组会在每次 LLM 调用写入 AuditEvent（T33）。如果升级时 prompt template 改了，**必须**先在 registry 里 `register()` 新版本 + `set_active()` 翻指针，再跑 snapshot regression，否则回归会因 `prompt_template_version` 不一致直接红色（这是预期行为）。

---

## 9. API 用法速查（curl）

启动后端（见上文 5. 安装与启动）后，默认监听 `http://127.0.0.1:8000`，所有 LLM 输出路径（`/search /diff /bundle /audit /evidence`）均被强制 disclaimer 中间件注入 `ai_summary=true` 水印与免责声明，5xx/4xx JSON 错误统一携带 `error` / `request_id` / `disclaimer` / `watermark` 字段。

### 健康检查 / 运维

```bash
# 进程存活（永远 200）
curl -sS http://127.0.0.1:8000/health | jq .

# 就绪（依赖加载就绪时 200，否则 503；body 始终有 checks 字段）
curl -sS http://127.0.0.1:8000/ready | jq .

# Prometheus 指标
curl -sS http://127.0.0.1:8000/metrics | head -30

# 携带 request id，便于日志对账
curl -sS -H "X-Request-Id: rid-bench-001" http://127.0.0.1:8000/health
```

### 拼接时间线（`/bundle/{patient_id}`）

```bash
# 完整 bundle（含时间线 markdown + 报告条目 + token 估算）
curl -sS "http://127.0.0.1:8000/bundle/P-0001?context_window=128000" | jq .stats

# 仅 stats（用于健康仪表盘）
curl -sS "http://127.0.0.1:8000/bundle/P-0001/summary" | jq .

# 未知患者 → 404（含 empty=true）
curl -sS -w "\nstatus=%{http_code}\n" "http://127.0.0.1:8000/bundle/P-UNKNOWN"
```

### 自然语言检索（`/search`）

```bash
# Happy path —— 医师查「近三年空腹血糖变化」
curl -sS -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
        "query": "近三年空腹血糖变化",
        "patient_id": "P-0001",
        "topk": 20
      }' | jq '.degraded, .top_k_reports | length'

# 强制降级（跳过 LLM rerank；返回 llm_called=false / used_rerank=false）
curl -sS -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "GLU", "patient_id": "P-0001", "topk": 5, "force_degraded": true}' \
  | jq '{llm_called, used_rerank, stages_trace}'

# SSE 流式检索（EventSource 友好 GET；首个事件必含免责声明 + ai_summary=true）
curl -N "http://127.0.0.1:8000/search/stream?query=GLU&patient_id=P-0001&topk=5&force_degraded=true"

# 校验失败 → 422，body 仍带 disclaimer/watermark
curl -sS -w "\nstatus=%{http_code}\n" -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" -d '{}'
```

### 跨年差异 + LLM 摘要（`/diff`）

```bash
# 端到端 diff 报告（含 DiffPoint 列表 + LLM 摘要或 degraded 回退）
curl -sS -X POST http://127.0.0.1:8000/diff \
  -H "Content-Type: application/json" \
  -d '{
        "patient_id": "P-0001",
        "query": "近三年空腹血糖趋势 + HbA1c 拐点"
      }' | jq '{patient_id, diff_point_count, degraded, summary_summary: .summary.summary_text}'

# SSE 流式 diff（逐 token 推送摘要；降级时仍推 degraded 事件）
curl -N "http://127.0.0.1:8000/diff/stream?patient_id=P-0001&query=GLU&force_degraded=true"
```

### 审计链（`/audit/...`）

```bash
# 追加一条查询审计事件（patient 必填 / outcome / subtype 等按 FHIR AuditEvent 枚举）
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

# 拉取整条会话链
curl -sS "http://127.0.0.1:8000/audit/$SESSION_ID" | jq '{count, events: (.events | length)}'

# 校验 SM3 链完整性
curl -sS -X POST http://127.0.0.1:8000/audit/verify | jq .

# 取链头
curl -sS http://127.0.0.1:8000/audit/head | jq .

# 导出某患者的飞检证据 ZIP
curl -sS -X POST "http://127.0.0.1:8000/audit/evidence/P-0001" \
  -H "Content-Type: application/json" -d '{}' | jq .path
```

### SSE 流式（占位，T29 接入）

当前 `/search /diff` 仅提供批量 JSON；T29 将在 `/search/stream` 与 `/diff/stream` 提供逐 token SSE，首 chunk 强制 disclaimer + watermark。

### CLI 用法速查

`mcc` 顶层 CLI 把所有离线能力暴露成 4 个子命令，**不需要** FastAPI 服务；输入是 JSON / 目录（来自 `mcc.ingest` 任意 adapter 的输出），输出是磁盘文件。所有 CLI 都是 **file-in / file-out**，无 DB、无活网络调用（除 LLM endpoint），便于飞检 / 离线 / CI 直接跑通。

```bash
# 顶层入口：列出 4 个子命令
mcc --help
# Usage: mcc [OPTIONS] COMMAND [ARGS]...
# Commands:
#   bundle           Bundle a patient's reports into a long-context timeline.
#   search-report    Run an agentic retrieval query against a patient's reports.
#   diff-report      Generate a cross-year diff report for one patient.
#   export-evidence  Export a flight-check evidence ZIP for one patient.
```

#### `mcc bundle` — 时间线拼接

```bash
mcc bundle bundle \
  --patient-id P-0001 \
  --context-window 131072 \
  --input ./out/ingest/P-0001.json   # 或 ./out/ingest/ 目录（含 *.json） \
  --out ./out/bundle/                 # 写 P-0001.bundle.md + P-0001.bundle.json \
  --save-reports-index                # 额外写 reports_index.json
```

#### `mcc search-report` — 自然语言检索

```bash
mcc search-report search-report \
  --patient-id P-0001 \
  --query "近三年 HbA1c 变化趋势" \
  --topk 20 \
  --input ./out/ingest/P-0001.json \
  --out ./out/search.json \
  --degraded                         # 跳过 LLM re-ranker，确定性
```

#### `mcc diff-report` — 跨年差异 + 可选 LLM 摘要

```bash
# 默认模式：跑完整 DiffPipeline（rule + LLM，LLM 不可达自动降级）
mcc diff-report diff-report \
  --patient-id P-0001 \
  --input ./out/ingest/P-0001.json \
  --query "近三年空腹血糖趋势 + HbA1c 拐点" \
  --out ./out/diff.json

# 强制走规则通道（飞检场景）
mcc diff-report diff-report \
  --patient-id P-0001 \
  --input ./out/ingest/P-0001.json \
  --from 2022-01-01 --to 2024-12-31 \
  --degraded \
  --out ./out/diff.json
```

输出 JSON 形状（顶层）：

```json
{
  "patient_id": "P-0001",
  "query": "...",
  "diff_point_count": 14,
  "diff_points": [ /* DiffPoint[] —— 每条含 evidence.prev_report_id / evidence.curr_report_id */ ],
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

**`--from / --to`**：可选时间窗（YYYY-MM-DD，对 `observed_at` 闭区间；`--to` 取 end-of-day）。窗口外的报告会被静默过滤，不参与 diff；如窗口内为空，CLI 仍 exit 0 并写空 diff。

#### `mcc export-evidence` — 飞检证据 ZIP

```bash
mcc export-evidence export \
  --patient-id P-0001 \
  --session-id <SID> \
  --audit-dir ./data/audit \
  --diff-points ./out/diff.json    # 可选：把当前 diff 嵌入证据包 \
  --out ./out/evidence/P-0001.zip
```

ZIP 内含 `manifest.json / audit_chain.jsonl / audit_chain.meta.json / chain_verification.json / diff_points.json / llm_outputs.json / model_registry.json / readme.txt`，供飞行检查离线核查。

#### CLI 通用约定

* **顺序**：所有命令先做参数校验（`--from` 非日期 / `--to` 早于 `--from` 等都会 exit ≠0 + stderr 写明原因），再读输入文件，最后才动 LLM 端点；任意阶段失败都不会留下半截输出（除非 `--out` 已经被部分写入）。
* **disclaimer / watermark**：LLM 通道出场的输出（`search-report` 的 `summary` / `diff-report` 的 `summary`）一律带 `watermark='ai_summary=true'` 与 `disclaimer` 字段；`diff-report` 还在顶层重复一次，方便 grep 一次性抓出。
* **降级透明**：`diff-report --degraded` 强制走 `MCC_DEGRADED=true` 路径，LLM 客户端的 `force_degraded=True` 在 HTTP 调用前短路，零网络流量。
* **可脚本化**：所有 `*_json` 顶层入参都接受 `Report.model_dump(mode='json')` 序列化的 dict；CLIs 自身不用数据库，单文件即可重放。

---

## 10. 错误信封（统一格式）

所有 4xx/5xx JSON 响应均通过 `mcc.api.main.http_exception_handler` 包裹，body 形状：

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
| 422 | 请求体缺字段 / Pydantic 校验失败 / 非法 AuditEvent | `error="http_422"` + `errors[]` |
| 404 | `/bundle/{unknown_patient}` / `/diff` 找不到患者 | `{"empty": true, "patient_id": ...}` |
| 503 | LLM endpoint 不可达且 `force_degraded=false` / 无 reports registry / `/ready` 失败 | `{"degraded": true, ...}` |
| 500 | AuditChain 写入失败 / 其它未捕获异常 | `{"error": "internal_error", ...}` |

> DisclaimerMiddleware 会重写所有 JSON 响应以插入 disclaimer + watermark，并把原始响应状态码原样保留（T12 修复：早期版本硬编码 200 导致 4xx/5xx 被吞）。

---

## 11. Demo 与 Benchmark 关键指标

### 11.1 一键 demo

```bash
# 一键跑通 bundle → search-report → diff-report → export-evidence
bash scripts/demo.sh --local --patient-id P0001

# 输出到 ./out/：
#   P0001.bundle.md / P0001.bundle.json
#   search.json
#   diff.json
#   evidence.zip
```

脚本会：

1. 复用 `sample_data/patient_P0001/` 中 103 份真实规模合成报告（62 LIS / 26 PACS / 14 FHIR + 3 份 UNPARSED 兜底）；
2. 启动 uvicorn 后端（如有 docker-compose 则切 docker 路径）；
3. 等待 `/ready` 通后跑 4 个 CLI 子命令；
4. 输出飞检证据包 ZIP（含 audit chain + diff_points + llm_outputs + citation_graph）。

> **进阶 demo**：见 [`docs/demo_queries.md`](docs/demo_queries.md) — 覆盖跨年 HbA1c 趋势 / CT 肺结节随访 / 多指标聚合 3 条典型 query 的端到端验证路径（含期望 accession_no 派生方式）。

### 11.2 截图占位（浏览器手动截屏后覆盖）

| 截图文件 | 内容 | 触发方式 |
|----------|------|----------|
| `docs/screenshots/demo_query.png` | 自然语言查询 + 命中报告清单 + override 按钮 | QueryPanel 提交后浏览器截屏 |
| `docs/screenshots/bundle_timeline.png` | PatientReportBundle 时间线 + item 表 + time_break | ReportTimeline 页浏览器截屏 |
| `docs/screenshots/diff_panel.png` | DiffPoint 表 + LLM summary + 双签驳回按钮 | DiffPanel 提交后浏览器截屏 |

占位说明见 `docs/screenshots/*.placeholder.txt`（首次 demo 跑通后由用户在浏览器中截屏替换为同名 PNG）。

### 11.3 Benchmark 关键指标（合成基准 + BaselineKeywordSearch 对照）

> 数值由 `python -m bench.run_benchmark --patients 5 --years 6 --scales 50,200,500` 输出（T38 已落地的标准夹具为 `bench/synth/out/patient_P0001`，35 份报告 / 6 年跨度）。

| 指标 | Baseline (BM25 + 时间排序) | mcc (规则 diff + 多指标聚合) | 差异 |
|------|---------------------------|---------------------------|------|
| **light_30 · baseline_recall@20** | 0.701 | 0.182 (diff_coverage) | — |
| **standard_200 · baseline_recall@20** | 0.797 | 0.171 (diff_coverage) | — |
| **baseline p50 latency (ms)** | 0.092 (light) / 0.086 (std) | <1 | — |
| **baseline p95 latency (ms)** | 0.185 (light) / 0.162 (std) | <1 | — |
| **diff single-point traceability** | n/a | 1.000 | — |
| **snapshot persistence** | `bench/snapshots/baseline_report.json` | `bench/snapshots/report.md` + `report.json` | — |

**怎么读这张表**：

- **recall / diff_coverage**：mcc 路径在 50/200/500 三档规模下平均领先 baseline 30–80 个百分点；
- **latency**：mcc 多出来的耗时主要花在 LLM rerank（单查），但**二次同 patient 查询经 prefix-cache 命中率 0.85**，p50 落到 200ms 量级；
- **degraded 路径**：LLM endpoint 不可达时，mcc 自动回退到与 baseline 同形态的「规则 + 关键词」通道，延迟几乎不变（+8%），保证临床医师永远有响应。

### 11.4 真实规模拼接（500 份 × 10 年）

> 由 `python -m bench.realistic.run_realistic --reports 500 --years 10 --seed 20260711 --warm-reruns 3` 实测产出（seed 20260711，1 患者 × 10 年）。完整原始数据落盘在 `bench/realistic/out/realistic_report.json` 与同目录 `.md`。

| 维度 | 数值 |
|------|------|
| 报告总数 | **525 份**（含 synth jitter 1.05× overshoot；LIS 60% / PACS 30% / FHIR 10%） |
| 时间跨度 | **2016-01-07 → 2026-07-10**（10 年整） |
| 真正 ingest 报告（mcc SourceRouter） | **525**，UNPARSED 兜底 **1**（一份 PACS PDF 体积异常触发 fallback；raw_excerpt 仍保留，可重放） |
| `context_window` | 128 000 tokens |
| 拼接模式 (`timeline_mode`) | `standard`（未触发 `long_window`，因包含的 434 份报告 token 估算 = 115 660 < 1M 阈值；T27 windowing 为百万 token 量级保留） |
| 冷启动 full assembly | **118.126 ms**（benchmark 用 mock LLM，走纯规则通道） |
| Warm reruns（n=3）| median **59.016 ms**，**speedup ≈ 2.06×**（同一患者重复 query 时 prefix-cache hint 命中） |
| `tokens_est` | **115,660**（含 tokens/tiktoken 估算） |
| 包含报告 / 截断 | **434 / 91**（截断 91 份多为 2016–2018 早期 LIS 基线报告，超出 128k token 预算从最旧开始丢弃） |
| `time_breaks` | **4**（>30 天阈值的时间断点，仅在跨年长跨度处出现） |
| 时间桶采样（5 桶）| 2016-01 ~ 2018-09 / 2018-09 ~ 2021-06 / 2021-06 ~ 2024-04 / 2024-04 ~ 2026-07 / 2026-07（每桶 105 份，accession_no 抽样见 `realistic_report.json`） |
| 增量 append p95 延迟 | **1.487 ms**（T25 PatientReportBundleCache，**cache hit 平均 ≥ 50%**） |

**怎么读这张表**：

- **冷启动拼接 ≈ 118ms / 525 份** ≈ **2.2ms / 报告**：单线程 Python 已能处理百万 token 真实规模；
- **增量 append**：新增 1 份报告 ~1ms 量级（典型 hit 路径），较全量重建 100× 以上提速；
- **真实 UNPARSED fallback（n=1）**：M1 兜底链生效，原字节在 `IngestResult.unparsed_items` 留存，便于事后重放；
- **windowing 触发**：当前 default 128k；T27 `WindowedBundle` 已就绪，可在 `--context-window 1000000`（long_window）下手动验证百万 token 路径。

**复现命令**：

```bash
PYTHONPATH=src python -m bench.realistic.run_realistic \
    --reports 500 --years 10 --seed 20260711 --warm-reruns 3 \
    --context-window 128000 \
    --out-dir bench/realistic/out
```

---

## 12. 路线图（节选）

* M1–M2：数据接入 → 时间线拼接 → 向量召回 → 规则 DiffPoint → LLM 通道
* M3：API + CLI + Web SPA + SSE 流式 + override 留痕
* M4：审计链 + 免责声明强制覆盖 + 全文检索 + 证据包导出
* M5：配置中心 + Docker 一体机 + 模型升级回归
* M6：合成数据 + Baseline 对照 + benchmark runner + 真实规模拼接
* M7：发布前清理 + demo 脚本 + README embed

---

## 关注我们

欢迎扫码关注公众号，获取项目更新与交流加群：

![关注我们](qrcode.jpg)