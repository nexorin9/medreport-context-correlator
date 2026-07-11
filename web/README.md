# MedReport Context Correlator — Web SPA（T14）

T14 控制台 — Vite + React 18 + TypeScript + Ant Design 5 的真实 SPA（非 mock），所有调用都打到本仓库 `src/mcc/api/*` 的 FastAPI 后端。

## 功能页面

* **患者列表（PatientList）** — 自动完成 + 一键选择；每个候选 id 调 `/bundle/{id}/summary` 显示报告数 / token / 时间窗。
* **报告时间轴（ReportTimeline）** — 调 `/bundle/{id}` 渲染 Ant Design Timeline + 全量 Table；点击报告打开 Drawer 查看原始 chunks。
* **自然语言检索（QueryPanel）** — 调 `POST /search`，支持 topk / 强制降级开关 / 快捷 query；命中以列表 + matched_text + matched_chunk_ids 展示。
* **差异点面板（DiffPanel）** — 调 `POST /diff`，渲染 DiffPoint 表 + LLM 摘要 + 关键词兜底摘要；每行有「留痕」按钮触发 `POST /audit/override`。
* **顶部免责声明 + 水印（DisclaimerBanner）** — 永久可见，与后端 `DisclaimerMiddleware` 一致。

## 开发

```bash
cd web
npm install            # 安装 React + Ant Design + Vite
npm run dev            # 起 dev server :5173（自动代理 /search /diff /bundle /audit 到 :8000）
```

Vite dev server 通过 `vite.config.ts` 的 `proxy` 把 `/search /diff /bundle /audit /evidence /health /ready /metrics /docs /openapi.json` 全部转发到 FastAPI（默认 `http://127.0.0.1:8000`）。如需改后端地址，请修改 `vite.config.ts`。

## 构建

```bash
cd web
npm run build          # 产出 dist/
npm run preview        # 启 :5174 预览生产包
```

## 目录结构

```
web/
├── package.json
├── tsconfig.json
├── tsconfig.node.json
├── vite.config.ts
├── index.html
└── src/
    ├── main.tsx
    ├── App.tsx
    ├── styles.css
    ├── api/
    │   └── client.ts            # 6 个端点的类型化 fetch 包装
    └── components/
        ├── DisclaimerBanner.tsx
        ├── PatientList.tsx
        ├── ReportTimeline.tsx
        ├── QueryPanel.tsx
        └── DiffPanel.tsx
```

## 端到端演示路径

1. 启动后端：`uvicorn mcc.api.main:app --host 0.0.0.0 --port 8000`
2. 启动 SPA：`cd web && npm run dev`
3. 浏览器打开 `http://localhost:5173`
4. 在左侧选 `P-0001` → 中间输入「近三年空腹血糖变化趋势」 → 点查询
5. 在差异点面板逐条「留痕」→ 信息科可在 `/audit/{session_id}` 拉链

## 注意

* 后端不可达时 SPA 仍可启动，但所有交互会触发 toasts；建议先确保 `/health` 是 200。
* `ai_summary=true` 水印不可关闭；后端 `DisclaimerMiddleware` + 前端 `DisclaimerBanner` 双闸。
* `node_modules/` 与 `dist/` 已在 `.gitignore` 内（仓库根 `.gitignore` 中 `node_modules/` 一条）。