/**
 * Tiny API client for the MedReport Context Correlator SPA.
 *
 * Why hand-rolled instead of axios/fetch wrappers?
 *
 * - The SPA has only 6 endpoints we care about; we keep the surface
 *   explicit so types stay co-located with the call site.
 * - The Vite dev server proxies /search, /diff, /bundle, /audit,
 *   /evidence, /health, /ready, /metrics, /docs, /openapi.json to the
 *   Python backend on :8000 (see vite.config.ts). In production the
 *   same paths are expected to be reverse-proxied by the deployment
 *   layer (nginx / traefik).
 *
 * Each function returns a typed payload; failures bubble up as
 * ``ApiError`` so views can render uniform error messages.
 */

const DEFAULT_TIMEOUT_MS = 30_000;

export class ApiError extends Error {
  readonly status: number;
  readonly body: unknown;

  constructor(message: string, status: number, body: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}

async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = opts;
  const url = path.startsWith("http") ? path : path;
  const init: RequestInit = {
    method,
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    signal,
  };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
  }

  // Combine the caller's AbortSignal with a timeout signal so a hung
  // backend doesn't freeze the UI.
  const timeoutCtl = new AbortController();
  const timer = window.setTimeout(() => timeoutCtl.abort(), timeoutMs);
  const composite = mergeSignals([signal, timeoutCtl.signal]);
  if (composite) {
    init.signal = composite;
  }

  let resp: Response;
  try {
    resp = await fetch(url, init);
  } catch (err) {
    window.clearTimeout(timer);
    throw new ApiError(
      `Network error: ${(err as Error).message ?? String(err)}`,
      0,
      null,
    );
  }
  window.clearTimeout(timer);

  const text = await resp.text();
  let parsed: unknown = text;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    /* leave as text */
  }

  if (!resp.ok) {
    const detail =
      typeof parsed === "object" && parsed !== null && "detail" in parsed
        ? (parsed as { detail: unknown }).detail
        : parsed;
    throw new ApiError(
      `HTTP ${resp.status} on ${path}`,
      resp.status,
      detail ?? text,
    );
  }
  return parsed as T;
}

function mergeSignals(signals: Array<AbortSignal | undefined>): AbortSignal | undefined {
  const present = signals.filter((s): s is AbortSignal => !!s);
  if (present.length === 0) return undefined;
  if (present.length === 1) return present[0];
  const ctl = new AbortController();
  for (const s of present) {
    if (s.aborted) {
      ctl.abort();
      break;
    }
    s.addEventListener("abort", () => ctl.abort(), { once: true });
  }
  return ctl.signal;
}

// ---------------------------------------------------------------------------
// Endpoint contracts
// ---------------------------------------------------------------------------

export interface BundleStats {
  reports_count: number;
  tokens_est: number;
  time_range?: { start?: string; end?: string };
  truncated_reports?: string[];
  unparsed_count?: number;
  timeline_mode?: string;
  tokenizer?: string;
}

export interface BundleReportItem {
  name: string;
  value?: string | number | null;
  unit?: string | null;
  ref_low?: number | null;
  ref_high?: number | null;
  abnormal_flag?: string | null;
}

export interface BundleReport {
  report_id: string;
  accession_no?: string | null;
  source_kind: string;
  observed_at: string;
  type?: string | null;
  patient_id?: string | null;
  items: BundleReportItem[];
  text_chunks?: { chunk_id: string; section?: string; text: string }[];
  ref_snapshot_at?: string | null;
}

export interface BundlePayload {
  patient_id: string;
  bundle_id: string;
  context_window: number;
  reports: BundleReport[];
  stats: BundleStats;
  timeline_markdown?: string;
  empty?: boolean;
}

export interface BundleSummary {
  patient_id: string;
  stats: BundleStats;
}

export interface SearchTopHit {
  accession_no?: string;
  report_id?: string;
  source_kind?: string;
  observed_at?: string;
  score?: number;
  matched_chunk_ids?: string[];
  matched_text?: string;
}

export interface SearchResult {
  query: string;
  patient_id: string;
  top_k_reports: SearchTopHit[];
  raw_hits?: unknown[];
  degraded: boolean;
  degraded_reason?: string | null;
  warnings: string[];
  llm_called: boolean;
  hallucination_discarded: number;
  used_rerank: boolean;
  stages_trace?: string[];
}

export interface DiffPoint {
  item_name: string;
  prev_value?: number | string | null;
  curr_value?: number | string | null;
  prev_ref?: { low?: number | null; high?: number | null };
  curr_ref?: { low?: number | null; high?: number | null };
  delta?: number | string | null;
  abnormal_flag_change?: string | null;
  is_abnormal_now?: boolean;
  evidence?: Record<string, string>;
}

export interface DiffSummary {
  summary_text: string;
  referenced_chunk_ids: string[];
  high_level_findings?: unknown[];
  warnings?: string[];
  disclaimer?: string | null;
  watermark?: string | null;
  is_degraded: boolean;
  degraded_reason?: string | null;
  prompt_template_version?: string | null;
  output_schema_version?: string | null;
  model?: string | null;
  latency_ms?: number;
}

export interface DiffResponse {
  patient_id: string;
  query?: string | null;
  diff_points: DiffPoint[];
  summary: DiffSummary;
  keyword_summary?: string | null;
  diff_point_count: number;
  degraded: boolean;
  pipeline_latency_ms: number;
}

export interface HealthStatus {
  status: string;
  [k: string]: unknown;
}

export interface ReadyStatus extends HealthStatus {
  ready?: boolean;
  checks?: Record<string, { ok: boolean; detail?: string }>;
}

// ---------------------------------------------------------------------------
// T32 — audit search types
// ---------------------------------------------------------------------------

export interface AuditSearchEvent {
  event_id: string;
  session_id?: string | null;
  batch_id?: string | null;
  subtype: string;
  action: string;
  outcome?: string;
  recorded_at?: string;
  patient?: { patient_id: string; encounter_id?: string | null } | null;
  agent?: Record<string, unknown>;
  source?: Record<string, unknown>;
  entities?: Array<Record<string, unknown>>;
  payload?: Record<string, unknown>;
  disclaimer_injected?: boolean;
  watermark?: string | null;
  prev_hash?: string | null;
  curr_hash?: string | null;
}

export interface AuditSearchResponse {
  patient_id?: string | null;
  session_id?: string | null;
  subtypes?: string[];
  outcomes?: string[];
  override_decisions?: string[];
  recorded_from?: string | null;
  recorded_to?: string | null;
  free_text?: string | null;
  page: number;
  page_size: number;
  total: number;
  page_count: number;
  count: number;
  events: AuditSearchEvent[];
  warnings: string[];
  disclaimer?: string;
  watermark?: string;
}

// ---------------------------------------------------------------------------
// High-level API calls
// ---------------------------------------------------------------------------

export function getHealth(): Promise<HealthStatus> {
  return request<HealthStatus>("/health");
}

export function getReady(): Promise<ReadyStatus> {
  return request<ReadyStatus>("/ready");
}

export function getBundle(
  patientId: string,
  contextWindow = 128_000,
  opts?: { summary?: boolean; signal?: AbortSignal },
): Promise<BundlePayload | BundleSummary> {
  const path = opts?.summary
    ? `/bundle/${encodeURIComponent(patientId)}/summary?context_window=${contextWindow}`
    : `/bundle/${encodeURIComponent(patientId)}?context_window=${contextWindow}`;
  return request(path, { signal: opts?.signal });
}

export function search(payload: {
  query: string;
  patient_id: string;
  topk?: number;
  force_degraded?: boolean;
  signal?: AbortSignal;
}): Promise<SearchResult> {
  const { signal, ...body } = payload;
  return request<SearchResult>("/search", { method: "POST", body, signal });
}

export function diff(payload: {
  patient_id: string;
  query?: string;
  force_degraded?: boolean;
  signal?: AbortSignal;
}): Promise<DiffResponse> {
  const { signal, ...body } = payload;
  return request<DiffResponse>("/diff", { method: "POST", body, signal });
}

export async function postOverrideAudit(payload: {
  session_id: string;
  decision: "accept" | "amend" | "reject";
  diff_point_id?: string;
  free_text?: string;
  username?: string;
  staff_id?: string;
  staff_no?: string;
  role?: string;
  force_dual_sign?: boolean;
}): Promise<{
  event_id: string;
  session_id: string;
  decision: string;
  diff_point_id?: string | null;
  dual_sign_required: boolean;
  dual_sign_reasons: string[];
  dual_sign_stub?: Record<string, unknown> | null;
  prev_hash?: string | null;
  curr_hash?: string | null;
  length: number;
}> {
  const { staff_id, ...rest } = payload;
  const body: Record<string, unknown> = { ...rest };
  if (staff_id) body.staff_no = staff_id;
  return request("/audit/override", { method: "POST", body });
}

export async function getAuditEvents(sessionId: string): Promise<{
  events: unknown[];
  head_hash?: string;
  length: number;
}> {
  return request(`/audit/${encodeURIComponent(sessionId)}`);
}

export async function searchAuditEvents(params: {
  patient_id?: string;
  session_id?: string;
  subtype?: string[];
  outcome?: string[];
  override_decision?: string[];
  recorded_from?: string;
  recorded_to?: string;
  free_text?: string;
  page?: number;
  page_size?: number;
  fmt?: "json" | "jsonld";
  signal?: AbortSignal;
}): Promise<AuditSearchResponse> {
  const search = new URLSearchParams();
  if (params.patient_id) search.set("patient_id", params.patient_id);
  if (params.session_id) search.set("session_id", params.session_id);
  if (params.subtype?.length) search.set("subtype", params.subtype.join(","));
  if (params.outcome?.length) search.set("outcome", params.outcome.join(","));
  if (params.override_decision?.length) {
    search.set("override_decision", params.override_decision.join(","));
  }
  if (params.recorded_from) search.set("recorded_from", params.recorded_from);
  if (params.recorded_to) search.set("recorded_to", params.recorded_to);
  if (params.free_text) search.set("free_text", params.free_text);
  if (params.page) search.set("page", String(params.page));
  if (params.page_size) search.set("page_size", String(params.page_size));
  search.set("fmt", params.fmt ?? "json");
  const { signal } = params;
  return request<AuditSearchResponse>(
    `/audit/search?${search.toString()}`,
    { signal },
  );
}