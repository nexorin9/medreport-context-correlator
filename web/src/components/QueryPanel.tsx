import React, { useState } from "react";
import {
  Alert,
  Button,
  Card,
  Empty,
  Input,
  InputNumber,
  List,
  Space,
  Spin,
  Switch,
  Tag,
  Typography,
} from "antd";
import {
  search,
  type SearchResult,
  type SearchTopHit,
} from "../api/client";
import StreamingText from "./StreamingText";

const { Text, Paragraph } = Typography;

interface QueryPanelProps {
  patientId: string | null;
  /** Optional: when changed, surface the latest query result to a parent
   *  so the diff panel can re-run with the same context. */
  onResult?: (result: SearchResult | null) => void;
}

const PRESET_QUERIES = [
  "近三年空腹血糖变化趋势",
  "CT 肺结节直径历年变化",
  "ALT/AST/TBil 同向变化",
  "糖化血红蛋白异常拐点",
];

/**
 * QueryPanel — natural-language retrieval against one patient.
 *
 * Calls ``POST /search`` with the patient's id, the natural-language
 * query, and a configurable top-K. The result is rendered as a ranked
 * list of matched reports; clicking an item shows the matched text
 * snippet. A "force degraded" toggle skips the LLM re-ranker so the
 * operator can verify the rule-only fallback path.
 */
const QueryPanel: React.FC<QueryPanelProps> = ({ patientId, onResult }) => {
  const [query, setQuery] = useState<string>("");
  const [topk, setTopk] = useState<number>(10);
  const [forceDegraded, setForceDegraded] = useState<boolean>(false);
  const [loading, setLoading] = useState(false);
  const [streamUrl, setStreamUrl] = useState<string | null>(null);
  const [streamSeq, setStreamSeq] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResult | null>(null);

  const handleSubmit = async () => {
    if (!patientId) {
      setError("请先选择患者");
      return;
    }
    if (!query.trim()) {
      setError("请输入自然语言查询");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const r = await search({
        query: query.trim(),
        patient_id: patientId,
        topk,
        force_degraded: forceDegraded,
      });
      setResult(r);
      onResult?.(r);
    } catch (err) {
      const msg = (err as Error).message ?? String(err);
      setError(msg);
      setResult(null);
      onResult?.(null);
    } finally {
      setLoading(false);
    }
  };

  const handleStream = () => {
    if (!patientId) {
      setError("请先选择患者");
      return;
    }
    if (!query.trim()) {
      setError("请输入自然语言查询");
      return;
    }
    const params = new URLSearchParams({
      query: query.trim(),
      patient_id: patientId,
      topk: String(topk),
      force_degraded: String(forceDegraded),
      _seq: String(streamSeq + 1),
    });
    setError(null);
    setStreamUrl(`/search/stream?${params.toString()}`);
    setStreamSeq((prev) => prev + 1);
  };

  return (
    <Card
      title="自然语言检索"
      className="mcc-card"
      extra={
        <Space>
          <Text type="secondary">topk</Text>
          <InputNumber
            min={1}
            max={50}
            value={topk}
            onChange={(v) => setTopk(typeof v === "number" ? v : 10)}
          />
          <Text type="secondary">强制降级</Text>
          <Switch checked={forceDegraded} onChange={setForceDegraded} />
        </Space>
      }
    >
      <Space direction="vertical" style={{ width: "100%" }}>
        <Input.Search
          placeholder="例如：近三年空腹血糖变化趋势"
          enterButton="查询"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onSearch={handleSubmit}
          loading={loading}
          disabled={!patientId}
        />
        <Space wrap>
          <Text type="secondary">快捷：</Text>
          {PRESET_QUERIES.map((q) => (
            <Tag
              key={q}
              color="blue"
              style={{ cursor: "pointer" }}
              onClick={() => setQuery(q)}
            >
              {q}
            </Tag>
          ))}
          <Button size="small" onClick={handleStream} disabled={!patientId || !query.trim()}>
            SSE 流式查询
          </Button>
        </Space>
        <StreamingText
          key={streamSeq}
          title="检索流式输出"
          url={streamUrl}
          enabled={!!streamUrl}
          onDone={(payload) => {
            const maybeResult = payload as SearchResult;
            if (maybeResult?.query) {
              setResult(maybeResult);
              onResult?.(maybeResult);
            }
          }}
        />
        {error && <Alert type="error" message={error} showIcon />}
        {loading && <Spin />}
        {result && !loading ? (
          <ResultView result={result} />
        ) : !loading && !error ? (
          <Empty description="暂无检索结果" />
        ) : null}
      </Space>
    </Card>
  );
};

const ResultView: React.FC<{ result: SearchResult }> = ({ result }) => {
  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Space wrap>
        <Tag color={result.degraded ? "orange" : "green"}>
          {result.degraded ? `降级: ${result.degraded_reason ?? "unknown"}` : "正常"}
        </Tag>
        <Tag>{result.llm_called ? "LLM 已参与" : "LLM 未参与"}</Tag>
        <Tag>{result.used_rerank ? "已 re-rank" : "未 re-rank"}</Tag>
        <Tag>{result.top_k_reports?.length ?? 0} 命中</Tag>
        {result.hallucination_discarded ? (
          <Tag color="red">剔除幻觉 {result.hallucination_discarded}</Tag>
        ) : null}
      </Space>
      {result.warnings && result.warnings.length > 0 ? (
        <Alert
          type="warning"
          showIcon
          message="检索过程告警"
          description={
            <List
              size="small"
              dataSource={result.warnings}
              renderItem={(w) => <List.Item>{w}</List.Item>}
            />
          }
        />
      ) : null}
      <List<SearchTopHit>
        size="small"
        dataSource={result.top_k_reports ?? []}
        locale={{ emptyText: <Empty description="未命中任何报告" /> }}
        renderItem={(hit, idx) => (
          <List.Item key={`${hit.accession_no ?? hit.report_id ?? idx}`}>
            <Space direction="vertical" style={{ width: "100%" }}>
              <Space>
                <Tag color="blue">#{idx + 1}</Tag>
                <Text code>{hit.accession_no ?? hit.report_id}</Text>
                <Text type="secondary">{hit.source_kind}</Text>
                <Text type="secondary">{hit.observed_at}</Text>
                {typeof hit.score === "number" ? (
                  <Tag>score {hit.score.toFixed(3)}</Tag>
                ) : null}
              </Space>
              {hit.matched_text ? (
                <Paragraph
                  type="secondary"
                  style={{ marginBottom: 0, whiteSpace: "pre-wrap" }}
                  ellipsis={{ rows: 3, expandable: true }}
                >
                  {hit.matched_text}
                </Paragraph>
              ) : null}
              {hit.matched_chunk_ids && hit.matched_chunk_ids.length > 0 ? (
                <Space wrap>
                  {hit.matched_chunk_ids.slice(0, 5).map((cid) => (
                    <Tag key={cid}>{cid}</Tag>
                  ))}
                </Space>
              ) : null}
            </Space>
          </List.Item>
        )}
      />
    </Space>
  );
};

export default QueryPanel;