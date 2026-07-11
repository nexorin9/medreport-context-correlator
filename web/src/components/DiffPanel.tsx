import React, { useEffect, useState } from "react";
import {
  Alert,
  App,
  Badge,
  Button,
  Card,
  Checkbox,
  Empty,
  Form,
  Input,
  Modal,
  Space,
  Spin,
  Switch,
  Table,
  Tag,
  Tooltip,
  Typography,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import {
  diff,
  postOverrideAudit,
  type DiffPoint,
  type DiffResponse,
} from "../api/client";
import StreamingText from "./StreamingText";

const { Text, Paragraph } = Typography;

interface DiffPanelProps {
  patientId: string | null;
  initialQuery?: string;
}

type Decision = "accept" | "amend" | "reject";

const DECISION_LABEL: Record<Decision, string> = {
  accept: "采纳",
  amend: "修正",
  reject: "驳回",
};

/**
 * DiffPanel — rule + LLM diff pipeline viewer with override audit trail.
 *
 * Calls ``POST /diff`` and renders the DiffPoint table + the LLM
 * summary (or degraded keyword-only fallback). Each row exposes an
 * "override" button group (accept / amend / reject) that opens a
 * modal for free-text notes and posts an AuditEvent via
 * ``POST /audit/override``. Override events are intentionally
 * high-trust actions — the user must type a free-text reason before
 * the submit button enables.
 */
const DiffPanel: React.FC<DiffPanelProps> = ({ patientId, initialQuery }) => {
  const { message } = App.useApp();
  const [query, setQuery] = useState<string>(initialQuery ?? "");
  const [forceDegraded, setForceDegraded] = useState<boolean>(false);
  const [loading, setLoading] = useState(false);
  const [streamUrl, setStreamUrl] = useState<string | null>(null);
  const [streamSeq, setStreamSeq] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DiffResponse | null>(null);
  const [overrideTarget, setOverrideTarget] = useState<DiffPoint | null>(null);
  const [sessionId, setSessionId] = useState<string>("");

  useEffect(() => {
    if (initialQuery !== undefined) {
      setQuery(initialQuery);
    }
  }, [initialQuery]);

  const handleSubmit = async () => {
    if (!patientId) {
      setError("请先选择患者");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const r = await diff({
        patient_id: patientId,
        query: query.trim() || undefined,
        force_degraded: forceDegraded,
      });
      setResult(r);
      setSessionId(`s-${Date.now()}-${patientId}`);
    } catch (err) {
      setError((err as Error).message ?? String(err));
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleStream = () => {
    if (!patientId) {
      setError("请先选择患者");
      return;
    }
    const params = new URLSearchParams({
      patient_id: patientId,
      force_degraded: String(forceDegraded),
      multi_item: "true",
      _seq: String(streamSeq + 1),
    });
    if (query.trim()) params.set("query", query.trim());
    setError(null);
    setStreamUrl(`/diff/stream?${params.toString()}`);
    setStreamSeq((prev) => prev + 1);
  };

  return (
    <Card
      title="差异点面板"
      className="mcc-card"
      extra={
        <Space>
          <Text type="secondary">强制降级</Text>
          <Switch checked={forceDegraded} onChange={setForceDegraded} />
          <Button onClick={handleStream} disabled={!patientId}>
            SSE 流式计算
          </Button>
          <Button type="primary" onClick={handleSubmit} disabled={!patientId} loading={loading}>
            重新计算差异
          </Button>
        </Space>
      }
    >
      <Space direction="vertical" style={{ width: "100%" }}>
        <Input
          placeholder="可选：自然语言查询（喂给 LLM 通道）"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onPressEnter={handleSubmit}
          disabled={!patientId}
        />
        {error && <Alert type="error" message={error} showIcon />}
        <StreamingText
          key={streamSeq}
          title="差异点流式输出"
          url={streamUrl}
          enabled={!!streamUrl}
          onDone={(payload) => {
            const maybeResult = payload as DiffResponse;
            if (maybeResult?.patient_id) {
              setResult(maybeResult);
              setSessionId(`s-${Date.now()}-${maybeResult.patient_id}`);
            }
          }}
        />
        {loading && <Spin />}
        {result && !loading ? (
          <DiffView result={result} onOverride={setOverrideTarget} />
        ) : !loading && !error ? (
          <Empty description="暂无差异点结果" />
        ) : null}
      </Space>
      <OverrideModal
        open={!!overrideTarget}
        target={overrideTarget}
        sessionId={sessionId}
        onClose={() => setOverrideTarget(null)}
        onSubmitted={() => {
          message.success("已写入审计链");
        }}
      />
    </Card>
  );
};

const DiffView: React.FC<{
  result: DiffResponse;
  onOverride: (dp: DiffPoint) => void;
}> = ({ result, onOverride }) => {
  const { summary } = result;

  const columns: ColumnsType<DiffPoint> = [
    {
      title: "指标",
      dataIndex: "item_name",
      key: "item_name",
      render: (v: string) => <Text strong>{v}</Text>,
    },
    {
      title: "前值",
      dataIndex: "prev_value",
      key: "prev_value",
      render: (v: number | string | null | undefined) => (v === null || v === undefined ? "-" : String(v)),
    },
    {
      title: "当前值",
      dataIndex: "curr_value",
      key: "curr_value",
      render: (v: number | string | null | undefined, row) =>
        v === null || v === undefined ? "-" : (
          <Text style={{ color: row.is_abnormal_now ? "#cf1322" : undefined }}>
            {String(v)}
            {row.is_abnormal_now ? <Badge dot offset={[6, 0]} /> : null}
          </Text>
        ),
    },
    {
      title: "前参考范围",
      key: "prev_ref",
      render: (_v, r) => formatRef(r.prev_ref),
    },
    {
      title: "当前参考范围",
      key: "curr_ref",
      render: (_v, r) => formatRef(r.curr_ref),
    },
    {
      title: "异常标志变化",
      dataIndex: "abnormal_flag_change",
      key: "abnormal_flag_change",
      render: (v: string) => (v ? <Tag color="orange">{v}</Tag> : <Tag>-</Tag>),
    },
    {
      title: "证据",
      key: "evidence",
      render: (_v, r) =>
        r.evidence ? (
          <Tooltip
            title={
              <Space direction="vertical">
                {Object.entries(r.evidence).map(([k, v]) => (
                  <span key={k}>
                    {k}: <code>{v}</code>
                  </span>
                ))}
              </Space>
            }
          >
            <Tag color="purple">可溯源</Tag>
          </Tooltip>
        ) : (
          <Tag>无</Tag>
        ),
    },
    {
      title: "操作",
      key: "actions",
      render: (_v, r) => (
        <Button size="small" onClick={() => onOverride(r)}>
          留痕
        </Button>
      ),
    },
  ];

  return (
    <Space direction="vertical" style={{ width: "100%" }}>
      <Space wrap>
        <Tag color={result.degraded ? "orange" : "green"}>
          {result.degraded ? `降级: ${summary.degraded_reason ?? "unknown"}` : "正常"}
        </Tag>
        <Tag>{result.diff_point_count} 个差异点</Tag>
        <Tag>管线耗时 {result.pipeline_latency_ms} ms</Tag>
        {summary.prompt_template_version ? (
          <Tag>prompt-template {summary.prompt_template_version}</Tag>
        ) : null}
        {summary.model ? <Tag>model {summary.model}</Tag> : null}
      </Space>

      {summary.summary_text ? (
        <Alert
          type={summary.is_degraded ? "warning" : "info"}
          showIcon
          message="LLM 摘要（仅供参考）"
          description={
            <Paragraph style={{ whiteSpace: "pre-wrap", marginBottom: 0 }}>
              {summary.summary_text}
            </Paragraph>
          }
        />
      ) : null}
      {result.keyword_summary ? (
        <Alert
          type="info"
          showIcon
          message="关键词摘要（规则通道）"
          description={<Paragraph style={{ whiteSpace: "pre-wrap", marginBottom: 0 }}>{result.keyword_summary}</Paragraph>}
        />
      ) : null}
      {summary.warnings && summary.warnings.length > 0 ? (
        <Alert
          type="warning"
          showIcon
          message="差异管线告警"
          description={
            <ul style={{ margin: 0, paddingLeft: 16 }}>
              {summary.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          }
        />
      ) : null}

      <Table<DiffPoint>
        size="small"
        rowKey={(r, idx) => `${r.item_name}-${idx}`}
        columns={columns}
        dataSource={result.diff_points ?? []}
        pagination={{ pageSize: 10 }}
        locale={{ emptyText: <Empty description="无差异点" /> }}
      />
    </Space>
  );
};

function formatRef(ref?: DiffPoint["prev_ref"] | DiffPoint["curr_ref"]): React.ReactNode {
  if (!ref) return <Tag>-</Tag>;
  return (
    <span>
      {ref.low ?? "-"} ~ {ref.high ?? "-"}
    </span>
  );
}

interface OverrideModalProps {
  open: boolean;
  target: DiffPoint | null;
  sessionId: string;
  onClose: () => void;
  onSubmitted: () => void;
}

const OverrideModal: React.FC<OverrideModalProps> = ({
  open,
  target,
  sessionId,
  onClose,
  onSubmitted,
}) => {
  const [decision, setDecision] = useState<Decision>("accept");
  const [freeText, setFreeText] = useState("");
  const [username, setUsername] = useState("");
  const [staffId, setStaffId] = useState("");
  const [requireDualSign, setRequireDualSign] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!open) {
      setFreeText("");
      setUsername("");
      setStaffId("");
      setDecision("accept");
      setRequireDualSign(false);
    }
  }, [open]);

  const canSubmit =
    !!target &&
    !!sessionId &&
    freeText.trim().length > 0 &&
    (decision !== "reject" || requireDualSign ? true : true);

  const handleSubmit = async () => {
    if (!target) return;
    setSubmitting(true);
    try {
      const resp = await postOverrideAudit({
        session_id: sessionId,
        decision,
        diff_point_id: `${target.item_name}|${target.curr_value ?? ""}`,
        free_text: freeText.trim(),
        username: username.trim() || undefined,
        staff_id: staffId.trim() || undefined,
        force_dual_sign: requireDualSign,
      });
      // Surface the dual-sign outcome so the user sees what the
      // backend decided — keeps the in-flight feedback loop tight.
      if (resp.dual_sign_required) {
        const reasonText = resp.dual_sign_reasons.length
          ? `（${resp.dual_sign_reasons.join("；")}）`
          : "";
        // eslint-disable-next-line no-console
        console.info(`override ${decision} 已签名：双签 stub 已生成${reasonText}`);
      }
      onSubmitted();
      onClose();
    } catch (err) {
      // We don't expose a toast here — the parent owns the message API.
      // The user can retry; the modal stays open.
      console.error("override audit failed", err);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Modal
      open={open}
      title={target ? `对 ${target.item_name} 进行留痕` : ""}
      onCancel={onClose}
      onOk={handleSubmit}
      okText="提交留痕"
      cancelText="取消"
      confirmLoading={submitting}
      okButtonProps={{ disabled: !canSubmit }}
    >
      <Form layout="vertical">
        <Form.Item label="决定">
          <Space>
            {(["accept", "amend", "reject"] as Decision[]).map((d) => (
              <Button
                key={d}
                type={decision === d ? "primary" : "default"}
                onClick={() => setDecision(d)}
              >
                {DECISION_LABEL[d]}
              </Button>
            ))}
          </Space>
        </Form.Item>
        <Form.Item label="备注（必填，医师留痕内容）" required>
          <Input.TextArea
            rows={4}
            value={freeText}
            onChange={(e) => setFreeText(e.target.value)}
            placeholder="例如：与本次感染后肝功能一过性升高一致，建议继续观察。"
          />
        </Form.Item>
        <Form.Item label="医师工号（可选）">
          <Input value={staffId} onChange={(e) => setStaffId(e.target.value)} placeholder="例如：DR-2047" />
        </Form.Item>
        <Form.Item label="医师姓名（可选）">
          <Input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="例如：王医生" />
        </Form.Item>
        {decision === "reject" ? (
          <Form.Item>
            <Checkbox
              checked={requireDualSign}
              onChange={(e) => setRequireDualSign(e.target.checked)}
            >
              标记为高敏驳回（PKI 双签 stub：服务端将自动签发 witness 凭据）
            </Checkbox>
          </Form.Item>
        ) : null}
        <Text type="secondary">
          本次留痕将写入 SM3 审计链；session_id = <code>{sessionId}</code>
        </Text>
      </Form>
    </Modal>
  );
};

export default DiffPanel;