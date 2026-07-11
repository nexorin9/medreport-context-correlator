import React, { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Button,
  Card,
  Checkbox,
  Drawer,
  Empty,
  Form,
  Input,
  Pagination,
  Select,
  Space,
  Spin,
  Table,
  Tag,
  Typography,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import {
  searchAuditEvents,
  type AuditSearchEvent,
  type AuditSearchResponse,
} from "../api/client";

const { Text, Title } = Typography;

const SUBTYPE_OPTIONS = [
  "query",
  "prompt",
  "llm_output",
  "diff",
  "override",
  "ingest",
  "evidence",
  "search",
  "bundle",
];

const OUTCOME_OPTIONS = ["success", "minor", "serious", "critical"];
const OVERRIDE_DECISION_OPTIONS = ["accept", "amend", "reject"];

interface AuditSearchProps {
  /** When set, the patient_id input is hidden and locked to this value. */
  patientId?: string | null;
}

interface FormState {
  patient_id: string;
  session_id: string;
  subtypes: string[];
  outcomes: string[];
  override_decisions: string[];
  recorded_from: string;
  recorded_to: string;
  free_text: string;
  page_size: number;
}

/**
 * Audit-event search page (T32). Wraps ``GET /audit/search`` and renders
 * a table + filter panel + detail drawer. Designed for flight-check
 * reviewers who want 5-second "what happened to patient X?" answers.
 */
const AuditSearch: React.FC<AuditSearchProps> = ({ patientId }) => {
  const [form, setForm] = useState<FormState>({
    patient_id: patientId ?? "",
    session_id: "",
    subtypes: [],
    outcomes: [],
    override_decisions: [],
    recorded_from: "",
    recorded_to: "",
    free_text: "",
    page_size: 50,
  });
  const [page, setPage] = useState<number>(1);
  const [data, setData] = useState<AuditSearchResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [activeEvent, setActiveEvent] = useState<AuditSearchEvent | null>(null);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);

  // When patientId prop changes (e.g. parent selected a different
  // patient), update the locked form field and re-search.
  useEffect(() => {
    if (patientId !== undefined && patientId !== null) {
      setForm((f) => ({ ...f, patient_id: patientId }));
      setPage(1);
    }
  }, [patientId]);

  const query = useMemo(
    () => ({
      patient_id: form.patient_id || undefined,
      session_id: form.session_id || undefined,
      subtype: form.subtypes.length ? form.subtypes : undefined,
      outcome: form.outcomes.length ? form.outcomes : undefined,
      override_decision: form.override_decisions.length
        ? form.override_decisions
        : undefined,
      recorded_from: form.recorded_from || undefined,
      recorded_to: form.recorded_to || undefined,
      free_text: form.free_text || undefined,
      page,
      page_size: form.page_size,
    }),
    [form, page],
  );

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    searchAuditEvents(query)
      .then((r) => {
        if (!cancelled) {
          setData(r);
          setLoading(false);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) {
          setError(err.message ?? String(err));
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [query]);

  const columns: ColumnsType<AuditSearchEvent> = [
    {
      title: "事件",
      dataIndex: "event_id",
      key: "event_id",
      render: (v: string) => <Text code>{v}</Text>,
      width: 220,
    },
    {
      title: "时间",
      dataIndex: "recorded_at",
      key: "recorded_at",
      render: (v?: string) => (v ? v.slice(0, 19).replace("T", " ") : ""),
      width: 160,
    },
    {
      title: "类型",
      dataIndex: "subtype",
      key: "subtype",
      render: (v: string) => <Tag color="blue">{v}</Tag>,
      width: 100,
    },
    {
      title: "结果",
      dataIndex: "outcome",
      key: "outcome",
      render: (v?: string) => {
        if (!v) return "";
        const colorMap: Record<string, string> = {
          success: "green",
          minor: "orange",
          serious: "red",
          critical: "magenta",
        };
        return <Tag color={colorMap[v] ?? "default"}>{v}</Tag>;
      },
      width: 80,
    },
    {
      title: "患者",
      dataIndex: ["patient", "patient_id"],
      key: "patient_id",
      render: (_v: unknown, row: AuditSearchEvent) => (
        <Text>{row.patient?.patient_id ?? ""}</Text>
      ),
      width: 110,
    },
    {
      title: "会话",
      dataIndex: "session_id",
      key: "session_id",
      width: 200,
      render: (v?: string | null) => v ?? "",
    },
    {
      title: "动作",
      dataIndex: "action",
      key: "action",
      ellipsis: true,
    },
    {
      title: "操作",
      key: "actions",
      width: 80,
      render: (_v, row) => (
        <Button size="small" onClick={() => {
          setActiveEvent(row);
          setDrawerOpen(true);
        }}>
          详情
        </Button>
      ),
    },
  ];

  const onReset = () => {
    setForm({
      patient_id: patientId ?? "",
      session_id: "",
      subtypes: [],
      outcomes: [],
      override_decisions: [],
      recorded_from: "",
      recorded_to: "",
      free_text: "",
      page_size: 50,
    });
    setPage(1);
  };

  return (
    <Card
      size="small"
      title={<Title level={5} style={{ margin: 0 }}>审计检索 · 飞行检查视图</Title>}
      style={{ marginBottom: 16 }}
    >
      <Form layout="inline" style={{ marginBottom: 12, rowGap: 8 }}>
        <Form.Item label="患者">
          <Input
            value={form.patient_id}
            disabled={!!patientId}
            placeholder="P-0001"
            style={{ width: 140 }}
            onChange={(e) =>
              setForm((f) => ({ ...f, patient_id: e.target.value }))
            }
          />
        </Form.Item>
        <Form.Item label="会话">
          <Input
            value={form.session_id}
            placeholder="sess-1"
            style={{ width: 180 }}
            onChange={(e) =>
              setForm((f) => ({ ...f, session_id: e.target.value }))
            }
          />
        </Form.Item>
        <Form.Item label="类型">
          <Select<string[]>
            mode="multiple"
            allowClear
            style={{ minWidth: 220 }}
            placeholder="query / override / ..."
            value={form.subtypes}
            onChange={(v) => setForm((f) => ({ ...f, subtypes: v }))}
            options={SUBTYPE_OPTIONS.map((s) => ({ label: s, value: s }))}
          />
        </Form.Item>
        <Form.Item label="结果">
          <Select<string[]>
            mode="multiple"
            allowClear
            style={{ minWidth: 160 }}
            placeholder="success / serious / ..."
            value={form.outcomes}
            onChange={(v) => setForm((f) => ({ ...f, outcomes: v }))}
            options={OUTCOME_OPTIONS.map((s) => ({ label: s, value: s }))}
          />
        </Form.Item>
        <Form.Item label="override">
          <Select<string[]>
            mode="multiple"
            allowClear
            style={{ minWidth: 160 }}
            placeholder="accept / reject / ..."
            value={form.override_decisions}
            onChange={(v) =>
              setForm((f) => ({ ...f, override_decisions: v }))
            }
            options={OVERRIDE_DECISION_OPTIONS.map((s) => ({ label: s, value: s }))}
          />
        </Form.Item>
        <Form.Item label="时间窗">
          <Space.Compact>
            <Input
              value={form.recorded_from}
              placeholder="2024-01-01T00:00:00Z"
              style={{ width: 180 }}
              onChange={(e) =>
                setForm((f) => ({ ...f, recorded_from: e.target.value }))
              }
            />
            <Input
              value={form.recorded_to}
              placeholder="2024-12-31T23:59:59Z"
              style={{ width: 180 }}
              onChange={(e) =>
                setForm((f) => ({ ...f, recorded_to: e.target.value }))
              }
            />
          </Space.Compact>
        </Form.Item>
        <Form.Item label="文本">
          <Input
            value={form.free_text}
            placeholder="自由文本（action / payload / agent）"
            allowClear
            style={{ width: 220 }}
            onChange={(e) =>
              setForm((f) => ({ ...f, free_text: e.target.value }))
            }
          />
        </Form.Item>
        <Form.Item>
          <Space>
            <Button onClick={onReset}>重置</Button>
            <Button type="primary" onClick={() => setPage(1)}>
              查询
            </Button>
          </Space>
        </Form.Item>
      </Form>

      {error ? (
        <Alert type="error" showIcon message={error} style={{ marginBottom: 12 }} />
      ) : null}

      {data?.warnings && data.warnings.length > 0 ? (
        <Alert
          type="warning"
          showIcon
          message="搜索参数告警"
          description={
            <ul style={{ margin: 0, paddingInlineStart: 18 }}>
              {data.warnings.map((w, idx) => (
                <li key={idx}>{w}</li>
              ))}
            </ul>
          }
          style={{ marginBottom: 12 }}
        />
      ) : null}

      <Spin spinning={loading}>
        {data && data.events.length === 0 ? (
          <Empty description={`共 ${data.total} 条结果`} />
        ) : null}
        {data && data.events.length > 0 ? (
          <Table<AuditSearchEvent>
            size="small"
            rowKey="event_id"
            columns={columns}
            dataSource={data.events}
            pagination={false}
          />
        ) : null}
      </Spin>

      {data ? (
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginTop: 12,
            flexWrap: "wrap",
            gap: 8,
          }}
        >
          <Text type="secondary">
            共 {data.total} 条 · 第 {data.page}/{data.page_count} 页 · 单页{" "}
            {data.page_size} · watermark={data.watermark ?? "n/a"}
          </Text>
          <Pagination
            current={data.page}
            pageSize={data.page_size}
            total={data.total}
            showSizeChanger
            pageSizeOptions={["20", "50", "100", "200", "500"]}
            onChange={(p, ps) => {
              setPage(p);
              if (ps !== form.page_size) {
                setForm((f) => ({ ...f, page_size: ps }));
                setPage(1);
              }
            }}
          />
        </div>
      ) : null}

      <Drawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        title={activeEvent ? `事件 ${activeEvent.event_id}` : ""}
        width={640}
        destroyOnClose
      >
        {activeEvent ? (
          <pre
            style={{
              background: "#f7f8fa",
              padding: 12,
              borderRadius: 6,
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              fontSize: 12,
              maxHeight: "70vh",
              overflow: "auto",
            }}
          >
            {JSON.stringify(activeEvent, null, 2)}
          </pre>
        ) : null}
      </Drawer>
    </Card>
  );
};

export default AuditSearch;
