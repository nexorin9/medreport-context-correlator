import React, { useEffect, useState } from "react";
import {
  Card,
  Drawer,
  Empty,
  Skeleton,
  Space,
  Statistic,
  Table,
  Tag,
  Timeline,
  Typography,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import { getBundle, type BundlePayload, type BundleReport } from "../api/client";

const { Text, Paragraph } = Typography;

interface ReportTimelineProps {
  patientId: string | null;
}

/**
 * ReportTimeline — render a patient's full report timeline.
 *
 * The view hits ``/bundle/{patient_id}`` (the long-context assembler)
 * and renders the timeline both as an Ant Design Timeline and as a
 * table for quick scanning of items. Clicking a report opens a Drawer
 * with the original text chunks so the clinician can read the source.
 */
const ReportTimeline: React.FC<ReportTimelineProps> = ({ patientId }) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [payload, setPayload] = useState<BundlePayload | null>(null);
  const [activeReport, setActiveReport] = useState<BundleReport | null>(null);

  useEffect(() => {
    if (!patientId) {
      setPayload(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getBundle(patientId)
      .then((data) => {
        if (cancelled) return;
        setPayload(data as BundlePayload);
      })
      .catch((err: Error) => {
        if (cancelled) return;
        setError(err.message);
        setPayload(null);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [patientId]);

  if (!patientId) {
    return (
      <Card title="报告时间轴" className="mcc-card">
        <Empty description="请先选择患者" />
      </Card>
    );
  }
  if (loading) {
    return (
      <Card title="报告时间轴" className="mcc-card">
        <Skeleton active />
      </Card>
    );
  }
  if (error) {
    return (
      <Card title="报告时间轴" className="mcc-card">
        <Text type="danger">加载失败：{error}</Text>
      </Card>
    );
  }
  if (!payload || payload.empty) {
    return (
      <Card title="报告时间轴" className="mcc-card">
        <Empty description="该患者暂无报告" />
      </Card>
    );
  }

  const { stats, reports } = payload;

  const columns: ColumnsType<BundleReport> = [
    {
      title: "采集时间",
      dataIndex: "observed_at",
      key: "observed_at",
      width: 180,
      render: (v: string) => <Text code>{v}</Text>,
    },
    {
      title: "类型",
      dataIndex: "source_kind",
      key: "source_kind",
      width: 120,
      render: (v: string) => <Tag color={sourceColor(v)}>{v}</Tag>,
    },
    {
      title: "项目",
      dataIndex: "items",
      key: "items",
      render: (items: BundleReport["items"]) => (
        <Space size={4} wrap>
          {(items ?? []).slice(0, 4).map((it, i) => (
            <Tag
              key={`${it.name}-${i}`}
              color={it.abnormal_flag && it.abnormal_flag !== "NORMAL" ? "red" : "default"}
            >
              {it.name} {it.value ?? ""} {it.unit ?? ""}
            </Tag>
          ))}
          {items && items.length > 4 ? (
            <Tag color="blue">+{items.length - 4} 项</Tag>
          ) : null}
        </Space>
      ),
    },
    {
      title: "报告 ID",
      dataIndex: "report_id",
      key: "report_id",
      width: 200,
      render: (v: string) => <Text type="secondary">{v}</Text>,
    },
    {
      title: "操作",
      key: "actions",
      width: 100,
      render: (_v, record) => (
        <a onClick={() => setActiveReport(record)}>查看原文</a>
      ),
    },
  ];

  return (
    <>
      <Card
        title="报告时间轴"
        className="mcc-card"
        extra={
          <Space>
            <Statistic
              title="报告数"
              value={stats.reports_count}
              valueStyle={{ fontSize: 16 }}
            />
            <Statistic
              title="tokens_est"
              value={stats.tokens_est}
              valueStyle={{ fontSize: 16 }}
            />
            <Statistic
              title="截断"
              value={stats.truncated_reports?.length ?? 0}
              valueStyle={{ fontSize: 16 }}
            />
          </Space>
        }
      >
        <Timeline
          mode="left"
          items={(reports ?? []).slice(0, 50).map((r) => ({
            color: sourceColor(r.source_kind) === "red" ? "red" : "blue",
            label: r.observed_at,
            children: (
              <Space direction="vertical" size={4}>
                <Space>
                  <Tag color={sourceColor(r.source_kind)}>{r.source_kind}</Tag>
                  <Text strong>{r.type ?? "(未分类)"}</Text>
                </Space>
                <Text type="secondary">
                  {(r.items ?? []).length} 项数据点 · {(r.text_chunks ?? []).length} 段文本
                </Text>
                <a onClick={() => setActiveReport(r)}>查看原文</a>
              </Space>
            ),
          }))}
        />
        <Paragraph type="secondary" style={{ marginTop: 12 }}>
          {reports.length > 50
            ? `仅显示前 50 份；可在下方表格中浏览全部 ${reports.length} 份。`
            : null}
        </Paragraph>
        <Table<BundleReport>
          size="small"
          rowKey="report_id"
          columns={columns}
          dataSource={reports}
          pagination={{ pageSize: 10 }}
        />
      </Card>

      <Drawer
        title={activeReport ? `${activeReport.source_kind} · ${activeReport.observed_at}` : ""}
        open={!!activeReport}
        onClose={() => setActiveReport(null)}
        width={640}
      >
        {activeReport ? (
          <Space direction="vertical" style={{ width: "100%" }}>
            <Paragraph>
              <Text strong>报告 ID：</Text>
              <Text code>{activeReport.report_id}</Text>
            </Paragraph>
            <Paragraph>
              <Text strong>采集时间：</Text>
              <Text code>{activeReport.observed_at}</Text>
            </Paragraph>
            {activeReport.ref_snapshot_at ? (
              <Paragraph>
                <Text strong>参考范围快照时间：</Text>
                <Text code>{activeReport.ref_snapshot_at}</Text>
              </Paragraph>
            ) : null}
            <Paragraph>
              <Text strong>项目：</Text>
            </Paragraph>
            <Table
              size="small"
              rowKey={(r) => `${r.name}-${r.value}`}
              pagination={false}
              dataSource={activeReport.items ?? []}
              columns={[
                { title: "指标", dataIndex: "name", key: "name" },
                { title: "值", dataIndex: "value", key: "value" },
                { title: "单位", dataIndex: "unit", key: "unit" },
                { title: "参考范围", key: "ref", render: (_v, r) => `${r.ref_low ?? "-"} ~ ${r.ref_high ?? "-"}` },
                {
                  title: "异常",
                  dataIndex: "abnormal_flag",
                  key: "abnormal_flag",
                  render: (v: string) =>
                    v && v !== "NORMAL" ? <Tag color="red">{v}</Tag> : <Tag>{v ?? "NORMAL"}</Tag>,
                },
              ]}
            />
            <Paragraph style={{ marginTop: 12 }}>
              <Text strong>原文段落：</Text>
            </Paragraph>
            {(activeReport.text_chunks ?? []).map((c) => (
              <Card
                key={c.chunk_id}
                size="small"
                title={
                  <Space>
                    <Tag>{c.section ?? "TEXT"}</Tag>
                    <Text type="secondary">{c.chunk_id}</Text>
                  </Space>
                }
                style={{ marginBottom: 8 }}
              >
                <Paragraph style={{ whiteSpace: "pre-wrap", marginBottom: 0 }}>
                  {c.text}
                </Paragraph>
              </Card>
            ))}
            {(!activeReport.text_chunks || activeReport.text_chunks.length === 0) && (
              <Text type="secondary">该报告无文本段落</Text>
            )}
          </Space>
        ) : null}
      </Drawer>
    </>
  );
};

function sourceColor(kind: string): string {
  if (!kind) return "default";
  const k = kind.toUpperCase();
  if (k.includes("LIS")) return "geekblue";
  if (k.includes("PACS")) return "purple";
  if (k.includes("FHIR")) return "cyan";
  if (k.includes("RIS")) return "magenta";
  if (k.includes("UNPARSED")) return "red";
  return "default";
}

export default ReportTimeline;