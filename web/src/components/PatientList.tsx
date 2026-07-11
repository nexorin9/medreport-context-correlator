import React, { useEffect, useState } from "react";
import { AutoComplete, Card, Empty, List, Space, Spin, Tag, Typography } from "antd";
import { getBundle, type BundleSummary } from "../api/client";

const { Text } = Typography;

interface PatientListProps {
  selectedPatientId: string | null;
  onSelect: (patientId: string) => void;
  /** Known patient ids to suggest. The backend does not expose a global
   *  /patients list endpoint yet, so we accept a configurable seed list
   *  from the page host (read from URL ?patient= or localStorage). */
  knownPatients: string[];
}

/**
 * PatientList — search-as-you-type patient id picker.
 *
 * For each candidate patient id we ping the lightweight
 * ``/bundle/{id}/summary`` endpoint and render its stats inline. A
 * 404 is treated as "unknown patient" and the entry is hidden, which
 * keeps the list honest without requiring a dedicated /patients
 * endpoint.
 */
const PatientList: React.FC<PatientListProps> = ({
  selectedPatientId,
  onSelect,
  knownPatients,
}) => {
  const [options, setOptions] = useState<
    { value: string; label: React.ReactNode; summary?: BundleSummary | null }[]
  >([]);
  const [loading, setLoading] = useState(false);

  // Initial seed: show what we know about already.
  useEffect(() => {
    let cancelled = false;
    if (knownPatients.length === 0) {
      setOptions([]);
      return () => {
        cancelled = true;
      };
    }
    setLoading(true);
    Promise.all(
      knownPatients.map(async (pid) => {
        try {
          const summary = (await getBundle(pid, 128_000, { summary: true })) as BundleSummary;
          return { value: pid, label: makeLabel(pid, summary), summary };
        } catch {
          return { value: pid, label: makeLabel(pid, null), summary: null };
        }
      }),
    )
      .then((results) => {
        if (!cancelled) setOptions(results);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [knownPatients]);

  const handleSearch = async (text: string) => {
    if (!text) {
      // Empty input → revert to the seeded list.
      setOptions([]);
      for (const pid of knownPatients) {
        try {
          const summary = (await getBundle(pid, 128_000, { summary: true })) as BundleSummary;
          setOptions((prev) => [...prev, { value: pid, label: makeLabel(pid, summary), summary }]);
        } catch {
          setOptions((prev) => [...prev, { value: pid, label: makeLabel(pid, null), summary: null }]);
        }
      }
      return;
    }
    // Try to fetch a summary for the typed text directly. If the backend
    // returns 200, surface it; if it returns 404, surface the typed text
    // as an "unknown patient" option that the user can still submit to
    // trigger a friendly 404 toast.
    setLoading(true);
    try {
      const summary = (await getBundle(text, 128_000, { summary: true })) as BundleSummary;
      setOptions([{ value: text, label: makeLabel(text, summary), summary }]);
    } catch {
      setOptions([{ value: text, label: makeLabel(text, null), summary: null }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card
      title="患者列表"
      size="small"
      className="mcc-card"
      extra={loading ? <Spin size="small" /> : null}
    >
      <Space direction="vertical" style={{ width: "100%" }}>
        <AutoComplete
          style={{ width: "100%" }}
          value={selectedPatientId ?? undefined}
          options={options}
          placeholder="输入或选择 patient_id，例如 P-0001"
          onSearch={handleSearch}
          onSelect={(value: string) => onSelect(value)}
          onChange={(value: string) => onSelect(value)}
          allowClear
        />
        {selectedPatientId ? (
          <Tag color="blue">当前选择：{selectedPatientId}</Tag>
        ) : (
          <Text type="secondary">尚未选择患者</Text>
        )}
        {knownPatients.length > 0 && (
          <List
            size="small"
            dataSource={knownPatients}
            locale={{ emptyText: <Empty description="尚未配置已知患者" /> }}
            renderItem={(pid) => (
              <List.Item
                style={{ cursor: "pointer" }}
                onClick={() => onSelect(pid)}
              >
                <Text strong={pid === selectedPatientId}>{pid}</Text>
              </List.Item>
            )}
          />
        )}
      </Space>
    </Card>
  );
};

function makeLabel(pid: string, summary: BundleSummary | null): React.ReactNode {
  if (!summary) {
    return (
      <span>
        <Text code>{pid}</Text>
        <Text type="secondary" style={{ marginLeft: 8 }}>
          未在系统中找到
        </Text>
      </span>
    );
  }
  const { reports_count, tokens_est, time_range } = summary.stats;
  return (
    <span>
      <Text code>{pid}</Text>
      <Text type="secondary" style={{ marginLeft: 8 }}>
        报告 {reports_count} 份 · tokens_est {tokens_est}
      </Text>
      {time_range?.start && time_range?.end ? (
        <Text type="secondary" style={{ marginLeft: 8 }}>
          ({time_range.start.slice(0, 10)} → {time_range.end.slice(0, 10)})
        </Text>
      ) : null}
    </span>
  );
}

export default PatientList;