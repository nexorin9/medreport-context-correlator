import React, { useEffect, useState } from "react";
import {
  Badge,
  Col,
  ConfigProvider,
  Layout,
  Radio,
  Row,
  Space,
  Spin,
  Tag,
  Typography,
} from "antd";
import DisclaimerBanner from "./components/DisclaimerBanner";
import PatientList from "./components/PatientList";
import QueryPanel from "./components/QueryPanel";
import ReportTimeline from "./components/ReportTimeline";
import DiffPanel from "./components/DiffPanel";
import AuditSearch from "./components/AuditSearch";
import { getHealth, getReady, type ReadyStatus } from "./api/client";

const { Header, Content, Footer } = Layout;
const { Title, Text } = Typography;

const LS_KEY_PATIENT = "mcc.selectedPatientId";
const LS_KEY_KNOWN = "mcc.knownPatientIds";

/**
 * Top-level SPA layout.
 *
 * Three columns: patient picker (left), query + diff (center), report
 * timeline (right). On narrow screens the columns stack vertically.
 * The header surfaces the backend's /health and /ready status badges
 * so the operator knows whether they're talking to a live backend.
 */
const App: React.FC = () => {
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(() => {
    return localStorage.getItem(LS_KEY_PATIENT);
  });
  const [knownPatients, setKnownPatients] = useState<string[]>(() => {
    const raw = localStorage.getItem(LS_KEY_KNOWN);
    if (!raw) return ["P-0001", "P-0002", "P-0003", "P-0004"];
    try {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter((x) => typeof x === "string") : [];
    } catch {
      return [];
    }
  });
  const [ready, setReady] = useState<ReadyStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [sharedQuery, setSharedQuery] = useState<string>("");
  const [view, setView] = useState<"review" | "audit">("review");

  useEffect(() => {
    if (selectedPatientId) {
      localStorage.setItem(LS_KEY_PATIENT, selectedPatientId);
    } else {
      localStorage.removeItem(LS_KEY_PATIENT);
    }
  }, [selectedPatientId]);

  useEffect(() => {
    localStorage.setItem(LS_KEY_KNOWN, JSON.stringify(knownPatients));
  }, [knownPatients]);

  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        await getHealth();
        const r = await getReady();
        if (!cancelled) {
          setReady(r);
          setHealthError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setHealthError((err as Error).message ?? String(err));
          setReady(null);
        }
      }
    };
    tick();
    const handle = window.setInterval(tick, 30_000);
    return () => {
      cancelled = true;
      window.clearInterval(handle);
    };
  }, []);

  const readyOk = !!ready && (ready.ready !== false);

  return (
    <Layout className="mcc-app-shell">
      <DisclaimerBanner />
      <Header
        style={{
          background: "#fff",
          borderBottom: "1px solid #f0f0f0",
          paddingInline: 24,
        }}
      >
        <Row align="middle" justify="space-between">
          <Col>
            <Space align="center">
              <Title level={4} style={{ margin: 0 }}>
                医技报告长上下文语义检索 · 控制台
              </Title>
              <Text type="secondary">MedReport Context Correlator</Text>
            </Space>
          </Col>
          <Col>
            <Space size={8}>
              {healthError ? (
                <Tag color="red" icon={<Badge status="error" />}>
                  后端不可达：{healthError.slice(0, 60)}
                </Tag>
              ) : (
                <>
                  <Tag color={readyOk ? "green" : "orange"} icon={<Badge status={readyOk ? "success" : "processing"} />}>
                    {readyOk ? "ready" : "warming up"}
                  </Tag>
                  {ready?.checks ? (
                    <Text type="secondary" style={{ fontSize: 12 }}>
                      {Object.entries(ready.checks)
                        .map(([k, v]) => `${k}=${v.ok ? "ok" : "down"}`)
                        .join(" · ")}
                    </Text>
                  ) : null}
                </>
              )}
            </Space>
          </Col>
        </Row>
      </Header>
      <Content className="mcc-page">
        <div style={{ marginBottom: 12 }}>
          <Radio.Group
            value={view}
            onChange={(e) => setView(e.target.value)}
            optionType="button"
            buttonStyle="solid"
          >
            <Radio.Button value="review">临床复核视图</Radio.Button>
            <Radio.Button value="audit">审计检索视图</Radio.Button>
          </Radio.Group>
        </div>
        {view === "audit" ? (
          <Row gutter={[16, 16]}>
            <Col xs={24}>
              <AuditSearch
                patientId={selectedPatientId}
              />
            </Col>
          </Row>
        ) : (
          <Row gutter={[16, 16]}>
            <Col xs={24} md={6} lg={5}>
              <PatientList
                selectedPatientId={selectedPatientId}
                onSelect={(pid) => {
                  setSelectedPatientId(pid);
                  if (pid && !knownPatients.includes(pid)) {
                    setKnownPatients((prev) => [...prev, pid]);
                  }
                }}
                knownPatients={knownPatients}
              />
            </Col>
            <Col xs={24} md={12} lg={13}>
              <ConfigProvider>
                <QueryPanel
                  patientId={selectedPatientId}
                  onResult={(r) => {
                    if (r?.query) setSharedQuery(r.query);
                  }}
                />
              </ConfigProvider>
              <DiffPanel patientId={selectedPatientId} initialQuery={sharedQuery} />
            </Col>
            <Col xs={24} md={6} lg={6}>
              {!selectedPatientId ? (
                <Spin />
              ) : (
                <ReportTimeline patientId={selectedPatientId} />
              )}
            </Col>
          </Row>
        )}
      </Content>
      <Footer style={{ textAlign: "center", padding: "12px 24px", background: "transparent" }}>
        <Space size={12}>
          <Text type="secondary" style={{ fontSize: 12 }}>
            本输出为信息汇总参考，不构成诊断建议
          </Text>
          <Text type="secondary" className="mcc-watermark">ai_summary=true</Text>
        </Space>
      </Footer>
    </Layout>
  );
};

export default App;