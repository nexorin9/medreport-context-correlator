import React, { useEffect, useMemo, useRef, useState } from "react";
import { Alert, Button, Collapse, List, Space, Tag, Typography } from "antd";

const { Text, Paragraph } = Typography;

export interface StreamEventPayload {
  event: string;
  type?: string;
  text?: string;
  degraded?: boolean;
  watermark?: string;
  disclaimer?: string;
  ai_summary?: boolean;
  payload?: unknown;
  [key: string]: unknown;
}

interface StreamingTextProps {
  title?: string;
  url: string | null;
  enabled: boolean;
  onDone?: (payload: unknown) => void;
}

const EVENT_NAMES = [
  "disclaimer",
  "status",
  "token",
  "hit",
  "diff_point",
  "degraded",
  "done",
  "error",
];

function parseEvent(eventName: string, e: MessageEvent): StreamEventPayload {
  try {
    const parsed = JSON.parse(e.data) as StreamEventPayload;
    return { ...parsed, event: parsed.event ?? eventName };
  } catch {
    return { event: eventName, type: eventName, text: String(e.data ?? "") };
  }
}

/**
 * StreamingText renders FastAPI SSE output with an EventSource.
 *
 * The first panel stays open for the progressive text; the full raw event list
 * is folded under a collapse item so clinicians see live feedback without losing
 * audit/debug details such as degraded=true, referenced accession_no, and the
 * required ai_summary watermark.
 */
const StreamingText: React.FC<StreamingTextProps> = ({
  title = "流式输出",
  url,
  enabled,
  onDone,
}) => {
  const [events, setEvents] = useState<StreamEventPayload[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [connected, setConnected] = useState(false);
  const sourceRef = useRef<EventSource | null>(null);
  const onDoneRef = useRef<StreamingTextProps["onDone"]>(onDone);

  useEffect(() => {
    onDoneRef.current = onDone;
  }, [onDone]);

  useEffect(() => {
    sourceRef.current?.close();
    sourceRef.current = null;
    setConnected(false);
    setError(null);
    setEvents([]);

    if (!enabled || !url) return undefined;

    const source = new EventSource(url);
    sourceRef.current = source;
    source.onopen = () => setConnected(true);
    source.onerror = () => {
      setConnected(false);
      setError("流式连接中断；可重新发起查询或切回普通查询。后端若降级，会先推送 degraded 事件。" );
    };

    const listeners: Array<[string, EventListener]> = EVENT_NAMES.map((name) => {
      const listener = ((evt: Event) => {
        const payload = parseEvent(name, evt as MessageEvent);
        setEvents((prev) => [...prev, payload]);
        if (name === "done") {
          source.close();
          setConnected(false);
          onDoneRef.current?.(payload.payload ?? payload);
        }
      }) as EventListener;
      source.addEventListener(name, listener);
      return [name, listener];
    });

    return () => {
      for (const [name, listener] of listeners) {
        source.removeEventListener(name, listener);
      }
      source.close();
      sourceRef.current = null;
    };
  }, [enabled, url]);

  const progressiveText = useMemo(() => {
    return events
      .filter((e) => e.event === "token" || e.event === "status" || e.event === "degraded")
      .map((e) => e.text ?? "")
      .join("");
  }, [events]);

  const hasDegraded = events.some((e) => e.degraded === true || e.event === "degraded");
  const hasDisclaimer = events.some((e) =>
    String(e.text ?? e.disclaimer ?? "").includes("不构成诊断建议"),
  );
  const hasWatermark = events.some((e) => e.watermark === "ai_summary=true" || e.ai_summary === true);

  if (!enabled || !url) return null;

  return (
    <Collapse
      defaultActiveKey={["live"]}
      items={[
        {
          key: "live",
          label: (
            <Space wrap>
              <Text strong>{title}</Text>
              <Tag color={connected ? "green" : "default"}>{connected ? "连接中" : "已结束"}</Tag>
              {hasDegraded ? <Tag color="orange">degraded=true</Tag> : <Tag color="blue">SSE</Tag>}
              {hasDisclaimer ? <Tag color="green">免责声明已注入</Tag> : <Tag color="red">等待免责声明</Tag>}
              {hasWatermark ? <Tag color="green">ai_summary=true</Tag> : null}
              <Button size="small" onClick={() => sourceRef.current?.close()} disabled={!connected}>
                停止接收
              </Button>
            </Space>
          ),
          children: (
            <Space direction="vertical" style={{ width: "100%" }}>
              {error ? <Alert type="warning" showIcon message={error} /> : null}
              <Paragraph style={{ whiteSpace: "pre-wrap", marginBottom: 0 }}>
                {progressiveText || "等待后端推送首个事件…"}
              </Paragraph>
            </Space>
          ),
        },
        {
          key: "events",
          label: `事件明细（${events.length}）`,
          children: (
            <List
              size="small"
              dataSource={events}
              renderItem={(item, idx) => (
                <List.Item key={`${item.event}-${idx}`}>
                  <Space direction="vertical" style={{ width: "100%" }}>
                    <Space wrap>
                      <Tag>{item.event}</Tag>
                      {item.degraded ? <Tag color="orange">degraded</Tag> : null}
                      {item.watermark ? <Tag color="green">{String(item.watermark)}</Tag> : null}
                    </Space>
                    <Text type="secondary" style={{ wordBreak: "break-all" }}>
                      {item.text ?? JSON.stringify(item)}
                    </Text>
                  </Space>
                </List.Item>
              )}
            />
          ),
        },
      ]}
    />
  );
};

export default StreamingText;
