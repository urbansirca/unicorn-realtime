import { useEffect, useRef, useState } from "react";
import type { Frame } from "./types";

const WS_URL = "ws://127.0.0.1:8000/ws";

/**
 * Subscribes to the backend WebSocket and exposes the latest Frame.
 * Auto-reconnects with a fixed backoff if the connection drops.
 */
export function useStream() {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let cancelled = false;
    let retry: number | undefined;

    const open = () => {
      if (cancelled) return;
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!cancelled) retry = window.setTimeout(open, 1000);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (ev) => {
        try {
          setFrame(JSON.parse(ev.data) as Frame);
        } catch {
          /* ignore */
        }
      };
    };

    open();
    return () => {
      cancelled = true;
      if (retry) clearTimeout(retry);
      wsRef.current?.close();
    };
  }, []);

  return { frame, connected };
}
