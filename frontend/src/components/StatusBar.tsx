import type { Frame } from "../types";

export function StatusBar({ frame, wsConnected }: { frame: Frame | null; wsConnected: boolean }) {
  const lsl = frame?.status.connected ?? false;
  const battery = frame?.status.battery;
  const samples = frame?.status.samples_seen ?? 0;
  const name = frame?.status.stream_name ?? "—";

  return (
    <div className="status-bar">
      <span><span className={`dot ${wsConnected ? "good" : "bad"}`} />ws</span>
      <span><span className={`dot ${lsl ? "good" : "bad"}`} />lsl: {name}</span>
      <span>battery: {battery == null ? "—" : `${battery.toFixed(0)}%`}</span>
      <span>samples: {samples.toLocaleString()}</span>
    </div>
  );
}
