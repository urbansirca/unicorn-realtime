import { useEffect, useRef } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, ReferenceLine,
} from "recharts";
import type { Frame } from "../types";

const HISTORY = 60;            // ~60 windows (~1 minute at 1 Hz)
const API = "http://127.0.0.1:8000";

async function setCognitiveInput(input: "clean" | "raw") {
  await fetch(`${API}/cognitive/input`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input }),
  });
}

// Display metadata for each cognitive metric. `key` matches the JSON key from
// modules/bandpower.py::cognitive_metrics; `label` is what users see; `desc`
// shows up on hover (legend tooltip).
type MetricKey = "engagement" | "theta_beta_frontal" | "cognitive_load" | "posterior_alpha";

const METRICS: Record<MetricKey, { label: string; color: string; desc: string }> = {
  engagement: {
    label: "Focus / Engagement",
    color: "#7cdaff",
    desc:
      "Pope engagement index — β / (α + θ) averaged across all channels. " +
      "Higher = more engaged / alert. Rises with concentration, drops when zoning out.",
  },
  theta_beta_frontal: {
    label: "Inattention (TBR)",
    color: "#ffcc66",
    desc:
      "Frontal Theta/Beta Ratio at Fz — slow brain rhythms over fast ones. " +
      "Higher = less attentive. Classic ADHD-research marker; inverse of focus.",
  },
  cognitive_load: {
    label: "Mental Workload",
    color: "#ff7b7b",
    desc:
      "Frontal θ (Fz) divided by parietal α (Pz). Theta rises and alpha drops with " +
      "working-memory effort, so the ratio is doubly sensitive — higher = harder mental work.",
  },
  posterior_alpha: {
    label: "Relaxation (α)",
    color: "#6bd394",
    desc:
      "Alpha power at PO7 / Oz / PO8. Posterior alpha spikes when eyes close (Berger " +
      "effect) — higher = more relaxed / visually disengaged.",
  },
};

const METRIC_KEYS = Object.keys(METRICS) as MetricKey[];

/** Rolling line chart of cognitive metrics. Switches to z-scores once calibrated.
 *  All calibration controls live in the Calibrate tab. */
export function CognitivePanel({ frame }: { frame: Frame | null }) {
  const historyRef = useRef<Record<string, number>[]>([]);
  const lastSeenRef = useRef<Record<string, number> | null>(null);
  const hasBaseline = !!frame?.baseline;
  const inputSource = frame?.cognitive_input ?? "clean";

  // Reset history whenever the mode or input source flips, so the chart
  // doesn't mix incompatible scales / signal domains.
  useEffect(() => {
    historyRef.current = [];
    lastSeenRef.current = null;
  }, [hasBaseline, inputSource]);

  useEffect(() => {
    if (!frame) return;
    const src = hasBaseline ? frame.cognitive_z : frame.cognitive;
    if (!src || src === lastSeenRef.current) return;
    lastSeenRef.current = src;
    historyRef.current.push(src as Record<string, number>);
    if (historyRef.current.length > HISTORY) historyRef.current.shift();
  }, [frame, hasBaseline]);

  const data = historyRef.current.map((d, i) => ({ ...d, t: i }));

  const controls = (
    <div className="ssvep-controls" style={{ marginBottom: 4 }}>
      <span className="ssvep-controls-label">input</span>
      <button
        className={`ssvep-window-btn ${inputSource === "clean" ? "active" : ""}`}
        onClick={() => setCognitiveInput("clean")}
        title="Compute bandpower / cognitive metrics on the fully-cleaned signal (HP + ZapLine + IMU regression + ASR)"
      >
        clean
      </button>
      <button
        className={`ssvep-window-btn ${inputSource === "raw" ? "active" : ""}`}
        onClick={() => setCognitiveInput("raw")}
        title="Use HP-only signal (no ZapLine / IMU / ASR) — diagnostic"
      >
        raw (HP only)
      </button>
      <span className="ssvep-controls-hint">
        Switching resets the chart since the two domains aren't directly comparable.
      </span>
    </div>
  );

  if (data.length === 0) {
    return (
      <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
        {controls}
        <div style={{ color: "#8a90a0", fontSize: 12, padding: 8 }}>
          waiting for window... {!hasBaseline && "(calibrate from the Calibrate tab to switch to z-scores)"}
        </div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      {controls}
      <div style={{ flex: 1, minHeight: 0 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 8, left: -10, bottom: 0 }}>
        <XAxis dataKey="t" stroke="#8a90a0" fontSize={11} />
        <YAxis
          stroke="#8a90a0"
          fontSize={11}
          domain={hasBaseline ? [-3, 3] : ["auto", "auto"]}
          allowDataOverflow={hasBaseline}
        />
        <Tooltip
          contentStyle={{ background: "#161821", border: "1px solid #262a36", fontSize: 12 }}
          labelStyle={{ color: "#e6e8ee" }}
          formatter={(value: number, key: string) => [
            value.toFixed(2),
            METRICS[key as MetricKey]?.label ?? key,
          ]}
        />
        {hasBaseline && <ReferenceLine y={0} stroke="#444" strokeDasharray="3 3" />}
        <Legend content={<CognitiveLegend />} />
        {METRIC_KEYS.map((k) => (
          <Line
            key={k}
            type="monotone"
            dataKey={k}
            name={METRICS[k].label}
            stroke={METRICS[k].color}
            dot={false}
            isAnimationActive={false}
          />
        ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

/** Custom legend — labels are descriptive and hovering reveals the full explanation. */
function CognitiveLegend() {
  return (
    <div className="cog-legend">
      {METRIC_KEYS.map((k) => (
        <div key={k} className="cog-legend-item">
          <span className="cog-legend-dot" style={{ background: METRICS[k].color }} />
          <span className="cog-legend-label">{METRICS[k].label}</span>
          <div className="cog-tooltip">
            <div className="cog-tooltip-title">{METRICS[k].label}</div>
            <div className="cog-tooltip-body">{METRICS[k].desc}</div>
          </div>
        </div>
      ))}
    </div>
  );
}
