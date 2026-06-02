import { useEffect, useRef } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, ReferenceLine,
} from "recharts";
import type { Frame } from "../types";

const HISTORY = 60;            // ~60 windows (~1 minute at 1 Hz)

/** Rolling line chart of cognitive metrics. Switches to z-scores once calibrated.
 *  All calibration controls live in the Calibrate tab. */
export function CognitivePanel({ frame }: { frame: Frame | null }) {
  const historyRef = useRef<Record<string, number>[]>([]);
  const lastSeenRef = useRef<Record<string, number> | null>(null);
  const hasBaseline = !!frame?.baseline;

  // Reset history whenever the mode flips (raw <-> z-score), so the chart
  // doesn't mix incompatible scales.
  useEffect(() => {
    historyRef.current = [];
    lastSeenRef.current = null;
  }, [hasBaseline]);

  useEffect(() => {
    if (!frame) return;
    const src = hasBaseline ? frame.cognitive_z : frame.cognitive;
    if (!src || src === lastSeenRef.current) return;
    lastSeenRef.current = src;
    historyRef.current.push(src as Record<string, number>);
    if (historyRef.current.length > HISTORY) historyRef.current.shift();
  }, [frame, hasBaseline]);

  const data = historyRef.current.map((d, i) => ({ ...d, t: i }));

  if (data.length === 0) {
    return (
      <div style={{ color: "#8a90a0", fontSize: 12, padding: 8 }}>
        waiting for window... {!hasBaseline && "(calibrate from the Calibrate tab to switch to z-scores)"}
      </div>
    );
  }

  return (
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
        />
        {hasBaseline && <ReferenceLine y={0} stroke="#444" strokeDasharray="3 3" />}
        <Legend wrapperStyle={{ fontSize: 10 }} />
        <Line type="monotone" dataKey="engagement"         stroke="#7cdaff" dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="theta_beta_frontal" stroke="#ffcc66" dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="cognitive_load"     stroke="#ff7b7b" dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="posterior_alpha"    stroke="#6bd394" dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
