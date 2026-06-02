import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import type { Frame } from "../types";

/** Mean bandpower per band, averaged across channels. */
export function BandpowerPanel({ frame }: { frame: Frame | null }) {
  const bp = frame?.bandpower;
  const data = bp
    ? Object.entries(bp).map(([band, perCh]) => ({
        band,
        power: perCh.reduce((a, b) => a + b, 0) / perCh.length,
      }))
    : [];

  if (!bp) return <Placeholder label="waiting for window..." />;

  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 8, left: -10, bottom: 0 }}>
        <XAxis dataKey="band" stroke="#8a90a0" fontSize={11} />
        <YAxis stroke="#8a90a0" fontSize={11} tickFormatter={(v) => v.toFixed(0)} />
        <Tooltip
          contentStyle={{ background: "#161821", border: "1px solid #262a36", fontSize: 12 }}
          labelStyle={{ color: "#e6e8ee" }}
        />
        <Bar dataKey="power" fill="#7cdaff" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

function Placeholder({ label }: { label: string }) {
  return (
    <div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "100%", color: "#8a90a0", fontSize: 12 }}>
      {label}
    </div>
  );
}
