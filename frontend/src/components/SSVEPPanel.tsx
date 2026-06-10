import { useEffect, useRef, useState } from "react";
import type { Frame } from "../types";

const DEFAULT_FREQS = [7.5, 8.57, 12.0, 20.0];
const CORNERS = ["tl", "tr", "bl", "br"] as const;
const WINDOW_OPTIONS = [1, 2, 3, 4] as const;
const API = "http://127.0.0.1:8000";

async function setSSVEPWindow(window_s: number) {
  await fetch(`${API}/ssvep/window`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ window_s }),
  });
}
async function setSSVEPThreshold(threshold: number) {
  await fetch(`${API}/ssvep/threshold`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold }),
  });
}
async function setSSVEPInput(input: "clean" | "raw") {
  await fetch(`${API}/ssvep/input`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input }),
  });
}

/** 4 flickering squares pinned to the corners + CCA window + r-threshold gate. */
export function SSVEPPanel({ frame }: { frame: Frame | null }) {
  const freqs = frame?.ssvep?.freqs ?? DEFAULT_FREQS;
  const corrs = frame?.ssvep?.corrs;
  const predicted = frame?.ssvep?.predicted_freq;   // null = no selection
  const maxCorr = frame?.ssvep?.max_corr ?? 0;
  const activeWindow = frame?.ssvep_window_s ?? 4;
  const threshold = frame?.ssvep_threshold ?? 0.2;
  const inputSource = frame?.ssvep_input ?? "clean";

  // Optimistic local threshold so the slider feels responsive (server confirms next frame).
  const [pending, setPending] = useState<number | null>(null);
  const displayThreshold = pending ?? threshold;

  return (
    <div className="ssvep-panel-wrap">
      <div className="ssvep-controls">
        <span className="ssvep-controls-label">CCA window</span>
        {WINDOW_OPTIONS.map((s) => (
          <button
            key={s}
            className={`ssvep-window-btn ${Math.abs(activeWindow - s) < 0.01 ? "active" : ""}`}
            onClick={() => setSSVEPWindow(s)}
          >
            {s}s
          </button>
        ))}
        <span className="ssvep-controls-hint">
          shorter = faster response · longer = more stable correlation
        </span>
      </div>
      <div className="ssvep-controls">
        <span className="ssvep-controls-label">input</span>
        <button
          className={`ssvep-window-btn ${inputSource === "clean" ? "active" : ""}`}
          onClick={() => setSSVEPInput("clean")}
          title="Run CCA on the fully-cleaned signal (HP + ZapLine + IMU regression + ASR)"
        >
          clean
        </button>
        <button
          className={`ssvep-window-btn ${inputSource === "raw" ? "active" : ""}`}
          onClick={() => setSSVEPInput("raw")}
          title="Run CCA on the HP-only signal (no ZapLine / IMU / ASR) — diagnostic"
        >
          raw (HP only)
        </button>
        <span className="ssvep-controls-hint">
          A/B test whether the cleaning pipeline helps CCA performance.
        </span>
      </div>
      <div className="ssvep-controls">
        <span className="ssvep-controls-label">r threshold</span>
        <input
          type="range"
          min={0}
          max={0.5}
          step={0.02}
          value={displayThreshold}
          onChange={(e) => {
            const v = Number(e.target.value);
            setPending(v);
            setSSVEPThreshold(v).finally(() => setPending(null));
          }}
          className="ssvep-threshold-slider"
        />
        <span className="ssvep-threshold-val">{displayThreshold.toFixed(2)}</span>
        <span className="ssvep-controls-hint">
          max&nbsp;r&nbsp;= <strong style={{ color: maxCorr >= threshold ? "var(--good)" : "var(--text-dim)" }}>
            {maxCorr.toFixed(2)}
          </strong>
          {predicted == null && <> · no selection</>}
        </span>
      </div>
      <div className="ssvep-grid">
        {freqs.map((f, i) => (
          <FlickerCell
            key={f}
            corner={CORNERS[i % 4]}
            freq={f}
            corr={corrs?.[i]}
            selected={predicted === f}
          />
        ))}
      </div>
    </div>
  );
}

function FlickerCell({
  corner,
  freq,
  corr,
  selected,
}: {
  corner: typeof CORNERS[number];
  freq: number;
  corr?: number;
  selected: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const el = ref.current;
      if (el) {
        // time-based square-wave flicker — stable freq independent of frame rate
        const phase = ((performance.now() / 1000) * freq) % 1;
        el.style.opacity = phase < 0.5 ? "1" : "0";
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [freq]);

  // re-render the label/corr occasionally; the flicker is direct-DOM so no React tick needed
  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), 200);
    return () => clearInterval(id);
  }, []);

  return (
    <div className={`ssvep-cell ssvep-cell-${corner} ${selected ? "selected" : ""}`}>
      <div ref={ref} className="flicker" />
      <div className="ssvep-label">
        {freq.toFixed(2)} Hz
        {corr != null && <> · r={corr.toFixed(2)}</>}
      </div>
    </div>
  );
}
