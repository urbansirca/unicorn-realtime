import { useEffect, useRef, useState } from "react";
import type { Frame } from "../types";

const DEFAULT_FREQS = [7.5, 8.57, 12.0, 15.0];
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

/** 4 flickering squares pinned to the corners + a CCA-window length selector. */
export function SSVEPPanel({ frame }: { frame: Frame | null }) {
  const freqs = frame?.ssvep?.freqs ?? DEFAULT_FREQS;
  const corrs = frame?.ssvep?.corrs;
  const predicted = frame?.ssvep?.predicted_freq;
  const activeWindow = frame?.ssvep_window_s ?? 4;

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
