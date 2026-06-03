import { useEffect, useRef, useState } from "react";
import type { Frame } from "../types";

/**
 * Scrolling multi-channel EEG via canvas.
 *
 * Two parallel ring buffers — one for the raw stream (every WS tick, ~25 samples)
 * and one for the cleaned stream (HP + IMU + subspace, arrives in 250-sample
 * bursts once per inference). The source selector picks which to draw; overlay
 * draws both with the cleaned line in a contrasting accent color.
 */

const WINDOWS = [2, 5, 10] as const;
type Window = typeof WINDOWS[number];
type Source = "raw" | "clean" | "overlay";

const N_CH_DEFAULT = 8;
const MAX_WINDOW_SEC = 10;     // ring buffer is sized for the largest selectable window

export function EEGPlot({ frame }: { frame: Frame | null }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // ring buffers + write indices, separate for raw / clean
  const bufRawRef = useRef<Float32Array[]>([]);
  const bufCleanRef = useRef<Float32Array[]>([]);
  const writeRawRef = useRef(0);
  const writeCleanRef = useRef(0);
  const bufSizeRef = useRef(MAX_WINDOW_SEC * 250);
  const fsRef = useRef(250);
  const nChRef = useRef(N_CH_DEFAULT);
  const electrodesRef = useRef<string[]>([]);

  // Wall-clock anchor: lets the draw loop derive a smooth "render head" position
  // that advances at fs samples/sec independently of WS arrival cadence.
  // rawTotal counts samples received cumulatively (monotonic, doesn't wrap).
  const startTimeMsRef = useRef<number | null>(null);
  const rawTotalRef = useRef(0);
  const cleanTotalRef = useRef(0);
  const cleanInitedRef = useRef(false);

  const [source, setSource] = useState<Source>("raw");
  const [windowSec, setWindowSec] = useState<Window>(5);

  // Append incoming WS samples to each ring buffer.
  useEffect(() => {
    if (!frame) return;
    const fs = frame.fs;
    const nCh = frame.n_eeg;
    if (
      fs !== fsRef.current ||
      nCh !== nChRef.current ||
      bufRawRef.current.length === 0
    ) {
      fsRef.current = fs;
      nChRef.current = nCh;
      bufSizeRef.current = MAX_WINDOW_SEC * fs;
      bufRawRef.current = Array.from({ length: nCh }, () => new Float32Array(bufSizeRef.current));
      bufCleanRef.current = Array.from({ length: nCh }, () => new Float32Array(bufSizeRef.current));
      writeRawRef.current = 0;
      writeCleanRef.current = 0;
      startTimeMsRef.current = null;
      rawTotalRef.current = 0;
      cleanTotalRef.current = 0;
      cleanInitedRef.current = false;
    }
    electrodesRef.current = frame.electrodes;

    const rawNew = frame.eeg_new?.length ?? 0;
    if (rawNew > 0) {
      appendInto(bufRawRef.current, writeRawRef, bufSizeRef.current, frame.eeg_new);
      rawTotalRef.current += rawNew;
      // Anchor wall clock to data arrival; gentle EMA keeps it locked to actual
      // sample rate (resists scheduling jitter without drifting away over time).
      const idealStart = performance.now() - (rawTotalRef.current / fs) * 1000;
      startTimeMsRef.current =
        startTimeMsRef.current === null
          ? idealStart
          : startTimeMsRef.current * 0.9 + idealStart * 0.1;
    }

    const cleanNew = frame.eeg_clean_new?.length ?? 0;
    if (cleanNew > 0) {
      // Backend ships cleaned samples paired 1:1 with each raw chunk, so the
      // two streams scroll in lock-step. On the first batch we just align
      // clean's writeIdx with raw's; from there both advance by the same N.
      const size = bufSizeRef.current;
      if (!cleanInitedRef.current) {
        writeCleanRef.current = ((writeRawRef.current - cleanNew) % size + size) % size;
        cleanTotalRef.current = rawTotalRef.current - cleanNew;
        cleanInitedRef.current = true;
      }
      appendInto(bufCleanRef.current, writeCleanRef, size, frame.eeg_clean_new);
      cleanTotalRef.current += cleanNew;
    }
  }, [frame]);

  // Continuous redraw at display rate.
  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      const container = containerRef.current;
      if (!canvas || !container) {
        raf = requestAnimationFrame(draw);
        return;
      }
      const dpr = window.devicePixelRatio || 1;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
        canvas.style.width = `${w}px`;
        canvas.style.height = `${h}px`;
      }
      const ctx = canvas.getContext("2d")!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const fs = fsRef.current;
      const nCh = bufRawRef.current.length || N_CH_DEFAULT;
      const fullSize = bufSizeRef.current;
      const visibleSamples = Math.min(windowSec * fs, fullSize);
      const rowH = h / nCh;
      const electrodes = electrodesRef.current;

      // Both buffers are written at the same cadence (per chunk, ~25 samples
      // each) and clean is index-aligned with raw after the first batch — so we
      // can just use the live write positions directly. No clock-driven render
      // head, no delay, no special handling: clean scrolls exactly like raw.
      const rawHead = writeRawRef.current;
      const cleanHead = writeCleanRef.current;

      ctx.font = "11px system-ui";

      for (let ch = 0; ch < nCh; ch++) {
        const rawData = bufRawRef.current[ch];
        const cleanData = bufCleanRef.current[ch];
        if (!rawData) continue;

        // Compute stats independently for whichever buffer(s) we'll draw.
        // Each trace must be centered on its OWN mean — raw has a large DC
        // offset (~hundreds of µV) while clean is HP-filtered (≈0), so using
        // a shared mean would shoot the clean trace off-screen.
        const rawStats = source !== "clean"
          ? stats(rawData, rawHead - visibleSamples + fullSize, visibleSamples, fullSize)
          : null;
        const cleanStats = source !== "raw"
          ? stats(cleanData, cleanHead - visibleSamples + fullSize, visibleSamples, fullSize)
          : null;

        // Shared amplitude scale per row, based on the larger of the two amps
        // so both traces fit. Falls back to whichever is available.
        const amp = Math.max(rawStats?.amp ?? 1, cleanStats?.amp ?? 1);
        const scale = (rowH * 0.45) / amp;
        const yMid = ch * rowH + rowH / 2;

        // Sigma badge tracks the primary signal — raw in overlay/raw mode
        // (electrode-quality reference), clean only when source=clean.
        const badgeStd = (rawStats ?? cleanStats)!.std;

        // baseline
        ctx.strokeStyle = "#262a36";
        ctx.beginPath(); ctx.moveTo(0, yMid); ctx.lineTo(w, yMid); ctx.stroke();

        if (rawStats) {
          drawTrace(
            ctx, rawData, rawHead, visibleSamples, fullSize,
            w, yMid, rawStats.mean, scale,
            `hsl(${(ch * 47) % 360} 70% 65%)`, 1,
          );
        }
        if (cleanStats) {
          drawTrace(
            ctx, cleanData, cleanHead, visibleSamples, fullSize,
            w, yMid, cleanStats.mean, scale,
            source === "overlay" ? "rgba(230, 232, 238, 0.85)" : `hsl(${(ch * 47) % 360} 70% 75%)`,
            source === "overlay" ? 1.4 : 1,
          );
        }

        // channel label (left)
        ctx.fillStyle = "#8a90a0";
        ctx.textAlign = "left";
        const name = electrodes[ch];
        const label = name ? `${name} ${ch + 1}` : `ch${ch + 1}`;
        ctx.fillText(label, 6, ch * rowH + 12);

        // std badge (right)
        const stdColor = badgeStd > 100 ? "#ff7b7b" : badgeStd > 50 ? "#ffcc66" : "#6bd394";
        ctx.fillStyle = stdColor;
        ctx.textAlign = "right";
        ctx.fillText(`σ=${badgeStd.toFixed(0)}µV`, w - 6, ch * rowH + 12);
        ctx.textAlign = "left";
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [source, windowSec]);

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", gap: "0.5rem" }}>
      <div className="eeg-controls">
        <span className="eeg-controls-label">Source</span>
        {(["raw", "clean", "overlay"] as const).map((s) => (
          <button
            key={s}
            className={`eeg-btn ${source === s ? "active" : ""}`}
            onClick={() => setSource(s)}
          >
            {s}
          </button>
        ))}
        <span className="eeg-controls-label" style={{ marginLeft: "1rem" }}>Window</span>
        {WINDOWS.map((s) => (
          <button
            key={s}
            className={`eeg-btn ${windowSec === s ? "active" : ""}`}
            onClick={() => setWindowSec(s)}
          >
            {s}s
          </button>
        ))}
        <span className="eeg-controls-hint">
          {source === "raw" && "raw stream from the LSL outlet"}
          {source === "clean" && "HP filter → IMU regression → subspace cleaner"}
          {source === "overlay" && "raw in channel colors, cleaned in white"}
        </span>
      </div>
      <div ref={containerRef} style={{ flex: 1, minHeight: 0, width: "100%" }}>
        <canvas ref={canvasRef} />
      </div>
    </div>
  );
}

/* ---------------- helpers ---------------- */

function appendInto(
  buf: Float32Array[],
  writeRef: React.MutableRefObject<number>,
  size: number,
  samples: number[][],
) {
  let w = writeRef.current;
  for (const sample of samples) {
    for (let ch = 0; ch < buf.length && ch < sample.length; ch++) {
      buf[ch][w] = sample[ch];
    }
    w = (w + 1) % size;
  }
  writeRef.current = w;
}

function stats(data: Float32Array, start: number, n: number, size: number) {
  let mean = 0;
  for (let i = 0; i < n; i++) mean += data[(start + i + size) % size];
  mean /= n;
  let sumSq = 0;
  let amp = 1;
  for (let i = 0; i < n; i++) {
    const d = data[(start + i + size) % size] - mean;
    sumSq += d * d;
    const a = Math.abs(d);
    if (a > amp) amp = a;
  }
  return { mean, std: Math.sqrt(sumSq / n), amp };
}

function drawTrace(
  ctx: CanvasRenderingContext2D,
  data: Float32Array,
  writeIdx: number,
  visible: number,
  size: number,
  w: number,
  yMid: number,
  mean: number,
  scale: number,
  color: string,
  lineWidth: number,
) {
  const start = writeIdx - visible + size;
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  for (let i = 0; i < visible; i++) {
    const idx = (start + i + size) % size;
    const x = (i / (visible - 1)) * w;
    const y = yMid - (data[idx] - mean) * scale;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}
