import type { Frame, MICalPhase } from "../types";

const API = "http://127.0.0.1:8000";

const PHASE_LABEL: Record<MICalPhase, string> = {
  idle: "Idle",
  cue: "Get ready…",
  record: "GO — imagine now",
  rest: "Rest",
  fitting: "Fitting classifier…",
  done: "Done",
  error: "Error",
};

const CUE_GLYPH: Record<string, string> = {
  none: "•",
  left: "◀",
  right: "▶",
};

const CUE_HINT: Record<string, string> = {
  none: "stay still, mind blank",
  left: "imagine squeezing your LEFT hand",
  right: "imagine squeezing your RIGHT hand",
};

export function MICalibratePanel({ frame }: { frame: Frame | null }) {
  const cal = frame?.mi_cal;
  if (!cal) return <div className="cal-dim">connecting…</div>;

  const start = async () => {
    const r = await fetch(`${API}/mi/calibrate/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trials_per_class: 20 }),
    });
    const j = await r.json();
    if (!j.ok) alert(`Could not start: ${j.error}`);
  };
  const stop = async () => {
    await fetch(`${API}/mi/calibrate/stop`, { method: "POST" });
  };

  const phase = cal.phase;
  const label = cal.current_label ?? "none";
  const showCue = cal.active && (phase === "cue" || phase === "record");
  const cueGlyph = showCue ? CUE_GLYPH[label] ?? "·" : "·";
  const cueColor =
    phase === "record" ? "var(--good)" : phase === "cue" ? "var(--warn)" : "var(--text-dim)";

  const progressPct = cal.total_trials > 0
    ? Math.min(100, (cal.trial_idx / cal.total_trials) * 100)
    : 0;

  return (
    <div className="mical-panel">
      <header className="mical-header">
        <h3>Motor Imagery Calibration</h3>
        <p className="cal-lead cal-dim">
          Records cued trials of <em>rest / left / right</em> imagery to train a
          per-user Riemannian classifier (MDM on 8–30 Hz covariances). 20 trials per
          class, ~8 minutes total. When done, select the <strong>riemann</strong> preset
          in the Motor Imagery tab.
        </p>
      </header>

      <div className="mical-stage">
        <div className="mical-cue" style={{ color: cueColor }}>
          {cueGlyph}
        </div>
        <div className="mical-phase">{PHASE_LABEL[phase]}</div>
        {cal.active && (
          <div className="mical-meta">
            <span>trial {Math.min(cal.trial_idx + 1, cal.total_trials)} / {cal.total_trials}</span>
            <span className="mical-meta-dot">•</span>
            <span className="mical-class">{label}</span>
            <span className="mical-meta-dot">•</span>
            <span>{cal.phase_remaining_s.toFixed(1)}s</span>
          </div>
        )}
        {cal.active && showCue && (
          <div className="mical-hint">{CUE_HINT[label] ?? ""}</div>
        )}
      </div>

      <div className="mical-progress">
        <div className="mical-progress-fill" style={{ width: `${progressPct}%` }} />
      </div>

      {phase === "done" && cal.fit_accuracy != null && (
        <div className="mical-result">
          ✓ classifier fitted · 5-fold CV accuracy:{" "}
          <strong>{(cal.fit_accuracy * 100).toFixed(1)}%</strong>
        </div>
      )}
      {phase === "error" && cal.error && (
        <div className="mical-error">fit failed: {cal.error}</div>
      )}
      {!cal.active && cal.fitted && phase !== "done" && (
        <div className="mical-result mical-result-dim">
          A previously-fitted classifier exists at <code>weights/riemann_mi.pkl</code>.
          Re-calibrating will overwrite it.
        </div>
      )}

      <div className="mical-controls">
        {!cal.active ? (
          <button className="cal-btn primary" onClick={start}>
            {cal.fitted ? "Re-calibrate" : "Start calibration"}
          </button>
        ) : (
          <button className="cal-btn" onClick={stop}>
            Stop
          </button>
        )}
      </div>
    </div>
  );
}
