import { useState } from "react";
import type { Frame, MICalPhase, MIFitResult } from "../types";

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

// Trial budget options. Each option ≈ N × 3 classes × 8 s.
const TRIALS_PRESETS: { n: number; label: string }[] = [
  { n: 3,  label: "3 · ~1 min · smoke test" },
  { n: 5,  label: "5 · ~2 min · quick" },
  { n: 10, label: "10 · ~4 min" },
  { n: 20, label: "20 · ~8 min · full" },
];

export function MICalibratePanel({ frame }: { frame: Frame | null }) {
  const cal = frame?.mi_cal;
  const [trialsPerClass, setTrialsPerClass] = useState<number>(20);
  if (!cal) return <div className="cal-dim">connecting…</div>;

  const start = async () => {
    const r = await fetch(`${API}/mi/calibrate/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trials_per_class: trialsPerClass }),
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
          Records cued trials of <em>rest / left / right</em> imagery and fits TWO
          MDM classifiers — one on the fully-cleaned signal (HP + IMU regression +
          subspace) and one on HP-only raw — so you can compare CV accuracy and pick
          the preset (<strong>riemann_clean</strong> or <strong>riemann_raw</strong>)
          that generalizes better. 20 trials per class, ~8 minutes total.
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

      {phase === "done" && (cal.fit_results.clean || cal.fit_results.raw) && (
        <div className="mical-results-grid">
          <FitResultCard
            title="riemann_clean"
            subtitle="HP + IMU regression + subspace"
            result={cal.fit_results.clean}
            classes={cal.classes}
          />
          <FitResultCard
            title="riemann_raw"
            subtitle="HP-only · skips IMU + subspace"
            result={cal.fit_results.raw}
            classes={cal.classes}
          />
        </div>
      )}
      {phase === "error" && cal.error && (
        <div className="mical-error">fit failed: {cal.error}</div>
      )}
      {!cal.active && (cal.fitted.clean || cal.fitted.raw) && phase !== "done" && (
        <div className="mical-result mical-result-dim">
          Previously-fitted classifier{(cal.fitted.clean && cal.fitted.raw) ? "s exist" : " exists"} on disk
          ({cal.fitted.clean && <code>riemann_mi_clean.pkl</code>}
          {cal.fitted.clean && cal.fitted.raw && ", "}
          {cal.fitted.raw && <code>riemann_mi_raw.pkl</code>}).
          Re-calibrating overwrites them.
        </div>
      )}

      {!cal.active && (
        <div className="mical-trials-selector">
          <span className="mical-trials-label">trials / class</span>
          {TRIALS_PRESETS.map((p) => (
            <button
              key={p.n}
              className={`mi-toggle ${trialsPerClass === p.n ? "active" : ""}`}
              onClick={() => setTrialsPerClass(p.n)}
              type="button"
            >
              {p.label}
            </button>
          ))}
        </div>
      )}

      <div className="mical-controls">
        {!cal.active ? (
          <button className="cal-btn primary" onClick={start}>
            {(cal.fitted.clean || cal.fitted.raw) ? "Re-calibrate" : "Start calibration"}
            {" "}({trialsPerClass}×{cal.classes.length} trials)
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


function FitResultCard({
  title,
  subtitle,
  result,
  classes,
}: {
  title: string;
  subtitle: string;
  result: MIFitResult | null;
  classes: string[];
}) {
  if (!result) {
    return (
      <div className="mical-fit-card mical-fit-card-dim">
        <div className="mical-fit-title">{title}</div>
        <div className="mical-fit-sub">{subtitle}</div>
        <div className="mical-fit-empty">fit unavailable</div>
      </div>
    );
  }
  const cv = result.cv_accuracy;
  const chance = 1 / classes.length;
  // Good = >= chance + 15%, OK = above chance, otherwise warn.
  const tone =
    cv >= chance + 0.15 ? "good" : cv > chance + 0.03 ? "ok" : "warn";
  return (
    <div className={`mical-fit-card mical-fit-${tone}`}>
      <div className="mical-fit-title">{title}</div>
      <div className="mical-fit-sub">{subtitle}</div>
      <div className="mical-fit-acc">
        <span className="mical-fit-acc-val">{(cv * 100).toFixed(1)}%</span>
        <span className="mical-fit-acc-tag">5-fold CV</span>
      </div>
      <div className="mical-fit-perclass">
        {classes.map((c, i) => (
          <div key={c} className="mical-fit-perclass-row">
            <span className="mical-fit-perclass-label">{c}</span>
            <div className="mical-fit-perclass-track">
              <div
                className="mical-fit-perclass-fill"
                style={{ width: `${(result.per_class_accuracy[i] ?? 0) * 100}%` }}
              />
            </div>
            <span className="mical-fit-perclass-pct">
              {((result.per_class_accuracy[i] ?? 0) * 100).toFixed(0)}%
            </span>
          </div>
        ))}
      </div>
      <details className="mical-fit-confusion">
        <summary>confusion matrix (rows=true, cols=pred)</summary>
        <table>
          <thead>
            <tr>
              <th></th>
              {classes.map((c) => <th key={c}>{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {result.confusion.map((row, i) => (
              <tr key={i}>
                <th>{classes[i]}</th>
                {row.map((v, j) => (
                  <td key={j} className={i === j ? "diag" : ""}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
