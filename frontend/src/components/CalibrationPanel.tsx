import { useState } from "react";
import type { Frame } from "../types";

const API = "http://127.0.0.1:8000";

async function startCalibration(durationS: number) {
  await fetch(`${API}/calibrate/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ duration_s: durationS }),
  });
}
async function resetCalibration() {
  await fetch(`${API}/calibrate/reset`, { method: "POST" });
}

/** Dedicated calibration tab: explains both baselines, controls, and status. */
export function CalibrationPanel({ frame }: { frame: Frame | null }) {
  const cal = frame?.calibration;
  const hasBaseline = !!frame?.baseline;
  const asrFitted = frame?.asr_fitted ?? false;
  const [duration, setDuration] = useState(30);

  const active = cal?.active ?? false;
  const progress = active && cal
    ? 1 - cal.remaining_s / Math.max(cal.duration_s, 0.001)
    : 0;

  return (
    <div className="cal-panel">
      <section>
        <h3>What calibration does</h3>
        <p className="cal-lead">
          During a short sit-still period, the system records two baselines from
          the same EEG simultaneously:
        </p>
        <ol className="cal-list">
          <li>
            <strong>Cognitive baseline</strong> — per-metric mean and std of
            <em> engagement</em>, <em>theta/beta</em>, <em>cognitive load</em>,
            and <em>posterior alpha</em>. After this, the Cognitive tab shows
            <em> z-scores</em> against your personal baseline instead of raw
            values, so "high focus" vs "low focus" becomes interpretable.
          </li>
          <li>
            <strong>Subspace cleaner (ASR-style)</strong> — eigendecomposition
            of your clean EEG covariance. Each window thereafter is projected
            into those spatial components; any whose variance spikes (blinks,
            jaw clench, electrode pops) is attenuated back to baseline. Brain
            signal passes through; transient artifacts are suppressed.
          </li>
        </ol>
      </section>

      <section>
        <h3>How to calibrate</h3>
        <p className="cal-lead">
          Sit comfortably, <strong>eyes open</strong>, looking at a fixed point.
          Avoid blinking deliberately, jaw clenching, head movement, and
          speaking. The cleaner data you produce, the better both baselines.
        </p>
        <p className="cal-lead cal-dim">
          30 s is the practical minimum; 60 s gives a more stable subspace fit.
          Re-run any time conditions change (new session, moved the cap, etc.).
        </p>
      </section>

      <section className="cal-controls">
        {active ? (
          <div className="cal-active">
            <div className="cal-active-msg">
              calibrating… <strong>{cal!.remaining_s.toFixed(0)} s</strong> left
            </div>
            <div className="cal-progress">
              <div
                className="cal-progress-fill"
                style={{ width: `${(progress * 100).toFixed(0)}%` }}
              />
            </div>
            <div className="cal-dim">stay still — eyes open, no blinking, no jaw movement</div>
          </div>
        ) : (
          <div className="cal-controls-row">
            <label className="cal-control">
              <span>Duration</span>
              <select
                value={duration}
                onChange={(e) => setDuration(Number(e.target.value))}
              >
                <option value={30}>30 seconds</option>
                <option value={60}>60 seconds</option>
                <option value={120}>2 minutes</option>
              </select>
            </label>
            <button className="cal-btn primary" onClick={() => startCalibration(duration)}>
              Start calibration
            </button>
            {(hasBaseline || asrFitted) && (
              <button className="cal-btn" onClick={resetCalibration}>
                Reset baselines
              </button>
            )}
          </div>
        )}
      </section>

      <section className="cal-status">
        <h3>Status</h3>
        <div className="cal-status-grid">
          <StatusRow
            label="Cognitive baseline"
            ready={hasBaseline}
            readyText="set · Cognitive tab is showing z-scores"
            pendingText="not set · Cognitive tab is showing raw values"
          />
          <StatusRow
            label="ASR / subspace cleaner"
            ready={asrFitted}
            readyText="fitted · spatial artifact attenuation active"
            pendingText="not fitted · only IMU motion regression is applied"
          />
        </div>
        <p className="cal-footnote">
          IMU regression (accelerometer + gyroscope) runs every window regardless
          of calibration state — it's stateless and always on.
        </p>
      </section>
    </div>
  );
}

function StatusRow({
  label,
  ready,
  readyText,
  pendingText,
}: {
  label: string;
  ready: boolean;
  readyText: string;
  pendingText: string;
}) {
  return (
    <div className="cal-status-row">
      <span className={`cal-dot ${ready ? "good" : "bad"}`} />
      <div>
        <div className="cal-status-label">{label}</div>
        <div className="cal-status-detail">{ready ? readyText : pendingText}</div>
      </div>
    </div>
  );
}
