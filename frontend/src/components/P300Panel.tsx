import { useEffect, useRef, useState } from "react";
import type { Frame, P300CalPhase } from "../types";

const API = "http://127.0.0.1:8000";
const N_TARGETS = 4;

// Flash schedule (frontend-authoritative). 100 ms ON, 150 ms OFF → 250 ms
// stim-to-stim. Slower than the EEG hardware can keep up with, but fast
// enough to feel responsive.
const FLASH_ON_MS = 100;
const FLASH_GAP_MS = 150;
const FLASH_PERIOD_MS = FLASH_ON_MS + FLASH_GAP_MS;

const CAL_PHASE_LABEL: Record<P300CalPhase, string> = {
  idle: "Idle",
  cue: "Look at the highlighted target",
  flashing: "Stay focused — don't move your eyes",
  rest: "Rest",
  fitting: "Fitting classifier…",
  done: "Done",
  error: "Error",
};

const TRIALS_PRESETS: { n: number; label: string }[] = [
  { n: 1, label: "1 · ~30s · smoke test" },
  { n: 2, label: "2 · ~1 min · quick" },
  { n: 4, label: "4 · ~2 min · normal" },
  { n: 6, label: "6 · ~3 min · full" },
];

const ROUNDS_OPTIONS = [3, 5, 8] as const;

async function postStim(target_id: number) {
  return fetch(`${API}/p300/stim`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_id }),
  });
}

async function calStart(trials_per_target: number) {
  const r = await fetch(`${API}/p300/calibrate/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ trials_per_target }),
  });
  return r.json();
}
async function calStop() {
  await fetch(`${API}/p300/calibrate/stop`, { method: "POST" });
}
async function calReset() {
  await fetch(`${API}/p300/calibrate/reset`, { method: "POST" });
}
async function runStart(rounds: number) {
  const r = await fetch(`${API}/p300/run/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rounds }),
  });
  return r.json();
}
async function runStop() {
  await fetch(`${API}/p300/run/stop`, { method: "POST" });
}

export function P300Panel({ frame }: { frame: Frame | null }) {
  const cal = frame?.p300_cal;
  const run = frame?.p300_run;
  const [trialsPerTarget, setTrialsPerTarget] = useState(2);
  const [rounds, setRounds] = useState(5);

  // Flashing schedule: when either cal or run is in "flashing" phase, pick a
  // random target from the current round's remaining set, POST it, and visually
  // highlight it for FLASH_ON_MS. Each round = N_TARGETS flashes, all targets
  // exactly once. We do not pre-plan the schedule on the server — frontend is
  // the source of truth for what flashed when (the server stamps arrival time).
  const flashing =
    (cal?.active && cal?.phase === "flashing") ||
    (run?.active && run?.phase === "flashing");

  const [flashed, setFlashed] = useState<number | null>(null);
  const roundDeckRef = useRef<number[]>([]);
  const timerRef = useRef<number | null>(null);
  const onRef = useRef<number | null>(null);

  useEffect(() => {
    if (!flashing) {
      if (timerRef.current != null) window.clearTimeout(timerRef.current);
      if (onRef.current != null) window.clearTimeout(onRef.current);
      setFlashed(null);
      roundDeckRef.current = [];
      return;
    }
    let cancelled = false;

    const tick = () => {
      if (cancelled) return;
      if (roundDeckRef.current.length === 0) {
        const deck = [0, 1, 2, 3];
        for (let i = deck.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [deck[i], deck[j]] = [deck[j], deck[i]];
        }
        roundDeckRef.current = deck;
      }
      const next = roundDeckRef.current.shift()!;
      setFlashed(next);
      postStim(next).catch(() => { /* network blip; skip this flash */ });
      onRef.current = window.setTimeout(() => setFlashed(null), FLASH_ON_MS);
      timerRef.current = window.setTimeout(tick, FLASH_PERIOD_MS);
    };
    timerRef.current = window.setTimeout(tick, FLASH_PERIOD_MS);

    return () => {
      cancelled = true;
      if (timerRef.current != null) window.clearTimeout(timerRef.current);
      if (onRef.current != null) window.clearTimeout(onRef.current);
    };
  }, [flashing]);

  if (!cal || !run) return <div className="cal-dim">connecting…</div>;

  const cueTarget = cal.active && cal.phase === "cue" ? cal.current_target : null;
  const selected = run.phase === "done" ? run.selected_target : null;

  const calProgress = cal.total_trials > 0
    ? Math.min(100, (cal.trial_idx / cal.total_trials) * 100)
    : 0;
  const runProgress = run.flashes_per_selection > 0
    ? Math.min(100, (run.flashes_received / run.flashes_per_selection) * 100)
    : 0;

  return (
    <div className="p300-panel">
      <header className="mical-header">
        <h3>P300 4-button selector</h3>
        <p className="cal-lead cal-dim">
          Attend to one button. All four flash one at a time in random order;
          the attended one evokes a P300 (~300 ms post-flash, max at Cz/Pz).
          Calibration trains a shrinkage-LDA on labeled epochs. Selection mode
          sums the LDA score across every flash per target and picks the
          highest. <strong>Don't move your eyes during flashing.</strong>
        </p>
      </header>

      {/* The grid: 4 buttons arranged 2×2 */}
      <div className="p300-grid">
        {[0, 1, 2, 3].map((i) => {
          const isCue = cueTarget === i;
          const isFlash = flashed === i;
          const isSelected = selected === i;
          return (
            <div
              key={i}
              className={[
                "p300-cell",
                isFlash ? "flash" : "",
                isCue ? "cue" : "",
                isSelected ? "selected" : "",
              ].join(" ")}
            >
              <div className="p300-cell-id">{i + 1}</div>
              {run.scores.length > 0 && (
                <div className="p300-cell-score">
                  {run.scores[i]?.toFixed(2) ?? "—"}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Status line */}
      <div className="p300-status">
        {cal.active && (
          <>
            <span>{CAL_PHASE_LABEL[cal.phase]}</span>
            <span className="mical-meta-dot">•</span>
            <span>trial {Math.min(cal.trial_idx + 1, cal.total_trials)} / {cal.total_trials}</span>
            {cal.phase === "flashing" && (
              <>
                <span className="mical-meta-dot">•</span>
                <span>{cal.flashes_received} / {cal.flashes_per_trial} flashes</span>
              </>
            )}
            {(cal.phase === "cue" || cal.phase === "rest") && (
              <>
                <span className="mical-meta-dot">•</span>
                <span>{cal.phase_remaining_s.toFixed(1)}s</span>
              </>
            )}
          </>
        )}
        {!cal.active && run.active && (
          <>
            <span>Selecting…</span>
            <span className="mical-meta-dot">•</span>
            <span>{run.flashes_received} / {run.flashes_per_selection} flashes</span>
          </>
        )}
        {!cal.active && !run.active && run.phase === "done" && run.selected_target != null && (
          <span>Selected target: <strong>{run.selected_target + 1}</strong></span>
        )}
        {!cal.active && !run.active && run.phase !== "done" && cal.fitted && (
          <span className="cal-dim">classifier ready · CV acc {cal.cv_accuracy != null ? (cal.cv_accuracy * 100).toFixed(1) + "%" : "—"}</span>
        )}
        {!cal.active && !run.active && !cal.fitted && (
          <span className="cal-dim">no classifier on disk · calibrate first</span>
        )}
      </div>

      <div className="mical-progress">
        <div
          className="mical-progress-fill"
          style={{ width: `${cal.active ? calProgress : runProgress}%` }}
        />
      </div>

      {cal.phase === "done" && cal.cv_accuracy != null && (
        <div className="p300-results">
          <div><strong>5-fold CV accuracy</strong>: {(cal.cv_accuracy * 100).toFixed(1)}%</div>
          <div><strong>Target recall</strong>: {((cal.target_recall ?? 0) * 100).toFixed(1)}%</div>
          <div className="cal-dim">
            ({cal.n_target} target epochs, {cal.n_nontarget} non-target — chance accuracy ≈ 75%)
          </div>
        </div>
      )}
      {cal.phase === "error" && cal.error && (
        <div className="mical-error">fit failed: {cal.error}</div>
      )}

      {!cal.active && !run.active && (
        <div className="p300-controls">
          <div className="mical-trials-selector">
            <span className="mical-trials-label">cal · trials / target</span>
            {TRIALS_PRESETS.map((p) => (
              <button
                key={p.n}
                className={`mi-toggle ${trialsPerTarget === p.n ? "active" : ""}`}
                onClick={() => setTrialsPerTarget(p.n)}
                type="button"
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="mical-trials-selector">
            <span className="mical-trials-label">run · rounds / selection</span>
            {ROUNDS_OPTIONS.map((r) => (
              <button
                key={r}
                className={`mi-toggle ${rounds === r ? "active" : ""}`}
                onClick={() => setRounds(r)}
                type="button"
              >
                {r}
              </button>
            ))}
          </div>
          <div className="mical-controls">
            <button
              className="cal-btn primary"
              onClick={async () => {
                const j = await calStart(trialsPerTarget);
                if (!j.ok) alert(`Could not start cal: ${j.error}`);
              }}
            >
              {cal.fitted ? "Re-calibrate" : "Start calibration"}
              {" "}({trialsPerTarget * N_TARGETS} trials)
            </button>
            <button
              className="cal-btn"
              disabled={!cal.fitted}
              onClick={async () => {
                const j = await runStart(rounds);
                if (!j.ok) alert(`Could not start run: ${j.error}`);
              }}
            >
              Start selection ({rounds * N_TARGETS} flashes)
            </button>
            {cal.fitted && (
              <button className="cal-btn" onClick={calReset}>
                Reset classifier
              </button>
            )}
          </div>
        </div>
      )}

      {(cal.active || run.active) && (
        <div className="mical-controls">
          <button className="cal-btn" onClick={cal.active ? calStop : runStop}>
            Stop
          </button>
        </div>
      )}
    </div>
  );
}
