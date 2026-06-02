import { useEffect, useState } from "react";
import type { Frame } from "../types";

const PRESET_LABELS: Record<string, string> = {
  ku_mi: "KU-MI · left / right",
  high_gamma: "High Gamma · rest / fists / feet",
  riemann: "Riemann (per-user) · none / left / right",
};

const API = "http://127.0.0.1:8000";

/** Motor imagery panel: preset toggle + horizontal probability bars. */
export function MIPanel({ frame }: { frame: Frame | null }) {
  const mi = frame?.mi;
  const presets = frame?.mi_presets ?? {};
  const activePreset = frame?.mi_preset ?? mi?.preset ?? "ku_mi";

  // While a swap is in flight the server is still publishing the old preset's
  // probs. Track the pending choice so the UI feels responsive.
  const [pending, setPending] = useState<string | null>(null);
  useEffect(() => {
    if (pending && activePreset === pending) setPending(null);
  }, [activePreset, pending]);

  const riemannFitted = frame?.mi_cal?.fitted ?? false;

  const switchPreset = async (preset: string) => {
    if (preset === activePreset || pending) return;
    if (preset === "riemann" && !riemannFitted) {
      alert("Run MI Calibration first — there's no fitted Riemannian classifier yet.");
      return;
    }
    setPending(preset);
    try {
      const r = await fetch(`${API}/mi/preset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset }),
      });
      const j = await r.json();
      if (!j.ok) {
        alert(j.error ?? "preset swap failed");
        setPending(null);
      }
    } catch (e) {
      console.error(e);
      setPending(null);
    }
  };

  const smooth = frame?.mi_settings?.smooth ?? false;
  const toggleSmooth = async () => {
    try {
      await fetch(`${API}/mi/settings`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smooth: !smooth }),
      });
    } catch (e) {
      console.error(e);
    }
  };

  const presetNames = Object.keys(presets);
  // Render-time choice: use the model that produced these probs (mi.classes)
  // for the bars, but show the pending preset as "selected" on the toggle.
  const classes = mi?.classes ?? presets[activePreset] ?? [];
  const probs = mi?.probs ?? [];
  const top = mi?.class;

  return (
    <div className="mi-panel">
      <div className="mi-selector">
        {presetNames.map((p) => {
          const isActive = p === activePreset;
          const isPending = p === pending;
          const unavailable = p === "riemann" && !riemannFitted;
          return (
            <button
              key={p}
              className={`mi-toggle ${isActive ? "active" : ""} ${isPending ? "pending" : ""}`}
              onClick={() => switchPreset(p)}
              disabled={!!pending}
              title={unavailable ? "Not fitted — run MI Calibration first" : undefined}
            >
              {PRESET_LABELS[p] ?? p}
              {isPending && <span className="mi-toggle-tag">loading…</span>}
              {unavailable && <span className="mi-toggle-tag">not fitted</span>}
            </button>
          );
        })}
      </div>

      <div className="mi-controls">
        <button
          className={`mi-toggle ${smooth ? "active" : ""}`}
          onClick={toggleSmooth}
          title="EMA smoothing + confidence-margin gate. Stable readout; top class only shown when it clearly leads."
        >
          smoothing + gate · {smooth ? "on" : "off"}
        </button>
        {mi?.gated && <span className="mi-gated-tag">below threshold</span>}
      </div>

      {!mi ? (
        <div className="mi-empty">waiting for window…</div>
      ) : (
        <div className="mi-rows">
          {classes.map((name, i) => {
            const p = probs[i] ?? 0;
            const isTop = name === top;
            return (
              <div key={name} className="mi-row">
                <div className={`mi-row-label ${isTop ? "top" : ""}`}>{name}</div>
                <div className="mi-row-track">
                  <div
                    className={`mi-row-fill ${isTop ? "top" : ""}`}
                    style={{ width: `${Math.max(0, Math.min(1, p)) * 100}%` }}
                  />
                </div>
                <div className={`mi-row-pct ${isTop ? "top" : ""}`}>{(p * 100).toFixed(1)}%</div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
