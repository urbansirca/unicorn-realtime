// WebSocket payload shape — must match `server.py` /ws.

export type EEGSample = number[]; // length N_EEG (8)

export interface Bandpower {
  delta: number[];
  theta: number[];
  alpha: number[];
  beta: number[];
  gamma: number[];
}

export interface Cognitive {
  engagement: number;
  theta_beta_frontal: number;
  cognitive_load: number;
  posterior_alpha: number;
}

export interface MI {
  class: string;
  probs: number[];
  preset: string;
  classes: string[];
  gated: boolean;
}

export interface MISettings {
  smooth: boolean;
}

export type MICalPhase = "idle" | "cue" | "record" | "rest" | "fitting" | "done" | "error";

export interface MIFitResult {
  cv_accuracy: number;
  per_class_accuracy: number[];
  confusion: number[][];
}

export interface MICalibration {
  active: boolean;
  phase: MICalPhase;
  phase_remaining_s: number;
  trial_idx: number;
  total_trials: number;
  current_label: string | null;
  trials_per_class: number;
  classes: string[];
  fitted: { clean: boolean; raw: boolean };
  fit_results: { clean: MIFitResult | null; raw: MIFitResult | null };
  error: string | null;
}

export type P300CalPhase = "idle" | "cue" | "flashing" | "rest" | "fitting" | "done" | "error";
export type P300RunPhase = "idle" | "flashing" | "done";

export interface P300Calibration {
  active: boolean;
  phase: P300CalPhase;
  phase_remaining_s: number;
  trial_idx: number;
  total_trials: number;
  current_target: number | null;
  flashes_received: number;
  flashes_per_trial: number;
  n_targets: number;
  fitted: boolean;
  cv_accuracy: number | null;
  target_recall: number | null;
  n_target: number;
  n_nontarget: number;
  error: string | null;
}

export interface P300Run {
  active: boolean;
  phase: P300RunPhase;
  flashes_received: number;
  flashes_per_selection: number;
  n_targets: number;
  selected_target: number | null;
  scores: number[];
}

export interface SSVEP {
  freqs: number[];
  corrs: number[];
  predicted_freq: number | null;   // null = no target cleared the threshold
  max_corr: number;
}

export interface Status {
  battery: number | null;
  samples_seen: number;
  connected: boolean;
  stream_name: string | null;
}

export interface Calibration {
  active: boolean;
  remaining_s: number;
  duration_s: number;
}

export interface Baseline {
  mean: Record<string, number>;
  std: Record<string, number>;
}

export interface Frame {
  eeg_new: EEGSample[];
  eeg_clean_new: EEGSample[];
  bandpower: Bandpower | null;
  cognitive: Cognitive | null;
  cognitive_z: Record<string, number> | null;
  baseline: Baseline | null;
  calibration: Calibration;
  asr_fitted: boolean;
  mi: MI | null;
  mi_preset: string;
  mi_presets: Record<string, string[]>;
  mi_settings: MISettings;
  mi_cal: MICalibration;
  ssvep: SSVEP | null;
  ssvep_window_s: number;
  ssvep_threshold: number;
  p300_cal: P300Calibration;
  p300_run: P300Run;
  status: Status;
  electrodes: string[];
  fs: number;
  n_eeg: number;
}
