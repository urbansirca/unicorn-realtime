import { useState, ReactNode } from "react";
import { useStream } from "./useStream";
import { StatusBar } from "./components/StatusBar";
import { EEGPlot } from "./components/EEGPlot";
import { SSVEPPanel } from "./components/SSVEPPanel";
import { BandpowerPanel } from "./components/BandpowerPanel";
import { CognitivePanel } from "./components/CognitivePanel";
import { MIPanel } from "./components/MIPanel";
import { CalibrationPanel } from "./components/CalibrationPanel";
import { MICalibratePanel } from "./components/MICalibratePanel";
import { P300Panel } from "./components/P300Panel";

type TabKey = "eeg" | "ssvep" | "mi" | "mical" | "p300" | "bandpower" | "cognitive" | "calibrate";

const TABS: { key: TabKey; label: string }[] = [
  { key: "eeg", label: "EEG" },
  { key: "ssvep", label: "SSVEP" },
  { key: "mi", label: "Motor Imagery" },
  { key: "mical", label: "MI Calibrate" },
  { key: "p300", label: "P300" },
  { key: "bandpower", label: "Bandpower" },
  { key: "cognitive", label: "Cognitive" },
  { key: "calibrate", label: "Calibrate" },
];

export default function App() {
  const { frame, connected } = useStream();
  const [tab, setTab] = useState<TabKey>("eeg");

  return (
    <div className="app">
      <StatusBar frame={frame} wsConnected={connected} />
      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.key}
            className={`tab ${tab === t.key ? "active" : ""}`}
            onClick={() => setTab(t.key)}
          >
            {t.label}
          </button>
        ))}
      </nav>
      <div className="content">
        {/* All panes stay mounted so their internal state (EEG ring buffer,
            cognitive history) survives tab switches; inactive ones are hidden. */}
        <Pane show={tab === "eeg"}><EEGPlot frame={frame} /></Pane>
        <Pane show={tab === "ssvep"}><SSVEPPanel frame={frame} /></Pane>
        <Pane show={tab === "mi"}><MIPanel frame={frame} /></Pane>
        <Pane show={tab === "mical"}><MICalibratePanel frame={frame} /></Pane>
        <Pane show={tab === "p300"}><P300Panel frame={frame} /></Pane>
        <Pane show={tab === "bandpower"}><BandpowerPanel frame={frame} /></Pane>
        <Pane show={tab === "cognitive"}><CognitivePanel frame={frame} /></Pane>
        <Pane show={tab === "calibrate"}><CalibrationPanel frame={frame} /></Pane>
      </div>
    </div>
  );
}

function Pane({ show, children }: { show: boolean; children: ReactNode }) {
  return (
    <div className="pane" style={{ display: show ? "flex" : "none" }}>
      <div className="panel-body">{children}</div>
    </div>
  );
}
