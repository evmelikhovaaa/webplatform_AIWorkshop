"use client";

import { APP_NAME } from "@web-template/shared";
import { type CSSProperties, useMemo, useState } from "react";

type ModelParams = {
  Vpl: number;
  Vlumen1: number;
  Vlumen2: number;
  Vbladder: number;
  Qlumen: number;
  Qbladder: number;
  Qurine: number;
  MWglucose: number;
  KmreabsSGLT1: number;
  KmreabsSGLT2: number;
  Vmax_hs: number;
  Vmax_t2d: number;
  GFR: number;
  MPGinitial: number;
  kt2d: number;
  fupdapa: number;
  MWdapa: number;
  kabsdapa: number;
  Qdapa: number;
  Vprfdapa: number;
  CLdapapls: number;
  k_tr_d: number;
  KidapaSGLT2ex: number;
  KidapaSGLT1ex: number;
  fupempa: number;
  MWempa: number;
  Tlagempa: number;
  kaempa: number;
  CLempa: number;
  Vcempa: number;
  Vpempa: number;
  Qempa: number;
  VmaxreabsSGLT2hs: number;
  VmaxreabsSGLT2t2d: number;
};

type SimConfig = {
  dapaDoseMg: number;
  empaDoseMg: number;
  durationH: number;
  dtH: number;
};

type ModelState = Record<(typeof STATE_KEYS)[number], number>;
type TracePoint = {
  t: number;
  dapaPlasma: number;
  empaPlasma: number;
  ugeG: number;
};

const STATE_KEYS = [
  "Dapasc",
  "Dt1",
  "Dt2",
  "Dt3",
  "Dt4",
  "Dt5",
  "Dapacomp1",
  "Dapacomp2",
  "Dapalumen1",
  "Dapalumen2",
  "Dapabladder",
  "Dapaurine",
  "Glucoselumen1",
  "Glucoselumen2",
  "Glucosebladder",
  "UGEmmol",
  "Empalag",
  "Empagut",
  "Empacomp1",
  "Empacomp2",
  "Empalumen1",
  "Empalumen2",
  "Empabladder",
  "Empaurine",
] as const;

const DEFAULT_PARAMS: ModelParams = {
  Vpl: 3,
  Vlumen1: 0.25,
  Vlumen2: 0.25,
  Vbladder: 0.45,
  Qlumen: 1.2,
  Qbladder: 1.1,
  Qurine: 0.09,
  MWglucose: 180.16,
  KmreabsSGLT1: 2.0,
  KmreabsSGLT2: 5.0,
  Vmax_hs: 95,
  Vmax_t2d: 120,
  GFR: 6.0,
  MPGinitial: 8.5,
  kt2d: 0,
  fupdapa: 0.09,
  MWdapa: 408.87,
  kabsdapa: 1.1,
  Qdapa: 2.0,
  Vprfdapa: 13,
  CLdapapls: 0.4,
  k_tr_d: 1.8,
  KidapaSGLT2ex: 1.1,
  KidapaSGLT1ex: 1400,
  fupempa: 0.14,
  MWempa: 450.91,
  Tlagempa: 0.7,
  kaempa: 1.2,
  CLempa: 0.55,
  Vcempa: 75,
  Vpempa: 115,
  Qempa: 10,
  VmaxreabsSGLT2hs: 70,
  VmaxreabsSGLT2t2d: 82,
};

const DEFAULT_SIM: SimConfig = {
  dapaDoseMg: 10,
  empaDoseMg: 10,
  durationH: 72,
  dtH: 0.25,
};

function toVector(state: ModelState): number[] {
  return STATE_KEYS.map((key) => state[key]);
}

function fromVector(vector: number[]): ModelState {
  return STATE_KEYS.reduce((acc, key, index) => {
    acc[key] = vector[index] ?? 0;
    return acc;
  }, {} as ModelState);
}

function solveLinearSystem(matrix: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const a = matrix.map((row) => [...row]);
  const b = [...rhs];

  for (let i = 0; i < n; i += 1) {
    let pivot = i;
    for (let r = i + 1; r < n; r += 1) {
      if (Math.abs(a[r][i]) > Math.abs(a[pivot][i])) {
        pivot = r;
      }
    }
    [a[i], a[pivot]] = [a[pivot], a[i]];
    [b[i], b[pivot]] = [b[pivot], b[i]];

    const diagonal = Math.abs(a[i][i]) < 1e-12 ? 1e-12 : a[i][i];
    for (let r = i + 1; r < n; r += 1) {
      const factor = a[r][i] / diagonal;
      for (let c = i; c < n; c += 1) {
        a[r][c] -= factor * a[i][c];
      }
      b[r] -= factor * b[i];
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = b[i];
    for (let c = i + 1; c < n; c += 1) {
      sum -= a[i][c] * x[c];
    }
    const diagonal = Math.abs(a[i][i]) < 1e-12 ? 1e-12 : a[i][i];
    x[i] = sum / diagonal;
  }
  return x;
}

function numericalJacobian(y: number[], params: ModelParams): number[][] {
  const n = y.length;
  const base = toVector(derivatives(fromVector(y), params));
  const jacobian = Array.from({ length: n }, () => new Array(n).fill(0));

  for (let column = 0; column < n; column += 1) {
    const shifted = [...y];
    const epsilon = 1e-6 * (1 + Math.abs(y[column]));
    shifted[column] += epsilon;
    const shiftedF = toVector(derivatives(fromVector(shifted), params));
    for (let row = 0; row < n; row += 1) {
      jacobian[row][column] = (shiftedF[row] - base[row]) / epsilon;
    }
  }
  return jacobian;
}

function rosenbrockTripleStep(y: number[], h: number, params: ModelParams): number[] {
  const gamma = 0.5;
  const a21 = 0.5;
  const a31 = 0;
  const a32 = 1;
  const c21 = -1;
  const c31 = 0;
  const c32 = -1;
  const m1 = 1 / 6;
  const m2 = 2 / 3;
  const m3 = 1 / 6;

  const f = toVector(derivatives(fromVector(y), params));
  const jacobian = numericalJacobian(y, params);
  const size = y.length;
  const systemMatrix = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => (r === c ? 1 : 0) - gamma * h * jacobian[r][c]),
  );

  const k1 = solveLinearSystem(systemMatrix, f);
  const y2 = y.map((value, i) => value + a21 * k1[i]);
  const rhs2 = toVector(derivatives(fromVector(y2), params)).map((value, i) => value + (c21 / h) * k1[i]);
  const k2 = solveLinearSystem(systemMatrix, rhs2);

  const y3 = y.map((value, i) => value + a31 * k1[i] + a32 * k2[i]);
  const rhs3 = toVector(derivatives(fromVector(y3), params)).map(
    (value, i) => value + (c31 / h) * k1[i] + (c32 / h) * k2[i],
  );
  const k3 = solveLinearSystem(systemMatrix, rhs3);

  return y.map((value, i) => {
    const next = value + h * (m1 * k1[i] + m2 * k2[i] + m3 * k3[i]);
    return Number.isFinite(next) ? Math.max(0, next) : 0;
  });
}

function initialState(config: SimConfig, params: ModelParams): ModelState {
  const state = fromVector(new Array(STATE_KEYS.length).fill(0));
  state.Dapasc = config.dapaDoseMg / params.MWdapa;
  state.Empalag = config.empaDoseMg / params.MWempa;
  return state;
}

function derivatives(state: ModelState, p: ModelParams): ModelState {
  const kLagempa = 1 / Math.max(p.Tlagempa, 1e-6);
  const KidapaSGLT2 = p.KidapaSGLT2ex / 1e9;
  const KidapaSGLT1 = p.KidapaSGLT1ex / 1e6;

  const VmaxreabsSGLT1hs = p.Vmax_hs - p.VmaxreabsSGLT2hs;
  const VmaxreabsSGLT1t2d = p.Vmax_t2d - p.VmaxreabsSGLT2t2d;
  const VmaxSGLT1 = VmaxreabsSGLT1hs * (1 - p.kt2d) + VmaxreabsSGLT1t2d * p.kt2d;
  const VmaxSGLT2 = p.VmaxreabsSGLT2hs * (1 - p.kt2d) + p.VmaxreabsSGLT2t2d * p.kt2d;

  const Dapacomp1conc = state.Dapacomp1 / Math.max(p.Vpl, 1e-9);
  const Dapacomp2conc = state.Dapacomp2 / Math.max(p.Vprfdapa, 1e-9);
  const Dapalumen1conc = state.Dapalumen1 / Math.max(p.Vlumen1, 1e-9);
  const Dapalumen2conc = state.Dapalumen2 / Math.max(p.Vlumen2, 1e-9);
  const Dapabladderconc = state.Dapabladder / Math.max(p.Vbladder, 1e-9);

  const Empacomp1conc = state.Empacomp1 / Math.max(p.Vcempa, 1e-9);
  const Empacomp2conc = state.Empacomp2 / Math.max(p.Vpempa, 1e-9);
  const Empalumen1conc = state.Empalumen1 / Math.max(p.Vlumen1, 1e-9);
  const Empalumen2conc = state.Empalumen2 / Math.max(p.Vlumen2, 1e-9);
  const Empabladderconc = state.Empabladder / Math.max(p.Vbladder, 1e-9);

  const Glucosepls = p.MPGinitial;
  const Glucoselumen1conc = state.Glucoselumen1 / Math.max(p.Vlumen1, 1e-9);
  const Glucoselumen2conc = state.Glucoselumen2 / Math.max(p.Vlumen2, 1e-9);
  const Glucosebladderconc = state.Glucosebladder / Math.max(p.Vbladder, 1e-9);

  const reabsSGLT1dr =
    (VmaxSGLT1 * Glucoselumen2conc) / (p.KmreabsSGLT1 * (1 + Dapalumen2conc / KidapaSGLT1) + Glucoselumen2conc);
  const reabsSGLT2dr =
    (VmaxSGLT2 * Glucoselumen1conc) / (p.KmreabsSGLT2 * (1 + Dapalumen1conc / KidapaSGLT2) + Glucoselumen1conc);

  return {
    Dapasc: -p.k_tr_d * state.Dapasc,
    Dt1: p.k_tr_d * state.Dapasc - p.k_tr_d * state.Dt1,
    Dt2: p.k_tr_d * state.Dt1 - p.k_tr_d * state.Dt2,
    Dt3: p.k_tr_d * state.Dt2 - p.k_tr_d * state.Dt3,
    Dt4: p.k_tr_d * state.Dt3 - p.k_tr_d * state.Dt4,
    Dt5: p.k_tr_d * state.Dt4 - p.kabsdapa * state.Dt5,
    Dapacomp1:
      p.kabsdapa * state.Dt5 -
      p.CLdapapls * Dapacomp1conc -
      p.GFR * p.fupdapa * Dapacomp1conc -
      p.Qdapa * Dapacomp1conc +
      p.Qdapa * Dapacomp2conc,
    Dapacomp2: p.Qdapa * Dapacomp1conc - p.Qdapa * Dapacomp2conc,
    Dapalumen1: p.GFR * p.fupdapa * Dapacomp1conc - p.Qlumen * Dapalumen1conc,
    Dapalumen2: p.Qlumen * Dapalumen1conc - p.Qbladder * Dapalumen2conc,
    Dapabladder: p.Qbladder * Dapalumen2conc - Dapabladderconc * p.Qurine,
    Dapaurine: Dapabladderconc * p.Qurine,
    Glucoselumen1: Glucosepls * p.GFR - reabsSGLT2dr - p.Qlumen * Glucoselumen1conc,
    Glucoselumen2: p.Qlumen * Glucoselumen1conc - reabsSGLT1dr - p.Qbladder * Glucoselumen2conc,
    Glucosebladder: p.Qbladder * Glucoselumen2conc - p.Qurine * Glucosebladderconc,
    UGEmmol: p.Qurine * Glucosebladderconc,
    Empalag: -kLagempa * state.Empalag,
    Empagut: kLagempa * state.Empalag - p.kaempa * state.Empagut,
    Empacomp1:
      p.kaempa * state.Empagut -
      p.CLempa * Empacomp1conc -
      p.GFR * p.fupempa * Empacomp1conc -
      p.Qempa * Empacomp1conc +
      p.Qempa * Empacomp2conc,
    Empacomp2: p.Qempa * Empacomp1conc - p.Qempa * Empacomp2conc,
    Empalumen1: p.GFR * p.fupempa * Empacomp1conc - p.Qlumen * Empalumen1conc,
    Empalumen2: p.Qlumen * Empalumen1conc - p.Qbladder * Empalumen2conc,
    Empabladder: p.Qbladder * Empalumen2conc - Empabladderconc * p.Qurine,
    Empaurine: Empabladderconc * p.Qurine,
  };
}

function runSimulation(params: ModelParams, config: SimConfig): TracePoint[] {
  const trace: TracePoint[] = [];
  let t = 0;
  let y = toVector(initialState(config, params));
  const steps = Math.max(1, Math.floor(config.durationH / config.dtH));

  for (let step = 0; step <= steps; step += 1) {
    const state = fromVector(y);
    trace.push({
      t,
      dapaPlasma: state.Dapacomp1 / Math.max(params.Vpl, 1e-9),
      empaPlasma: state.Empacomp1 / Math.max(params.Vcempa, 1e-9),
      ugeG: (state.UGEmmol * params.MWglucose) / 1000,
    });
    y = rosenbrockTripleStep(y, config.dtH, params);
    t += config.dtH;
  }
  return trace;
}

function ScenarioButton({
  label,
  onClick,
}: {
  label: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      style={{
        padding: "0.45rem 0.75rem",
        borderRadius: "0.5rem",
        border: "1px solid var(--border)",
        background: "transparent",
        color: "var(--foreground)",
        cursor: "pointer",
      }}
    >
      {label}
    </button>
  );
}

export default function HomePage() {
  const [params, setParams] = useState<ModelParams>(DEFAULT_PARAMS);
  const [sim, setSim] = useState<SimConfig>(DEFAULT_SIM);
  const [selectedMetric, setSelectedMetric] = useState<keyof Omit<TracePoint, "t">>("dapaPlasma");

  const trace = useMemo(() => runSimulation(params, sim), [params, sim]);
  const maxY = useMemo(() => {
    const maxValue = trace.reduce((acc, point) => Math.max(acc, point[selectedMetric]), 0);
    return Math.max(maxValue, 1e-6);
  }, [trace, selectedMetric]);

  const polyline = useMemo(() => {
    const width = 760;
    const height = 240;
    const tMax = Math.max(sim.durationH, 1e-6);
    return trace
      .map((point) => {
        const x = (point.t / tMax) * width;
        const y = height - (point[selectedMetric] / maxY) * height;
        return `${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");
  }, [maxY, selectedMetric, sim.durationH, trace]);

  const final = trace[trace.length - 1];

  return (
    <main
      style={{
        minHeight: "100vh",
        padding: "2rem 1.25rem 3rem",
      }}
    >
      <section
        style={{
          maxWidth: "72rem",
          margin: "0 auto",
          width: "100%",
          padding: "2rem",
          borderRadius: "1rem",
          background: "var(--card)",
          border: "1px solid var(--border)",
        }}
      >
        <p
          style={{
            fontSize: "0.75rem",
            letterSpacing: "0.12em",
            textTransform: "uppercase",
            color: "var(--muted)",
            marginBottom: "0.75rem",
          }}
        >
          Client-side solver
        </p>
        <h1 style={{ fontSize: "1.7rem", fontWeight: 700, marginBottom: "0.35rem" }}>{APP_NAME}</h1>
        <p style={{ color: "var(--muted)", marginBottom: "1.2rem" }}>
          Physiological ODE explorer with a Rosenbrock triple-step integrator inspired by RxODE equations.
        </p>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
            gap: "0.75rem",
            marginBottom: "1rem",
          }}
        >
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Dapagliflozin dose (mg)</div>
            <input
              type="number"
              value={sim.dapaDoseMg}
              min={0}
              step={1}
              onChange={(event) =>
                setSim((prev) => ({ ...prev, dapaDoseMg: Number(event.target.value) || 0 }))
              }
              style={inputStyle}
            />
          </label>
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Empagliflozin dose (mg)</div>
            <input
              type="number"
              value={sim.empaDoseMg}
              min={0}
              step={1}
              onChange={(event) =>
                setSim((prev) => ({ ...prev, empaDoseMg: Number(event.target.value) || 0 }))
              }
              style={inputStyle}
            />
          </label>
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>GFR (L/h)</div>
            <input
              type="number"
              value={params.GFR}
              min={0.5}
              step={0.1}
              onChange={(event) =>
                setParams((prev) => ({ ...prev, GFR: Number(event.target.value) || 0.5 }))
              }
              style={inputStyle}
            />
          </label>
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Baseline plasma glucose (mM)</div>
            <input
              type="number"
              value={params.MPGinitial}
              min={1}
              step={0.1}
              onChange={(event) =>
                setParams((prev) => ({ ...prev, MPGinitial: Number(event.target.value) || 1 }))
              }
              style={inputStyle}
            />
          </label>
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>T2D interpolation (0-1)</div>
            <input
              type="number"
              value={params.kt2d}
              min={0}
              max={1}
              step={0.05}
              onChange={(event) =>
                setParams((prev) => ({
                  ...prev,
                  kt2d: Math.min(1, Math.max(0, Number(event.target.value) || 0)),
                }))
              }
              style={inputStyle}
            />
          </label>
          <label>
            <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Duration (h)</div>
            <input
              type="number"
              value={sim.durationH}
              min={12}
              step={12}
              onChange={(event) =>
                setSim((prev) => ({ ...prev, durationH: Math.max(12, Number(event.target.value) || 12) }))
              }
              style={inputStyle}
            />
          </label>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", marginBottom: "1rem" }}>
          <ScenarioButton
            label="Healthy baseline"
            onClick={() =>
              setParams((prev) => ({
                ...prev,
                GFR: 6.0,
                MPGinitial: 5.4,
                kt2d: 0,
              }))
            }
          />
          <ScenarioButton
            label="T2D elevated glucose"
            onClick={() =>
              setParams((prev) => ({
                ...prev,
                GFR: 5.6,
                MPGinitial: 10.8,
                kt2d: 1,
              }))
            }
          />
          <ScenarioButton
            label="Renal impairment"
            onClick={() =>
              setParams((prev) => ({
                ...prev,
                GFR: 2.8,
                MPGinitial: 9.4,
                kt2d: 1,
              }))
            }
          />
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
          {(["dapaPlasma", "empaPlasma", "ugeG"] as const).map((metric) => (
            <button
              key={metric}
              type="button"
              onClick={() => setSelectedMetric(metric)}
              style={{
                padding: "0.4rem 0.7rem",
                borderRadius: "0.5rem",
                border: "1px solid var(--border)",
                background: selectedMetric === metric ? "var(--accent)" : "transparent",
                color: "#fff",
                cursor: "pointer",
              }}
            >
              {metric === "dapaPlasma"
                ? "Dapa plasma"
                : metric === "empaPlasma"
                  ? "Empa plasma"
                  : "Cumulative UGE"}
            </button>
          ))}
        </div>

        <svg
          viewBox="0 0 760 240"
          role="img"
          aria-label="Simulation line chart"
          style={{ width: "100%", height: "auto", border: "1px solid var(--border)", borderRadius: "0.75rem" }}
        >
          <rect x={0} y={0} width={760} height={240} fill="#111927" />
          <polyline fill="none" stroke="var(--accent)" strokeWidth={2.2} points={polyline} />
        </svg>

        <div
          style={{
            marginTop: "1rem",
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
            gap: "0.75rem",
          }}
        >
          <InfoCard title="Final dapa plasma" value={`${final?.dapaPlasma.toFixed(4)} mmol/L`} />
          <InfoCard title="Final empa plasma" value={`${final?.empaPlasma.toFixed(4)} mmol/L`} />
          <InfoCard title="Final cumulative UGE" value={`${final?.ugeG.toFixed(3)} g`} />
          <InfoCard title="Integration setup" value={`Rosenbrock triple, dt=${sim.dtH}h`} />
        </div>

        <div style={{ marginTop: "1rem", color: "var(--muted)", fontSize: "0.92rem" }}>
          <p>Suggested prompts to continue polishing:</p>
          <p>
            1) “Fit model parameters to a target UGE profile.” 2) “Add confidence bands by sampling parameter ranges.”
            3) “Compare mono-therapy vs combo-therapy response.”
          </p>
        </div>
      </section>
    </main>
  );
}

function InfoCard({ title, value }: { title: string; value: string }) {
  return (
    <article
      style={{
        border: "1px solid var(--border)",
        borderRadius: "0.65rem",
        padding: "0.65rem 0.8rem",
        background: "#131d2c",
      }}
    >
      <div style={{ color: "var(--muted)", fontSize: "0.8rem", marginBottom: "0.15rem" }}>{title}</div>
      <div style={{ fontWeight: 600 }}>{value}</div>
    </article>
  );
}

const inputStyle: CSSProperties = {
  width: "100%",
  marginTop: "0.25rem",
  borderRadius: "0.5rem",
  border: "1px solid var(--border)",
  padding: "0.5rem 0.65rem",
  background: "#0f1724",
  color: "var(--foreground)",
};
