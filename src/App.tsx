import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, Moon, RefreshCw, Sun, Upload } from 'lucide-react';

import configPy from '../config.py?raw';
import dashboardPy from '../dashboard.py?raw';
import envExample from '../.env.example?raw';
import jalankanBat from '../jalankan_semua.bat?raw';
import latihTerusPy from '../latih_terus.py?raw';
import predictLoopPy from '../predict_loop.py?raw';
import readmeMd from '../README.md?raw';
import requirementsTxt from '../requirements.txt?raw';
import secretsExample from '../.streamlit/secrets.toml.example?raw';
import simulasiPy from '../simulasi.py?raw';
import streamlitConfigToml from '../.streamlit/config.toml?raw';

const FIREBASE_BASE = 'https://amonia-projet-ta-default-rtdb.asia-southeast1.firebasedatabase.app';
const BATAS_WASPADA = 0.05;
const BATAS_BAHAYA = 0.2;

type TabKey = 'pantau' | 'berkas' | 'panduan';
type RangeKey = '6h' | '24h' | 'all';

interface SensorRow {
  idData: string;
  ts: number;
  waktuAsli: string;
  waktuLabel: string;
  nh3: number | null;
  nh3Ppm: number | null;
  suhu: number | null;
  ph: number | null;
  status: string;
  phSensor: boolean | null;
  suhuSensor: boolean | null;
  tan: number | null;
}

interface PredRow {
  targetTs: number;
  waktuTarget: string;
  menitKeDepan: number;
  prediksi: number;
  naif: number;
  aktual: number | null;
}

interface ProjectFile {
  name: string;
  role: string;
  content: string;
}

const PROJECT_FILES: ProjectFile[] = [
  { name: 'dashboard.py', role: 'Dasbor Streamlit lokal & Streamlit Cloud', content: dashboardPy },
  { name: 'predict_loop.py', role: 'Loop inferensi 5 menitan ke SQLite & sync Firebase', content: predictLoopPy },
  { name: 'latih_terus.py', role: 'Training hybrid FEDformer + DLinear berkelanjutan (PENGATURAN terhubung ke config)', content: latihTerusPy },
  { name: 'config.py', role: 'Konfigurasi terpusat ambang NH3, path, dan Firebase', content: configPy },
  { name: 'simulasi.py', role: 'Simulasi dipercepat di folder sim/', content: simulasiPy },
  { name: 'jalankan_semua.bat', role: 'Peluncur 3 proses di Conda fedformer Windows', content: jalankanBat },
  { name: 'requirements.txt', role: 'Daftar dependensi Python', content: requirementsTxt },
  { name: '.env.example', role: 'Template variabel lingkungan lokal', content: envExample },
  { name: '.streamlit/config.toml', role: 'Tema dark mode bawaan Streamlit', content: streamlitConfigToml },
  { name: '.streamlit/secrets.toml.example', role: 'Template Secrets untuk Streamlit Community Cloud', content: secretsExample },
  { name: 'README.md', role: 'Panduan instalasi, Task Scheduler, dan publish GitHub/Streamlit', content: readmeMd },
];

function parseTimeMs(raw: unknown): number | null {
  if (raw === null || raw === undefined || raw === '') return null;
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return Math.abs(raw) > 1e11 ? raw : raw * 1000;
  }
  const s = String(raw).trim();
  if (/^\d+(\.\d+)?$/.test(s)) {
    const n = Number(s);
    return Math.abs(n) > 1e11 ? n : n * 1000;
  }
  const iso = s.includes(' ') && !s.includes('T') ? s.replace(' ', 'T') : s;
  const d = Date.parse(iso);
  return Number.isFinite(d) ? d : null;
}

function toNum(v: unknown): number | null {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function toBool(v: unknown): boolean | null {
  if (typeof v === 'boolean') return v;
  if (v === 'true' || v === 'True' || v === 1) return true;
  if (v === 'false' || v === 'False' || v === 0) return false;
  return null;
}

function formatWib(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function formatAxis(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getDate())}-${pad(d.getMonth() + 1)} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function parseCsvText(text: string): SensorRow[] {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return [];
  const header = lines[0].split(',').map((h) => h.trim().replace(/^"|"$/g, ''));
  const idxWaktu = header.indexOf('waktu');
  const idxNh3 = header.indexOf('nh3_mgl');
  const idxNh3Ppm = header.indexOf('nh3_ppm');
  const idxSuhu = header.indexOf('suhu') >= 0 ? header.indexOf('suhu') : header.indexOf('suhu_c');
  const idxPh = header.indexOf('ph');
  const idxStatus = header.indexOf('status') >= 0 ? header.indexOf('status') : header.indexOf('catatan');
  const idxPhS = header.indexOf('ph_sensor');
  const idxSuhuS = header.indexOf('suhu_sensor');
  const idxTan = header.indexOf('tan');

  if (idxWaktu === -1 || idxNh3 === -1) {
    throw new Error('CSV wajib memiliki kolom "waktu" dan "nh3_mgl".');
  }

  const out: SensorRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map((c) => c.trim().replace(/^"|"$/g, ''));
    const ts = parseTimeMs(cols[idxWaktu]);
    if (ts === null) continue;
    const rounded = Math.round(ts / 300000) * 300000;
    out.push({
      idData: `csv-${i}`,
      ts: rounded,
      waktuAsli: cols[idxWaktu] || formatWib(ts),
      waktuLabel: formatAxis(rounded),
      nh3: toNum(cols[idxNh3]),
      nh3Ppm: idxNh3Ppm >= 0 ? toNum(cols[idxNh3Ppm]) : null,
      suhu: idxSuhu >= 0 ? toNum(cols[idxSuhu]) : null,
      ph: idxPh >= 0 ? toNum(cols[idxPh]) : null,
      status: idxStatus >= 0 ? cols[idxStatus] || '' : '',
      phSensor: idxPhS >= 0 ? toBool(cols[idxPhS]) : null,
      suhuSensor: idxSuhuS >= 0 ? toBool(cols[idxSuhuS]) : null,
      tan: idxTan >= 0 ? toNum(cols[idxTan]) : null,
    });
  }
  out.sort((a, b) => a.ts - b.ts);
  return out;
}

function zonaText(nh3: number | null): { label: string; colorClass: string } {
  if (nh3 === null) return { label: 'Tidak ada data', colorClass: 'text-slate-500 dark:text-slate-400' };
  if (nh3 >= BATAS_BAHAYA) return { label: 'Bahaya (>= 0.20 mg/L)', colorClass: 'text-rose-600 dark:text-rose-400' };
  if (nh3 >= BATAS_WASPADA) return { label: 'Waspada (>= 0.05 mg/L)', colorClass: 'text-amber-600 dark:text-amber-400' };
  return { label: 'Aman (< 0.05 mg/L)', colorClass: 'text-emerald-600 dark:text-emerald-400' };
}

interface TestMetricRow {
  Model: string;
  'MAE (mg/L)': number;
  MSE?: number | null;
  'RMSE (mg/L)'?: number | null;
  'MAPE (%)'?: number | null;
  R2?: number | null;
  'Perbaikan vs Naif (%)'?: number | null;
  'MAE +30m (mg/L)'?: number | null;
  'RMSE +30m (mg/L)'?: number | null;
  'R2 +30m'?: number | null;
}

interface TestSeriesRow {
  waktu_target_30m: string;
  aktual_mgl: number;
  hybrid_mgl: number;
  baseline_naif_mgl?: number | null;
  FEDformer_mgl?: number | null;
  DLinear_mgl?: number | null;
}

interface RaporTerakhir {
  waktu?: string;
  n_uji?: number;
  mae_naif?: number;
  mae_model_mentah?: number;
  mae_model_alpha?: number;
  mae_mentah_per_model?: Record<string, number>;
  perbaikan_vs_naif_persen?: number;
  tabel_metrik_uji?: TestMetricRow[];
  seri_uji_30m?: TestSeriesRow[];
}

function downloadSvgAsPng(
  svgEl: SVGSVGElement | null,
  filename: string,
  title: string,
  legendItems: { label: string; color: string; dashed?: boolean }[] = []
) {
  if (!svgEl) return;
  const vb = svgEl.viewBox.baseVal;
  const svgW = vb && vb.width ? vb.width : 960;
  const svgH = vb && vb.height ? vb.height : 320;
  const headerH = legendItems.length > 0 ? 64 : 42;
  const scale = 2;
  const canvas = document.createElement('canvas');
  canvas.width = svgW * scale;
  canvas.height = (svgH + headerH) * scale;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(svgW));
  clone.setAttribute('height', String(svgH));
  const xml = new XMLSerializer().serializeToString(clone);
  const svgBlob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);
  const img = new Image();
  img.onload = () => {
    ctx.scale(scale, scale);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, svgW, svgH + headerH);

    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 14px ui-sans-serif, system-ui, -apple-system, sans-serif';
    ctx.fillText(title, 18, 24);

    if (legendItems.length > 0) {
      let lx = 18;
      const ly = 46;
      ctx.font = '11px ui-sans-serif, system-ui, -apple-system, sans-serif';
      for (const item of legendItems) {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2.5;
        ctx.setLineDash(item.dashed ? [5, 3] : []);
        ctx.beginPath();
        ctx.moveTo(lx, ly - 4);
        ctx.lineTo(lx + 18, ly - 4);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#334155';
        ctx.fillText(item.label, lx + 23, ly);
        lx += 23 + ctx.measureText(item.label).width + 16;
      }
    }

    ctx.drawImage(img, 0, headerH, svgW, svgH);
    URL.revokeObjectURL(url);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const pngUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = pngUrl;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(pngUrl);
    }, 'image/png');
  };
  img.src = url;
}

interface TelemetryChartProps {
  title: string;
  unit: string;
  actualSeries: { ts: number; val: number | null }[];
  predSeries?: { ts: number; val: number }[];
  futureSeries?: { ts: number; val: number }[];
  thresholds?: { value: number; label: string; color: string }[];
  accentColor: string;
  isDark: boolean;
}

function TelemetryChart({
  title,
  unit,
  actualSeries,
  predSeries = [],
  futureSeries = [],
  thresholds = [],
  accentColor,
  isDark,
}: TelemetryChartProps) {
  const [hoverTs, setHoverTs] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const w = 960;
  const h = 300;
  const padL = 54;
  const padR = 20;
  const padT = 20;
  const padB = 34;

  const validActual = actualSeries.filter((p) => p.val !== null) as { ts: number; val: number }[];
  const allPoints = [
    ...validActual.map((p) => p.ts),
    ...predSeries.map((p) => p.ts),
    ...futureSeries.map((p) => p.ts),
  ];
  const allVals = [
    ...validActual.map((p) => p.val),
    ...predSeries.map((p) => p.val),
    ...futureSeries.map((p) => p.val),
    ...thresholds.map((t) => t.value),
  ];

  if (validActual.length === 0) {
    return (
      <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-5">
        <div className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-2">{title}</div>
        <p className="text-xs text-slate-500 dark:text-slate-400">Belum ada data valid untuk ditampilkan.</p>
      </div>
    );
  }

  const minTs = Math.min(...allPoints);
  const maxTs = Math.max(...allPoints, minTs + 60000);
  const rawMinV = Math.min(...allVals);
  const rawMaxV = Math.max(...allVals);
  const spanV = Math.max(0.05, rawMaxV - rawMinV);
  const minV = Math.max(0, rawMinV - spanV * 0.1);
  const maxV = rawMaxV + spanV * 0.12;

  const toX = (ts: number) => padL + ((ts - minTs) / (maxTs - minTs)) * (w - padL - padR);
  const toY = (v: number) => padT + (1 - (v - minV) / (maxV - minV)) * (h - padT - padB);

  const buildPath = (pts: { ts: number; val: number }[]) =>
    pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.ts).toFixed(1)} ${toY(p.val).toFixed(1)}`)
      .join(' ');

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((r) => minV + r * (maxV - minV));
  const gridStroke = isDark ? '#1e293b' : '#e2e8f0';

  const findNearest = (pts: { ts: number; val: number }[], target: number) => {
    if (pts.length === 0) return null;
    let best = pts[0];
    let dist = Math.abs(pts[0].ts - target);
    for (let i = 1; i < pts.length; i++) {
      const d = Math.abs(pts[i].ts - target);
      if (d < dist) {
        dist = d;
        best = pts[i];
      }
    }
    return dist <= 600000 ? best : null;
  };

  const hoverActual = hoverTs !== null ? findNearest(validActual, hoverTs) : null;
  const hoverPred = hoverTs !== null ? findNearest(predSeries, hoverTs) : null;

  return (
    <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-3">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 dark:text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: accentColor }} />
            Aktual ({unit})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-teal-400 inline-block" />
            Prediksi Hybrid
          </span>
          {futureSeries.length > 0 && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 border-t-2 border-dashed border-emerald-400 inline-block" />
              Prakiraan ke depan
            </span>
          )}
          <button
            type="button"
            onClick={() =>
              downloadSvgAsPng(svgRef.current, `grafik_aktual_vs_prediksi_${new Date().toISOString().slice(0, 10)}.png`, title, [
                { label: `Aktual (${unit})`, color: accentColor },
                { label: 'Prediksi Hybrid', color: '#2dd4bf' },
                ...(futureSeries.length > 0 ? [{ label: 'Prakiraan +30m', color: '#34d399', dashed: true }] : []),
              ])
            }
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
          >
            <Download className="w-3 h-3" />
            Unduh PNG
          </button>
        </div>
      </div>

      <div className="relative">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-72 cursor-crosshair select-none"
          onMouseLeave={() => setHoverTs(null)}
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * w;
            const targetTs = minTs + ((relX - padL) / (w - padL - padR)) * (maxTs - minTs);
            setHoverTs(targetTs);
          }}
        >
          {yTicks.map((tv, idx) => (
            <g key={idx}>
              <line
                x1={padL}
                x2={w - padR}
                y1={toY(tv)}
                y2={toY(tv)}
                stroke={gridStroke}
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={toY(tv) + 4}
                textAnchor="end"
                fill="#64748b"
                style={{ fontFamily: 'monospace', fontSize: '10px' }}
              >
                {tv.toFixed(2)}
              </text>
            </g>
          ))}

          {thresholds.map((t) => (
            <g key={t.label}>
              <line
                x1={padL}
                x2={w - padR}
                y1={toY(t.value)}
                y2={toY(t.value)}
                stroke={t.color}
                strokeDasharray="4 4"
                strokeWidth="1.2"
              />
              <text
                x={w - padR - 4}
                y={toY(t.value) - 4}
                textAnchor="end"
                fill={t.color}
                className="font-mono text-[10px]"
              >
                {t.label}
              </text>
            </g>
          ))}

          {predSeries.length > 1 && (
            <path d={buildPath(predSeries)} fill="none" stroke="#2dd4bf" strokeWidth="2.1" />
          )}
          <path d={buildPath(validActual)} fill="none" stroke={accentColor} strokeWidth="2.2" />
          {futureSeries.length > 1 && (
            <path
              d={buildPath(futureSeries)}
              fill="none"
              stroke="#34d399"
              strokeWidth="2.4"
              strokeDasharray="5 4"
            />
          )}

          {hoverTs !== null && (hoverActual || hoverPred) && (
            <g>
              <line
                x1={toX((hoverActual || hoverPred)!.ts)}
                x2={toX((hoverActual || hoverPred)!.ts)}
                y1={padT}
                y2={h - padB}
                stroke="#64748b"
                strokeWidth="1"
                strokeDasharray="2 2"
              />
              {hoverActual && (
                <circle
                  cx={toX(hoverActual.ts)}
                  cy={toY(hoverActual.val)}
                  r="4"
                  fill={accentColor}
                  stroke={isDark ? '#0f172a' : '#ffffff'}
                  strokeWidth="1.5"
                />
              )}
              {hoverPred && (
                <circle
                  cx={toX(hoverPred.ts)}
                  cy={toY(hoverPred.val)}
                  r="4"
                  fill="#2dd4bf"
                  stroke={isDark ? '#0f172a' : '#ffffff'}
                  strokeWidth="1.5"
                />
              )}
            </g>
          )}

          <text x={padL} y={h - 10} fill="#64748b" style={{ fontFamily: 'monospace', fontSize: '10px' }}>
            {formatAxis(minTs)}
          </text>
          <text
            x={w - padR}
            y={h - 10}
            textAnchor="end"
            fill="#64748b"
            style={{ fontFamily: 'monospace', fontSize: '10px' }}
          >
            {formatAxis(maxTs)}
          </text>
        </svg>

        {hoverTs !== null && (hoverActual || hoverPred) && (
          <div className="mt-2 flex flex-wrap items-center gap-5 text-xs font-mono tabular-nums text-slate-700 dark:text-slate-300">
            <span>Waktu: {formatAxis((hoverActual || hoverPred)!.ts)}</span>
            {hoverActual && <span>Aktual: {hoverActual.val.toFixed(4)} {unit}</span>}
            {hoverPred && <span>Prediksi: {hoverPred.val.toFixed(4)} {unit}</span>}
          </div>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [isDark, setIsDark] = useState(true);
  const [tab, setTab] = useState<TabKey>('pantau');
  const [range, setRange] = useState<RangeKey>('24h');
  const [sensorRows, setSensorRows] = useState<SensorRow[]>([]);
  const [predRows, setPredRows] = useState<PredRow[]>([]);
  const [futureRows, setFutureRows] = useState<PredRow[]>([]);
  const [modePrediksi, setModePrediksi] = useState<string>('-');
  const [versiModel, setVersiModel] = useState<string>('-');
  const [raporTerakhir, setRaporTerakhir] = useState<RaporTerakhir | null>(null);
  const [sumberAktif, setSumberAktif] = useState<string>('Memuat Firebase...');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<ProjectFile>(PROJECT_FILES[0]);
  const [copiedName, setCopiedName] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const testChartSvgRef = useRef<SVGSVGElement>(null);
  const baselineBarSvgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  async function muatDariFirebase() {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [historyRes, currentRes, predRes] = await Promise.all([
        fetch(`${FIREBASE_BASE}/device/history.json`),
        fetch(`${FIREBASE_BASE}/device/current.json`),
        fetch(`${FIREBASE_BASE}/prediksi_live.json`),
      ]);
      if (!historyRes.ok) {
        throw new Error(
          `Firebase RTDB mengembalikan status ${historyRes.status}. Pastikan path /device/history bisa diakses atau jalankan dashboard.py dengan service account.`
        );
      }
      const historyJson = await historyRes.json();
      const currentJson = currentRes.ok ? await currentRes.json() : null;

      const entries: [string, Record<string, unknown>][] = [];
      if (Array.isArray(historyJson)) {
        historyJson.forEach((v, i) => {
          if (v && typeof v === 'object') entries.push([String(i), v as Record<string, unknown>]);
        });
      } else if (historyJson && typeof historyJson === 'object') {
        Object.entries(historyJson).forEach(([k, v]) => {
          if (v && typeof v === 'object') entries.push([k, v as Record<string, unknown>]);
        });
      }
      if (currentJson && typeof currentJson === 'object' && currentJson.waktu) {
        entries.push(['current', currentJson as Record<string, unknown>]);
      }

      const byKey = new Map<string, SensorRow>();
      for (const [key, item] of entries) {
        const ts = parseTimeMs(item.waktu);
        if (ts === null) continue;
        const rounded = Math.round(ts / 300000) * 300000;
        const dedupKey = `${rounded}_${key === 'current' ? 'cur' : key}`;
        byKey.set(dedupKey, {
          idData: key,
          ts: rounded,
          waktuAsli: String(item.waktu || formatWib(ts)),
          waktuLabel: formatAxis(rounded),
          nh3: toNum(item.nh3_mgl),
          nh3Ppm: toNum(item.nh3_ppm),
          suhu: toNum(item.suhu_c ?? item.suhu),
          ph: toNum(item.ph),
          status: String(item.status ?? item.catatan ?? ''),
          phSensor: toBool(item.ph_sensor),
          suhuSensor: toBool(item.suhu_sensor),
          tan: toNum(item.tan),
        });
      }

      const parsed = Array.from(byKey.values()).sort((a, b) => a.ts - b.ts);
      setSensorRows(parsed);

      if (predRes.ok) {
        const predJson = await predRes.json();
        if (predJson && typeof predJson === 'object') {
          const hist = Array.isArray(predJson.riwayat_prakiraan) ? predJson.riwayat_prakiraan : [];
          const fut = Array.isArray(predJson.prakiraan_terbaru) ? predJson.prakiraan_terbaru : [];
          setPredRows(
            hist
              .map((r: Record<string, unknown>) => ({
                targetTs: parseTimeMs(r.waktu_target) || 0,
                waktuTarget: String(r.waktu_target || ''),
                menitKeDepan: Number(r.menit_ke_depan || 30),
                prediksi: Number(r.prediksi || 0),
                naif: Number(r.naif || 0),
                aktual: toNum(r.aktual),
              }))
              .filter((r: PredRow) => r.targetTs > 0)
          );
          setFutureRows(
            fut
              .map((r: Record<string, unknown>) => ({
                targetTs: parseTimeMs(r.waktu_target) || 0,
                waktuTarget: String(r.waktu_target || ''),
                menitKeDepan: Number(r.menit_ke_depan || 0),
                prediksi: Number(r.prediksi || 0),
                naif: Number(r.naif || 0),
                aktual: null,
              }))
              .filter((r: PredRow) => r.targetTs > 0)
          );
          setModePrediksi(predJson.aktif?.mode || predJson.rapor_terakhir?.mode || '-');
          setVersiModel(predJson.aktif?.versi || predJson.rapor_terakhir?.versi_aktif || '-');
          setRaporTerakhir((predJson.rapor_terakhir as RaporTerakhir) || null);
        }
      }
      setSumberAktif('Firebase /device/history');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Gagal membaca Firebase RTDB.');
      setSumberAktif('Gagal memuat Firebase');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    muatDariFirebase();
  }, []);

  function handleCsvUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const rows = parseCsvText(String(reader.result || ''));
        if (rows.length === 0) {
          throw new Error('Tidak ada baris waktu valid yang terbaca dari CSV.');
        }
        setSensorRows(rows);
        setPredRows([]);
        setFutureRows([]);
        setSumberAktif(`CSV (${file.name})`);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Gagal memproses CSV.');
      }
    };
    reader.readAsText(file);
  }

  const dedupedSensor = useMemo(() => {
    const map = new Map<number, SensorRow>();
    for (const r of sensorRows) {
      if (!map.has(r.ts) || r.idData !== 'current') {
        map.set(r.ts, r);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.ts - b.ts);
  }, [sensorRows]);

  const filteredSensor = useMemo(() => {
    if (dedupedSensor.length === 0 || range === 'all') return dedupedSensor;
    const maxTs = dedupedSensor[dedupedSensor.length - 1].ts;
    const hours = range === '6h' ? 6 : 24;
    const cutoff = maxTs - hours * 3600 * 1000;
    return dedupedSensor.filter((r) => r.ts >= cutoff);
  }, [dedupedSensor, range]);

  const filteredPred = useMemo(() => {
    const byHorizon = predRows.filter((r) => r.menitKeDepan === 30);
    if (byHorizon.length === 0 || range === 'all') return byHorizon;
    const maxTs =
      dedupedSensor.length > 0
        ? dedupedSensor[dedupedSensor.length - 1].ts
        : byHorizon[byHorizon.length - 1].targetTs;
    const hours = range === '6h' ? 6 : 24;
    const cutoff = maxTs - hours * 3600 * 1000;
    return byHorizon.filter((r) => r.targetTs >= cutoff);
  }, [predRows, dedupedSensor, range]);

  const latestValid = useMemo(() => {
    for (let i = dedupedSensor.length - 1; i >= 0; i--) {
      if (dedupedSensor[i].nh3 !== null) return dedupedSensor[i];
    }
    return null;
  }, [dedupedSensor]);

  const evalStats = useMemo(() => {
    const matured = filteredPred.filter((r) => r.aktual !== null);
    if (matured.length === 0) return null;
    const n = matured.length;
    const maeModel =
      matured.reduce((acc, r) => acc + Math.abs(r.prediksi - (r.aktual ?? 0)), 0) / n;
    const ssRes = matured.reduce((acc, r) => {
      const d = r.prediksi - (r.aktual ?? 0);
      return acc + d * d;
    }, 0);
    const mseModel = ssRes / n;
    const rmseModel = Math.sqrt(mseModel);

    let r2Model: number | null = null;
    if (n >= 2) {
      const meanAkt = matured.reduce((acc, r) => acc + (r.aktual ?? 0), 0) / n;
      const ssTot = matured.reduce((acc, r) => {
        const d = (r.aktual ?? 0) - meanAkt;
        return acc + d * d;
      }, 0);
      if (ssTot > 1e-12) {
        r2Model = 1 - ssRes / ssTot;
      }
    }

    return {
      maeModel,
      mseModel,
      rmseModel,
      r2Model,
      n,
    };
  }, [filteredPred]);

  const hybridComparison = useMemo(() => {
    const sensorByTs = new Map<number, number>();
    for (const s of dedupedSensor) {
      if (s.nh3 !== null) {
        sensorByTs.set(s.ts, s.nh3);
      }
    }

    const byTarget = new Map<
      number,
      { targetTs: number; waktuTarget: string; aktual: number | null; hybrid: number; akurasi: number | null }
    >();

    const all30 = [
      ...filteredPred,
      ...futureRows.filter((r) => r.menitKeDepan === 30),
    ];

    for (const r of all30) {
      const rounded = Math.round(r.targetTs / 300000) * 300000;
      if (rounded % 1800000 !== 0) continue;
      const akt = r.aktual !== null ? r.aktual : (sensorByTs.get(rounded) ?? null);
      let acc: number | null = null;
      if (akt !== null && Number.isFinite(r.prediksi)) {
        if (akt > 0) {
          acc = Math.max(0, (1 - Math.abs(r.prediksi - akt) / akt) * 100);
        } else if (Math.abs(r.prediksi - akt) < 1e-6) {
          acc = 100;
        }
      }
      if (!byTarget.has(rounded)) {
        byTarget.set(rounded, {
          targetTs: rounded,
          waktuTarget: formatWib(rounded).slice(0, 16),
          aktual: akt,
          hybrid: r.prediksi,
          akurasi: acc,
        });
      }
    }

    const rows = Array.from(byTarget.values()).sort((a, b) => b.targetTs - a.targetTs);
    const maturedAcc = rows.map((r) => r.akurasi).filter((v): v is number => v !== null);
    const avgAcc =
      maturedAcc.length > 0
        ? maturedAcc.reduce((sum, v) => sum + v, 0) / maturedAcc.length
        : null;

    return { rows, avgAcc, maturedCount: maturedAcc.length };
  }, [filteredPred, futureRows, dedupedSensor]);

  function downloadHybridAccuracyCsv() {
    const header = ['Waktu Target (WIB)', 'Data Aktual (mg/L)', 'Data Hybrid (mg/L)', 'Akurasi (%)'];
    const lines = [header.join(',')];
    for (const r of hybridComparison.rows) {
      lines.push(
        [
          r.waktuTarget,
          r.aktual !== null ? r.aktual.toFixed(4) : 'Menunggu',
          r.hybrid.toFixed(4),
          r.akurasi !== null ? `${r.akurasi.toFixed(2)}%` : r.aktual !== null ? '-' : 'Menunggu',
        ].join(',')
      );
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `aktual_vs_hybrid_akurasi_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const testMetricsTable = useMemo<TestMetricRow[]>(() => {
    if (raporTerakhir?.tabel_metrik_uji && raporTerakhir.tabel_metrik_uji.length > 0) {
      return raporTerakhir.tabel_metrik_uji;
    }
    if (raporTerakhir?.mae_naif !== undefined) {
      const maeN = raporTerakhir.mae_naif;
      const rows: TestMetricRow[] = [
        { Model: 'Baseline Naif', 'MAE (mg/L)': maeN, 'Perbaikan vs Naif (%)': 0 },
      ];
      if (raporTerakhir.mae_mentah_per_model) {
        for (const [k, v] of Object.entries(raporTerakhir.mae_mentah_per_model)) {
          rows.push({
            Model: k,
            'MAE (mg/L)': v,
            'Perbaikan vs Naif (%)': maeN > 0 ? Number(((1 - v / maeN) * 100).toFixed(2)) : null,
          });
        }
      }
      if (raporTerakhir.mae_model_mentah !== undefined) {
        const v = raporTerakhir.mae_model_mentah;
        rows.push({
          Model: 'Rata-rata Mentah',
          'MAE (mg/L)': v,
          'Perbaikan vs Naif (%)': maeN > 0 ? Number(((1 - v / maeN) * 100).toFixed(2)) : null,
        });
      }
      if (raporTerakhir.mae_model_alpha !== undefined) {
        const v = raporTerakhir.mae_model_alpha;
        rows.push({
          Model: 'Hybrid',
          'MAE (mg/L)': v,
          'Perbaikan vs Naif (%)': maeN > 0 ? Number(((1 - v / maeN) * 100).toFixed(2)) : null,
        });
      }
      return rows;
    }
    return [];
  }, [raporTerakhir]);

  const testSeriesPoints = useMemo(() => {
    if (raporTerakhir?.seri_uji_30m && raporTerakhir.seri_uji_30m.length > 0) {
      return {
        isTestSplit: true,
        rows: raporTerakhir.seri_uji_30m.map((r, i) => ({
          idx: i,
          label: r.waktu_target_30m.slice(5, 16),
          waktu: r.waktu_target_30m,
          aktual: Number(r.aktual_mgl),
          hybrid: Number(r.hybrid_mgl),
          naif: r.baseline_naif_mgl !== null && r.baseline_naif_mgl !== undefined ? Number(r.baseline_naif_mgl) : null,
          fedformer: r.FEDformer_mgl !== null && r.FEDformer_mgl !== undefined ? Number(r.FEDformer_mgl) : null,
          dlinear: r.DLinear_mgl !== null && r.DLinear_mgl !== undefined ? Number(r.DLinear_mgl) : null,
        })),
      };
    }
    const matured = predRows
      .filter((r) => r.menitKeDepan === 30 && r.aktual !== null)
      .slice(-240);
    return {
      isTestSplit: false,
      rows: matured.map((r, i) => ({
        idx: i,
        label: r.waktuTarget.slice(5, 16),
        waktu: r.waktuTarget,
        aktual: Number(r.aktual),
        hybrid: Number(r.prediksi),
        naif: Number(r.naif),
        fedformer: null as number | null,
        dlinear: null as number | null,
      })),
    };
  }, [raporTerakhir, predRows]);

  function downloadTestMetricsCsv() {
    if (testMetricsTable.length === 0) return;
    const cols = Object.keys(testMetricsTable[0]) as (keyof TestMetricRow)[];
    const lines = [cols.join(',')];
    for (const r of testMetricsTable) {
      lines.push(cols.map((c) => (r[c] !== null && r[c] !== undefined ? String(r[c]) : '')).join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tabel_metrik_uji_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function downloadTestSeriesCsv() {
    if (testSeriesPoints.rows.length === 0) return;
    const header = ['Waktu Target (WIB)', 'Aktual (mg/L)', 'Hybrid (mg/L)', 'Baseline Naif (mg/L)', 'FEDformer (mg/L)', 'DLinear (mg/L)'];
    const lines = [header.join(',')];
    for (const r of testSeriesPoints.rows) {
      lines.push(
        [
          r.waktu,
          r.aktual.toFixed(6),
          r.hybrid.toFixed(6),
          r.naif !== null ? r.naif.toFixed(6) : '',
          r.fedformer !== null ? r.fedformer.toFixed(6) : '',
          r.dlinear !== null ? r.dlinear.toFixed(6) : '',
        ].join(',')
      );
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `hasil_uji_prediksi_30m_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const tableRowsDesc = useMemo(() => {
    return sensorRows
      .filter((r) => r.idData !== 'current')
      .slice()
      .sort((a, b) => b.waktuAsli.localeCompare(a.waktuAsli));
  }, [sensorRows]);

  function downloadHistoryCsv() {
    const header = [
      'Waktu (WIB)',
      'Suhu (°C)',
      'pH Air',
      'Amonia NH3 (ppm)',
      'Status',
      'ID Data',
      'nh3_mgl',
      'ph_sensor',
      'suhu_sensor',
      'tan',
    ];
    const lines = [header.join(',')];
    for (const r of tableRowsDesc) {
      lines.push(
        [
          r.waktuAsli,
          r.suhu ?? '',
          r.ph ?? '',
          r.nh3Ppm ?? '',
          r.status,
          r.idData,
          r.nh3 ?? '',
          r.phSensor ?? '',
          r.suhuSensor ?? '',
          r.tan ?? '',
        ].join(',')
      );
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `data_riwayat_sensor_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function copyFileContent(file: ProjectFile) {
    navigator.clipboard.writeText(file.content);
    setCopiedName(file.name);
    setTimeout(() => setCopiedName(null), 1800);
  }

  function downloadFileContent(file: ProjectFile) {
    const blob = new Blob([file.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = file.name.split('/').pop() || file.name;
    a.click();
    URL.revokeObjectURL(url);
  }

  const zona = zonaText(latestValid?.nh3 ?? null);

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-[#07090E] text-slate-900 dark:text-slate-100 transition-colors">
      <header className="bg-white dark:bg-[#0B0E17] border-b border-slate-200 dark:border-slate-800">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between gap-8">
          <span className="text-lg font-bold tracking-tight text-slate-900 dark:text-slate-100 whitespace-nowrap shrink-0">
            Amonia Kolam Nila
          </span>

          <nav className="flex items-center gap-6 text-sm font-medium text-slate-600 dark:text-slate-400">
            <button
              type="button"
              onClick={() => setTab('pantau')}
              className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
                tab === 'pantau'
                  ? 'text-slate-900 dark:text-white border-b-2 border-cyan-500'
                  : 'hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              Pantau Data
            </button>
            <button
              type="button"
              onClick={() => setTab('berkas')}
              className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
                tab === 'berkas'
                  ? 'text-slate-900 dark:text-white border-b-2 border-cyan-500'
                  : 'hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              Berkas Python
            </button>
            <button
              type="button"
              onClick={() => setTab('panduan')}
              className={`whitespace-nowrap shrink-0 pb-0.5 transition-colors ${
                tab === 'panduan'
                  ? 'text-slate-900 dark:text-white border-b-2 border-cyan-500'
                  : 'hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              Panduan GitHub
            </button>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => {
                setTab('pantau');
                muatDariFirebase();
              }}
              disabled={loading}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-cyan-600 rounded-md hover:bg-cyan-500 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              Muat Firebase
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-6 space-y-6">
        <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
              Pemantauan Amonia &amp; Pembanding Prediksi Berkelanjutan
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Setelah model selesai dilatih (<span className="font-mono">latih_terus.py --terus</span>) dan loop prediksi berjalan (<span className="font-mono">predict_loop.py</span>), prakiraan <strong>30 menit ke depan</strong> diperbarui otomatis tiap siklus data sensor baru dan garis pembanding Aktual vs Prediksi 30 Menit muncul otomatis.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setIsDark((d) => !d)}
              className="inline-flex items-center gap-2 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              {isDark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              {isDark ? 'Mode Terang' : 'Mode Gelap'}
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              onChange={handleCsvUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              Unggah CSV
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="bg-rose-50 dark:bg-rose-950/50 border border-rose-200 dark:border-rose-900 rounded-md p-4 text-xs text-rose-800 dark:text-rose-200">
            {errorMsg}
          </div>
        )}

        {tab === 'pantau' && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                <div className="text-xs text-slate-500 dark:text-slate-400">NH3 Terakhir</div>
                <div className="mt-1 text-2xl font-mono tabular-nums font-bold text-slate-900 dark:text-white">
                  {latestValid?.nh3 !== null && latestValid?.nh3 !== undefined
                    ? latestValid.nh3.toFixed(4)
                    : '-'}
                  <span className="text-xs font-normal text-slate-400 dark:text-slate-500 ml-1">mg/L</span>
                </div>
                <div className="mt-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                  {latestValid ? latestValid.waktuLabel : '-'}
                </div>
              </div>
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                <div className="text-xs text-slate-500 dark:text-slate-400">Status Zona (NH3)</div>
                <div className={`mt-2 text-sm font-semibold ${zona.colorClass}`}>{zona.label}</div>
              </div>
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                <div className="text-xs text-slate-500 dark:text-slate-400">Suhu / pH Terakhir</div>
                <div className="mt-1 text-lg font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {latestValid?.suhu !== null && latestValid?.suhu !== undefined
                    ? `${latestValid.suhu.toFixed(1)} °C`
                    : '-'}{' '}
                  / {latestValid?.ph !== null && latestValid?.ph !== undefined ? latestValid.ph.toFixed(2) : '-'}
                </div>
              </div>
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                <div className="text-xs text-slate-500 dark:text-slate-400">Model / Mode</div>
                <div className="mt-1 text-sm font-mono tabular-nums font-semibold text-slate-900 dark:text-slate-100">
                  {versiModel} · {modePrediksi === 'model' ? 'HYBRID' : modePrediksi === 'naif' ? 'CADANGAN' : modePrediksi.toUpperCase()}
                </div>
                <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  {predRows.length === 0 ? 'Menunggu predict_loop.py' : `${predRows.length} titik prakiraan`}
                </div>
              </div>
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                <div className="text-xs text-slate-500 dark:text-slate-400">Sumber &amp; Jumlah Titik</div>
                <div className="mt-1 text-sm font-mono tabular-nums text-slate-800 dark:text-slate-200">
                  {sumberAktif}
                </div>
                <div className="mt-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                  {tableRowsDesc.length} riwayat
                </div>
              </div>
            </div>

            {(() => {
              const fut30 = futureRows.filter((r) => r.menitKeDepan === 30);
              const latestFut30 = fut30.length > 0 ? fut30[fut30.length - 1] : futureRows[futureRows.length - 1];
              const aktNh3 = latestValid?.nh3 ?? null;
              const pred30 = latestFut30 ? latestFut30.prediksi : null;
              const puncak =
                aktNh3 !== null && pred30 !== null
                  ? Math.max(aktNh3, pred30)
                  : aktNh3 !== null
                  ? aktNh3
                  : pred30;

              if (puncak === null) {
                return (
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4 text-xs text-slate-600 dark:text-slate-300">
                    <strong>Peringatan Dini:</strong> Belum ada data sensor maupun titik prakiraan terbaru untuk dievaluasi.
                  </div>
                );
              }
              if (puncak >= BATAS_BAHAYA) {
                return (
                  <div className="bg-rose-50 dark:bg-rose-950/50 border border-rose-300 dark:border-rose-800 rounded-md p-4 text-xs text-rose-900 dark:text-rose-100 space-y-1">
                    <div className="font-bold text-sm">
                      PERINGATAN BAHAYA — Kadar NH3 Melewati Batas {BATAS_BAHAYA.toFixed(2)} mg/L
                    </div>
                    <p>
                      NH3 aktual: <strong>{aktNh3 !== null ? `${aktNh3.toFixed(4)} mg/L` : '-'}</strong> | Prakiraan +30 menit:{' '}
                      <strong>{pred30 !== null ? `${pred30.toFixed(4)} mg/L` : '-'}</strong>
                      {latestFut30 ? ` (pukul ${latestFut30.waktuTarget.slice(11, 16)} WIB)` : ''}.
                    </p>
                  </div>
                );
              }
              if (puncak >= BATAS_WASPADA) {
                return (
                  <div className="bg-amber-50 dark:bg-amber-950/40 border border-amber-300 dark:border-amber-800 rounded-md p-4 text-xs text-amber-900 dark:text-amber-100 space-y-1">
                    <div className="font-bold text-sm">
                      PERINGATAN WASPADA — Kadar NH3 Melewati Batas {BATAS_WASPADA.toFixed(2)} mg/L
                    </div>
                    <p>
                      NH3 aktual: <strong>{aktNh3 !== null ? `${aktNh3.toFixed(4)} mg/L` : '-'}</strong> | Prakiraan +30 menit:{' '}
                      <strong>{pred30 !== null ? `${pred30.toFixed(4)} mg/L` : '-'}</strong>
                      {latestFut30 ? ` (pukul ${latestFut30.waktuTarget.slice(11, 16)} WIB)` : ''}.
                    </p>
                  </div>
                );
              }
              return (
                <div className="bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-900 rounded-md p-4 text-xs text-emerald-900 dark:text-emerald-100">
                  <strong>Peringatan Dini — Kondisi Aman:</strong> NH3 aktual{' '}
                  <strong>{aktNh3 !== null ? `${aktNh3.toFixed(4)} mg/L` : '-'}</strong> dan prakiraan +30 menit{' '}
                  <strong>{pred30 !== null ? `${pred30.toFixed(4)} mg/L` : '-'}</strong> berada di bawah batas waspada{' '}
                  {BATAS_WASPADA.toFixed(2)} mg/L.
                </div>
              );
            })()}

            {dedupedSensor.length === 0 ? (
              <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-8 text-center space-y-3">
                <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {loading ? 'Sedang mengambil data dari Firebase...' : 'Belum ada data sensor yang tampil'}
                </p>
                <p className="text-xs text-slate-600 dark:text-slate-400 max-w-xl mx-auto">
                  Klik <strong>Muat Firebase</strong> untuk memuat ulang dari <span className="font-mono">/device/history</span>, atau unggah berkas <span className="font-mono">data_amonia.csv</span>.
                </p>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-1 p-1 bg-slate-200/70 dark:bg-slate-800 rounded-md">
                    {(['6h', '24h', 'all'] as RangeKey[]).map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => setRange(r)}
                        className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                          range === r
                            ? 'bg-white dark:bg-slate-950 text-slate-900 dark:text-white'
                            : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                        }`}
                      >
                        {r === '6h' ? '6 jam' : r === '24h' ? '24 jam' : 'Semua'}
                      </button>
                    ))}
                  </div>

                  {evalStats ? (
                    <div className="text-xs font-mono tabular-nums text-slate-700 dark:text-slate-300">
                      n={evalStats.n} pasang matang (30m)
                    </div>
                  ) : (
                    <div className="text-xs text-slate-500 dark:text-slate-400">
                      Pembanding Prediksi 30 menit &amp; metrik MAE / MSE / RMSE / R² akan muncul setelah <span className="font-mono">predict_loop.py</span> sinkron ke <span className="font-mono">/prediksi_live</span>.
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">MAE Model (30m)</div>
                    <div className="mt-1 text-xl font-mono tabular-nums font-bold text-slate-900 dark:text-white">
                      {evalStats ? evalStats.maeModel.toFixed(4) : '-'}
                      {evalStats && <span className="text-xs font-normal text-slate-400 ml-1">mg/L</span>}
                    </div>
                    <div className="mt-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                      {evalStats ? `n=${evalStats.n} pasang` : '-'}
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">MSE Model (30m)</div>
                    <div className="mt-1 text-xl font-mono tabular-nums font-bold text-slate-900 dark:text-white">
                      {evalStats ? evalStats.mseModel.toFixed(6) : '-'}
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">RMSE Model (30m)</div>
                    <div className="mt-1 text-xl font-mono tabular-nums font-bold text-slate-900 dark:text-white">
                      {evalStats ? evalStats.rmseModel.toFixed(4) : '-'}
                      {evalStats && <span className="text-xs font-normal text-slate-400 ml-1">mg/L</span>}
                    </div>
                  </div>
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-4">
                    <div className="text-xs text-slate-500 dark:text-slate-400">R² (30m)</div>
                    <div className="mt-1 text-xl font-mono tabular-nums font-bold text-cyan-600 dark:text-cyan-400">
                      {evalStats?.r2Model !== null && evalStats?.r2Model !== undefined
                        ? evalStats.r2Model.toFixed(4)
                        : '-'}
                    </div>
                    {evalStats && evalStats.r2Model === null && (
                      <div className="mt-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                        {evalStats.n < 2 ? 'butuh n >= 2' : 'aktual konstan'}
                      </div>
                    )}
                  </div>
                </div>

                <TelemetryChart
                  title="Grafik Pembanding NH3 — Aktual vs Prediksi Hybrid 30 Menit"
                  unit="mg/L"
                  accentColor="#06b6d4"
                  isDark={isDark}
                  actualSeries={filteredSensor.map((r) => ({ ts: r.ts, val: r.nh3 }))}
                  predSeries={filteredPred.map((r) => ({ ts: r.targetTs, val: r.prediksi }))}
                  futureSeries={
                    futureRows.filter((r) => r.menitKeDepan === 30).length > 0 && latestValid && latestValid.nh3 !== null
                      ? [
                          { ts: latestValid.ts, val: latestValid.nh3 },
                          ...futureRows
                            .filter((r) => r.menitKeDepan === 30)
                            .map((r) => ({ ts: r.targetTs, val: r.prediksi })),
                        ]
                      : []
                  }
                  thresholds={[
                    { value: BATAS_WASPADA, label: `Waspada (${BATAS_WASPADA.toFixed(2)})`, color: '#f59e0b' },
                    { value: BATAS_BAHAYA, label: `Bahaya (${BATAS_BAHAYA.toFixed(2)})`, color: '#ef4444' },
                  ]}
                />

                <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
                  <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                        Tabel Perbandingan (Tiap 30 Menit): Data Aktual vs Data Hybrid &amp; Akurasi
                      </h3>
                      <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                        {hybridComparison.avgAcc !== null
                          ? `Interval tiap 30 menit (:00 & :30 WIB) · Rata-rata akurasi Hybrid (${hybridComparison.maturedCount} titik matang): ${hybridComparison.avgAcc.toFixed(2)}%`
                          : 'Interval tiap 30 menit (:00 & :30 WIB) · Menunggu data aktual untuk menghitung persentase akurasi.'}
                      </p>
                    </div>
                    {hybridComparison.rows.length > 0 && (
                      <button
                        type="button"
                        onClick={downloadHybridAccuracyCsv}
                        className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-700 dark:text-slate-100 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Unduh Tabel Akurasi (CSV)
                      </button>
                    )}
                  </div>

                  {hybridComparison.rows.length === 0 ? (
                    <div className="p-6 text-xs text-slate-500 dark:text-slate-400">
                      Belum ada data prediksi 30 menit dari model Hybrid untuk ditampilkan pada tabel perbandingan.
                    </div>
                  ) : (
                    <div className="overflow-x-auto max-h-[360px]">
                      <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                        <thead className="bg-slate-100 dark:bg-[#111827] text-slate-600 dark:text-slate-300 sticky top-0 border-b border-slate-200 dark:border-slate-800">
                          <tr>
                            <th className="px-4 py-2.5 font-semibold whitespace-nowrap">Data Aktual (mg/L)</th>
                            <th className="px-4 py-2.5 font-semibold whitespace-nowrap">Data Hybrid (mg/L)</th>
                            <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">Akurasi (%)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 text-slate-800 dark:text-slate-200">
                          {hybridComparison.rows.map((r) => (
                            <tr
                              key={`${r.targetTs}_${r.waktuTarget}`}
                              title={`Waktu Target (WIB): ${r.waktuTarget}`}
                              className="hover:bg-slate-50 dark:hover:bg-slate-800/40"
                            >
                              <td className="px-4 py-2 whitespace-nowrap">
                                <div>{r.aktual !== null ? r.aktual.toFixed(4) : 'Menunggu'}</div>
                                <div className="text-[11px] text-slate-400 dark:text-slate-500">{r.waktuTarget}</div>
                              </td>
                              <td className="px-4 py-2 whitespace-nowrap font-semibold text-cyan-600 dark:text-cyan-400">
                                {r.hybrid.toFixed(4)}
                              </td>
                              <td
                                className={`px-4 py-2 whitespace-nowrap text-right font-semibold ${
                                  r.akurasi === null
                                    ? 'text-slate-400 dark:text-slate-500'
                                    : r.akurasi >= 90
                                    ? 'text-emerald-600 dark:text-emerald-400'
                                    : r.akurasi >= 75
                                    ? 'text-amber-600 dark:text-amber-400'
                                    : 'text-rose-600 dark:text-rose-400'
                                }`}
                              >
                                {r.akurasi !== null ? `${r.akurasi.toFixed(2)}%` : r.aktual !== null ? '-' : 'Menunggu'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {(testSeriesPoints.rows.length > 0 || testMetricsTable.length > 0) && (
                  <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-5 space-y-5">
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div>
                        <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                          Hasil Prediksi pada Data Uji (30 Menit ke Depan &amp; Perbandingan Baseline)
                        </h3>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                          {testSeriesPoints.isTestSplit
                            ? `Evaluasi Data Uji dari rapor training terakhir (${raporTerakhir?.n_uji ?? testSeriesPoints.rows.length} window) dalam satuan asli mg/L setelah dikembalikan dari standardisasi.`
                            : `Menampilkan perbandingan pasangan matang 30 menit terbaru (n=${testSeriesPoints.rows.length}) serta ringkasan metrik uji terhadap Baseline Naif. Jalankan latih_terus.py terbaru untuk mengisi penuh grafik per model (FEDformer, DLinear, Hybrid).`}
                        </p>
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        {testSeriesPoints.rows.length > 0 && (
                          <>
                            <button
                              type="button"
                              onClick={() =>
                                downloadSvgAsPng(
                                  testChartSvgRef.current,
                                  `hasil_uji_prediksi_vs_aktual_${new Date().toISOString().slice(0, 10)}.png`,
                                  'Hasil Prediksi vs Aktual pada Data Uji (+30 Menit, mg/L)',
                                  [
                                    { label: 'Aktual (mg/L)', color: '#2563eb' },
                                    { label: 'Hybrid', color: '#0d9488' },
                                    { label: 'Baseline Naif', color: '#d97706', dashed: true },
                                    ...(testSeriesPoints.rows.some((r) => r.fedformer !== null)
                                      ? [{ label: 'FEDformer', color: '#3b82f6', dashed: true }]
                                      : []),
                                    ...(testSeriesPoints.rows.some((r) => r.dlinear !== null)
                                      ? [{ label: 'DLinear', color: '#7c3aed', dashed: true }]
                                      : []),
                                  ]
                                )
                              }
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-cyan-600 rounded hover:bg-cyan-500 transition-colors"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Unduh Grafik Uji (PNG)
                            </button>
                            <button
                              type="button"
                              onClick={downloadTestSeriesCsv}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Unduh Seri Uji (CSV)
                            </button>
                          </>
                        )}
                      </div>
                    </div>

                    {testSeriesPoints.rows.length > 1 && (() => {
                      const rows = testSeriesPoints.rows;
                      const w = 960;
                      const h = 290;
                      const pL = 56;
                      const pR = 20;
                      const pT = 18;
                      const pB = 34;
                      const allV: number[] = [];
                      for (const r of rows) {
                        allV.push(r.aktual, r.hybrid);
                        if (r.naif !== null) allV.push(r.naif);
                        if (r.fedformer !== null) allV.push(r.fedformer);
                        if (r.dlinear !== null) allV.push(r.dlinear);
                      }
                      const rawMin = Math.min(...allV);
                      const rawMax = Math.max(...allV);
                      const span = Math.max(0.02, rawMax - rawMin);
                      const minV = Math.max(0, rawMin - span * 0.08);
                      const maxV = rawMax + span * 0.12;
                      const toX = (i: number) => pL + (i / Math.max(rows.length - 1, 1)) * (w - pL - pR);
                      const toY = (v: number) => pT + (1 - (v - minV) / (maxV - minV)) * (h - pT - pB);
                      const makePath = (vals: (number | null)[]) =>
                        vals
                          .map((v, i) => (v === null ? '' : `${i === 0 || vals[i - 1] === null ? 'M' : 'L'} ${toX(i).toFixed(1)} ${toY(v).toFixed(1)}`))
                          .filter(Boolean)
                          .join(' ');
                      const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minV + t * (maxV - minV));
                      return (
                        <div className="space-y-2">
                          <svg ref={testChartSvgRef} viewBox={`0 0 ${w} ${h}`} className="w-full h-72">
                            {yTicks.map((tv, idx) => (
                              <g key={idx}>
                                <line x1={pL} x2={w - pR} y1={toY(tv)} y2={toY(tv)} stroke={isDark ? '#1e293b' : '#e2e8f0'} strokeWidth="1" />
                                <text x={pL - 8} y={toY(tv) + 4} textAnchor="end" fill="#64748b" style={{ fontFamily: 'monospace', fontSize: '10px' }}>
                                  {tv.toFixed(3)}
                                </text>
                              </g>
                            ))}
                            {rows.some((r) => r.naif !== null) && (
                              <path d={makePath(rows.map((r) => r.naif))} fill="none" stroke="#d97706" strokeWidth="1.5" strokeDasharray="3 3" />
                            )}
                            {rows.some((r) => r.fedformer !== null) && (
                              <path d={makePath(rows.map((r) => r.fedformer))} fill="none" stroke="#3b82f6" strokeWidth="1.4" strokeDasharray="5 3" />
                            )}
                            {rows.some((r) => r.dlinear !== null) && (
                              <path d={makePath(rows.map((r) => r.dlinear))} fill="none" stroke="#7c3aed" strokeWidth="1.4" strokeDasharray="6 2 2 2" />
                            )}
                            <path d={makePath(rows.map((r) => r.hybrid))} fill="none" stroke="#0d9488" strokeWidth="2.1" />
                            <path d={makePath(rows.map((r) => r.aktual))} fill="none" stroke="#2563eb" strokeWidth="2.2" />
                            <text x={pL} y={h - 10} fill="#64748b" style={{ fontFamily: 'monospace', fontSize: '10px' }}>
                              {rows[0].label}
                            </text>
                            <text x={w - pR} y={h - 10} textAnchor="end" fill="#64748b" style={{ fontFamily: 'monospace', fontSize: '10px' }}>
                              {rows[rows.length - 1].label}
                            </text>
                          </svg>
                        </div>
                      );
                    })()}

                    {testMetricsTable.length > 0 && (
                      <div className="space-y-4">
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                            Tabel Metrik Evaluasi &amp; Perbandingan Baseline (Satuan Asli mg/L)
                          </h4>
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              type="button"
                              onClick={() =>
                                downloadSvgAsPng(
                                  baselineBarSvgRef.current,
                                  `perbandingan_baseline_${new Date().toISOString().slice(0, 10)}.png`,
                                  'Perbandingan MAE & RMSE dengan Baseline (Data Uji, mg/L)',
                                  [
                                    { label: 'MAE (mg/L)', color: '#0d9488' },
                                    { label: 'RMSE (mg/L)', color: '#2563eb' },
                                  ]
                                )
                              }
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-cyan-600 rounded hover:bg-cyan-500 transition-colors"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Unduh Grafik Baseline (PNG)
                            </button>
                            <button
                              type="button"
                              onClick={downloadTestMetricsCsv}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
                            >
                              <Download className="w-3.5 h-3.5" />
                              Unduh Tabel Metrik (CSV)
                            </button>
                          </div>
                        </div>

                        <div className="overflow-x-auto border border-slate-200 dark:border-slate-800 rounded">
                          <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                            <thead className="bg-slate-100 dark:bg-[#111827] text-slate-600 dark:text-slate-300 border-b border-slate-200 dark:border-slate-800">
                              <tr>
                                <th className="px-3 py-2 font-semibold">Model</th>
                                <th className="px-3 py-2 font-semibold text-right">MAE (mg/L)</th>
                                <th className="px-3 py-2 font-semibold text-right">MSE</th>
                                <th className="px-3 py-2 font-semibold text-right">RMSE (mg/L)</th>
                                <th className="px-3 py-2 font-semibold text-right">MAPE (%)</th>
                                <th className="px-3 py-2 font-semibold text-right">R²</th>
                                <th className="px-3 py-2 font-semibold text-right">vs Naif (%)</th>
                                <th className="px-3 py-2 font-semibold text-right">MAE +30m</th>
                                <th className="px-3 py-2 font-semibold text-right">RMSE +30m</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 text-slate-800 dark:text-slate-200">
                              {testMetricsTable.map((row) => (
                                <tr key={row.Model} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                                  <td className="px-3 py-2 font-semibold whitespace-nowrap">{row.Model}</td>
                                  <td className="px-3 py-2 text-right">{row['MAE (mg/L)'].toFixed(4)}</td>
                                  <td className="px-3 py-2 text-right">{row.MSE !== null && row.MSE !== undefined ? row.MSE.toFixed(6) : '-'}</td>
                                  <td className="px-3 py-2 text-right">{row['RMSE (mg/L)'] !== null && row['RMSE (mg/L)'] !== undefined ? row['RMSE (mg/L)'].toFixed(4) : '-'}</td>
                                  <td className="px-3 py-2 text-right">{row['MAPE (%)'] !== null && row['MAPE (%)'] !== undefined ? `${row['MAPE (%)'].toFixed(2)}%` : '-'}</td>
                                  <td className="px-3 py-2 text-right">{row.R2 !== null && row.R2 !== undefined ? row.R2.toFixed(4) : '-'}</td>
                                  <td className="px-3 py-2 text-right">
                                    {row['Perbaikan vs Naif (%)'] !== null && row['Perbaikan vs Naif (%)'] !== undefined
                                      ? `${row['Perbaikan vs Naif (%)'] >= 0 ? '+' : ''}${row['Perbaikan vs Naif (%)'].toFixed(1)}%`
                                      : '-'}
                                  </td>
                                  <td className="px-3 py-2 text-right">{row['MAE +30m (mg/L)'] !== null && row['MAE +30m (mg/L)'] !== undefined ? row['MAE +30m (mg/L)'].toFixed(4) : '-'}</td>
                                  <td className="px-3 py-2 text-right">{row['RMSE +30m (mg/L)'] !== null && row['RMSE +30m (mg/L)'] !== undefined ? row['RMSE +30m (mg/L)'].toFixed(4) : '-'}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>

                        {(() => {
                          const w = 960;
                          const h = 230;
                          const pL = 56;
                          const pR = 24;
                          const pT = 22;
                          const pB = 46;
                          const maxVal = Math.max(
                            0.01,
                            ...testMetricsTable.map((r) => Math.max(r['MAE (mg/L)'], r['RMSE (mg/L)'] ?? 0))
                          ) * 1.18;
                          const n = testMetricsTable.length;
                          const groupW = (w - pL - pR) / Math.max(n, 1);
                          const hasRmse = testMetricsTable.some((r) => r['RMSE (mg/L)'] !== null && r['RMSE (mg/L)'] !== undefined);
                          const barW = Math.min(44, groupW * (hasRmse ? 0.3 : 0.45));
                          const toY = (v: number) => pT + (1 - v / maxVal) * (h - pT - pB);
                          const baseY = h - pB;
                          return (
                            <svg ref={baselineBarSvgRef} viewBox={`0 0 ${w} ${h}`} className="w-full h-56">
                              {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
                                const tv = t * maxVal;
                                return (
                                  <g key={idx}>
                                    <line x1={pL} x2={w - pR} y1={toY(tv)} y2={toY(tv)} stroke={isDark ? '#1e293b' : '#e2e8f0'} strokeWidth="1" />
                                    <text x={pL - 8} y={toY(tv) + 4} textAnchor="end" fill="#64748b" style={{ fontFamily: 'monospace', fontSize: '10px' }}>
                                      {tv.toFixed(4)}
                                    </text>
                                  </g>
                                );
                              })}
                              {testMetricsTable.map((r, i) => {
                                const cx = pL + (i + 0.5) * groupW;
                                const maeH = baseY - toY(r['MAE (mg/L)']);
                                const rmseVal = r['RMSE (mg/L)'];
                                const rmseH = rmseVal !== null && rmseVal !== undefined ? baseY - toY(rmseVal) : 0;
                                return (
                                  <g key={r.Model}>
                                    <rect
                                      x={hasRmse ? cx - barW - 2 : cx - barW / 2}
                                      y={toY(r['MAE (mg/L)'])}
                                      width={barW}
                                      height={Math.max(1, maeH)}
                                      fill="#0d9488"
                                      rx="2"
                                    />
                                    <text
                                      x={hasRmse ? cx - barW / 2 - 2 : cx}
                                      y={toY(r['MAE (mg/L)']) - 4}
                                      textAnchor="middle"
                                      fill="#0d9488"
                                      style={{ fontFamily: 'monospace', fontSize: '9px' }}
                                    >
                                      {r['MAE (mg/L)'].toFixed(4)}
                                    </text>
                                    {hasRmse && rmseVal !== null && rmseVal !== undefined && (
                                      <>
                                        <rect
                                          x={cx + 2}
                                          y={toY(rmseVal)}
                                          width={barW}
                                          height={Math.max(1, rmseH)}
                                          fill="#2563eb"
                                          rx="2"
                                        />
                                        <text
                                          x={cx + barW / 2 + 2}
                                          y={toY(rmseVal) - 4}
                                          textAnchor="middle"
                                          fill="#3b82f6"
                                          style={{ fontFamily: 'monospace', fontSize: '9px' }}
                                        >
                                          {rmseVal.toFixed(4)}
                                        </text>
                                      </>
                                    )}
                                    <text x={cx} y={h - 14} textAnchor="middle" fill="#64748b" style={{ fontFamily: 'sans-serif', fontSize: '10px' }}>
                                      {r.Model}
                                    </text>
                                  </g>
                                );
                              })}
                            </svg>
                          );
                        })()}
                      </div>
                    )}
                  </div>
                )}

                <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
                  <div className="px-5 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                        Tabel Data Riwayat — Seluruh data riwayat
                      </h3>
                      <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                        Menampilkan {tableRowsDesc.length} baris terbaru dari Firebase / CSV
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={downloadHistoryCsv}
                      className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-700 dark:text-slate-100 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Unduh Data Ini (CSV)
                    </button>
                  </div>

                  <div className="overflow-x-auto max-h-[440px]">
                    <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                      <thead className="bg-slate-100 dark:bg-[#111827] text-slate-600 dark:text-slate-300 sticky top-0 border-b border-slate-200 dark:border-slate-800">
                        <tr>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap">Waktu (WIB)</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">Suhu (°C)</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">pH Air</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">Amonia NH3 (ppm)</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap">Status</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap">ID Data</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">nh3_mgl</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-center">ph_sensor</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-center">suhu_sensor</th>
                          <th className="px-4 py-2.5 font-semibold whitespace-nowrap text-right">tan</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 text-slate-800 dark:text-slate-200">
                        {tableRowsDesc.slice(0, 300).map((r) => (
                          <tr key={`${r.idData}_${r.waktuAsli}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                            <td className="px-4 py-2 whitespace-nowrap">{r.waktuAsli}</td>
                            <td className="px-4 py-2 whitespace-nowrap text-right">{r.suhu ?? '-'}</td>
                            <td className="px-4 py-2 whitespace-nowrap text-right">
                              {r.ph !== null ? r.ph.toFixed(4) : '-'}
                            </td>
                            <td className="px-4 py-2 whitespace-nowrap text-right">
                              {r.nh3Ppm !== null ? r.nh3Ppm.toFixed(4) : '-'}
                            </td>
                            <td className="px-4 py-2 whitespace-nowrap">{r.status || '-'}</td>
                            <td className="px-4 py-2 whitespace-nowrap text-slate-500 dark:text-slate-400">{r.idData}</td>
                            <td className="px-4 py-2 whitespace-nowrap text-right">
                              {r.nh3 !== null ? r.nh3.toFixed(4) : '-'}
                            </td>
                            <td className="px-4 py-2 whitespace-nowrap text-center">
                              <input type="checkbox" checked={Boolean(r.phSensor)} readOnly className="accent-cyan-500" />
                            </td>
                            <td className="px-4 py-2 whitespace-nowrap text-center">
                              <input type="checkbox" checked={Boolean(r.suhuSensor)} readOnly className="accent-cyan-500" />
                            </td>
                            <td className="px-4 py-2 whitespace-nowrap text-right">{r.tan ?? '-'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {tab === 'berkas' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-4 bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md divide-y divide-slate-200 dark:divide-slate-800 self-start">
              {PROJECT_FILES.map((file) => {
                const active = selectedFile.name === file.name;
                return (
                  <button
                    key={file.name}
                    type="button"
                    onClick={() => setSelectedFile(file)}
                    className={`w-full text-left px-4 py-3 transition-colors ${
                      active
                        ? 'bg-cyan-600 text-white'
                        : 'hover:bg-slate-50 dark:hover:bg-slate-800/60 text-slate-900 dark:text-slate-100'
                    }`}
                  >
                    <div className="text-xs font-mono font-semibold">{file.name}</div>
                    <div className={`text-xs mt-0.5 ${active ? 'text-cyan-100' : 'text-slate-500 dark:text-slate-400'}`}>
                      {file.role}
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="lg:col-span-8 bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-4">
                <div>
                  <div className="text-sm font-mono font-semibold text-slate-900 dark:text-slate-100">
                    {selectedFile.name}
                  </div>
                  <div className="text-xs text-slate-500 dark:text-slate-400">{selectedFile.role}</div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => copyFileContent(selectedFile)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-200 dark:hover:bg-slate-700 whitespace-nowrap"
                  >
                    {copiedName === selectedFile.name ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-500" />
                        Tersalin
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Salin
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadFileContent(selectedFile)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-cyan-600 rounded hover:bg-cyan-500 whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Unduh
                  </button>
                </div>
              </div>
              <pre className="p-4 text-xs font-mono text-slate-800 dark:text-slate-200 bg-slate-50 dark:bg-[#07090E] overflow-x-auto max-h-[600px] leading-relaxed">
                {selectedFile.content}
              </pre>
            </div>
          </div>
        )}

        {tab === 'panduan' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-6 space-y-4">
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                1. Push Proyek ke GitHub dari Windows
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                Unduh berkas dari tab <strong>Berkas Python</strong> ke folder <span className="font-mono">Time-Series-Library</span> (atau folder proyek khusus). Buat repositori baru di GitHub, lalu jalankan perintah ini di terminal:
              </p>
              <pre className="p-3 text-xs font-mono bg-slate-900 dark:bg-[#07090E] text-slate-100 border border-slate-800 rounded overflow-x-auto">
{`git init
git add config.py dashboard.py predict_loop.py latih_terus.py simulasi.py jalankan_semua.bat requirements.txt README.md .gitignore .env.example .streamlit/config.toml .streamlit/secrets.toml.example
git commit -m "Sistem pemantau amonia kolam nila"
git branch -M main
git remote add origin https://github.com/USERNAME/NAMA-REPO.git
git push -u origin main`}
              </pre>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                File <span className="font-mono">.gitignore</span> otomatis menahan file rahasia (<span className="font-mono">.env</span>, JSON service account, <span className="font-mono">secrets.toml</span>) agar tidak ikut ter-upload ke GitHub.
              </p>
            </div>

            <div className="bg-white dark:bg-[#0f172a] border border-slate-200 dark:border-slate-800 rounded-md p-6 space-y-4">
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                2. Publish Online di Streamlit Community Cloud
              </h2>
              <ol className="text-xs text-slate-600 dark:text-slate-300 space-y-2 list-decimal list-inside leading-relaxed">
                <li>
                  Buka <span className="font-mono text-cyan-500">https://share.streamlit.io</span> dan login memakai akun GitHub Anda.
                </li>
                <li>
                  Klik <strong>Create app</strong> → pilih repositori GitHub Anda, branch <span className="font-mono">main</span>, dan Main file path: <span className="font-mono">dashboard.py</span>.
                </li>
                <li>
                  Buka <strong>Advanced settings → Secrets</strong>, tempel isi <span className="font-mono">.streamlit/secrets.toml.example</span> lalu lengkapi bagian <span className="font-mono">[firebase.service_account]</span> dari file JSON Firebase Anda.
                </li>
                <li>
                  Klik <strong>Deploy</strong>. Untuk menampilkan hasil prediksi secara online, jalankan <span className="font-mono">jalankan_semua.bat</span> di Windows sehingga <span className="font-mono">predict_loop.py</span> menyinkronkan prediksi ke node <span className="font-mono">/prediksi_live</span>.
                </li>
              </ol>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
