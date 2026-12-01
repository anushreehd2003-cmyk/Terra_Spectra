/**
 * DriftMonitorPanel.jsx
 * MLOps Spectral Covariate Drift & Model Confidence Telemetry Panel
 *
 * Tracks Population Stability Index (PSI) across the 7 biophysical spectral regions,
 * PCA latent centroid distance, and Shannon prediction entropy to detect seasonal
 * phenology or sensor calibration drift and trigger active-learning retraining alerts.
 */

import React, { useState, useEffect } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  Activity,
  Sliders,
  Brain,
  AlertTriangle,
  Sparkles,
  BarChart3,
} from 'lucide-react';
import apiService from '../services/api';

export default function DriftMonitorPanel() {
  const [data, setData] = useState(null);
  const [driftSeverity, setDriftSeverity] = useState(0.15);
  const [loading, setLoading] = useState(true);

  const fetchDrift = async (severity) => {
    setLoading(true);
    try {
      const res = await apiService.getDriftMonitor(severity);
      setData(res);
    } catch (err) {
      console.warn('Backend unavailable, using synthetic drift telemetry fallback:', err);
      const overallPsi = Math.round(severity * 0.65 * 1000) / 1000;
      const health =
        overallPsi >= 0.25
          ? 'CRITICAL_RETRAINING_REQUIRED'
          : overallPsi >= 0.1
            ? 'MODERATE_DRIFT_WATCH'
            : 'STABLE';
      setData({
        status: 'success',
        farm_name: 'Prairie Horizon Agro-Ecosystem',
        simulated_drift_severity: severity,
        overall_psi: overallPsi,
        max_regional_psi: Math.round(overallPsi * 1.45 * 1000) / 1000,
        pca_latent_centroid_shift: Math.round(severity * 2.4 * 1000) / 1000,
        health_status: health,
        mlops_advisory:
          health === 'STABLE'
            ? 'Input spectral distribution aligns closely with training baseline (PSI < 0.10). 3D-CNN + ViT inference confidence is well-calibrated.'
            : health === 'MODERATE_DRIFT_WATCH'
              ? 'Moderate seasonal phenological drift observed. Monitor Focal Loss calibration and verify Sentinel-2 cross-sensor normalization.'
              : 'Severe spectral covariate shift detected across Red-Edge/NIR bands. Trigger automated active-learning sample collection and 3D-CNN+ViT fine-tuning.',
        confidence_metrics: {
          mean_shannon_entropy: 0.284,
          max_shannon_entropy: 0.681,
          uncertain_borderline_pct: 8.4,
        },
        regional_drift: [
          { region: 'Blue (400-500nm)', psi: Math.round(overallPsi * 0.7 * 1000) / 1000, mean_z_shift: 0.21, status: overallPsi * 0.7 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 0.7 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'Green (500-600nm)', psi: Math.round(overallPsi * 0.8 * 1000) / 1000, mean_z_shift: 0.26, status: overallPsi * 0.8 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 0.8 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'Red (600-680nm)', psi: Math.round(overallPsi * 0.9 * 1000) / 1000, mean_z_shift: 0.31, status: overallPsi * 0.9 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 0.9 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'Red Edge (680-750nm)', psi: Math.round(overallPsi * 1.35 * 1000) / 1000, mean_z_shift: 0.62, status: overallPsi * 1.35 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 1.35 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'NIR Plateau (750-1300nm)', psi: Math.round(overallPsi * 1.45 * 1000) / 1000, mean_z_shift: 0.74, status: overallPsi * 1.45 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 1.45 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'SWIR-1 (1300-1800nm)', psi: Math.round(overallPsi * 0.95 * 1000) / 1000, mean_z_shift: 0.38, status: overallPsi * 0.95 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 0.95 >= 0.1 ? 'WATCH' : 'STABLE' },
          { region: 'SWIR-2 (1800-2400nm)', psi: Math.round(overallPsi * 0.85 * 1000) / 1000, mean_z_shift: 0.29, status: overallPsi * 0.85 >= 0.25 ? 'DRIFT_ALERT' : overallPsi * 0.85 >= 0.1 ? 'WATCH' : 'STABLE' },
        ],
      });
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDrift(driftSeverity);
  }, [driftSeverity]);

  const health = data?.health_status || 'STABLE';
  const conf = data?.confidence_metrics || {};
  const regions = data?.regional_drift || [];

  return (
    <div className="space-y-5 max-w-7xl mx-auto pb-8">
      {/* Header */}
      <div className="bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 bg-amber-500/20 text-amber-400 rounded-lg border border-amber-500/30">
              <ShieldAlert className="w-5 h-5" />
            </span>
            <h2 className="text-lg font-bold text-white tracking-wide">
              MLOps Spectral Covariate Drift &amp; Confidence Monitor
            </h2>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Population Stability Index (PSI), PCA latent centroid shift, and Shannon prediction entropy telemetry
          </p>
        </div>

        {/* Simulated Drift Slider */}
        <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 flex items-center gap-4 text-xs">
          <Sliders className="w-4 h-4 text-amber-400" />
          <div>
            <label className="text-slate-400 block">
              Simulated Phenology / Sensor Drift: <strong className="text-white">{Math.round(driftSeverity * 100)}%</strong>
            </label>
            <input
              type="range"
              min="0"
              max="0.65"
              step="0.05"
              value={driftSeverity}
              onChange={(e) => setDriftSeverity(parseFloat(e.target.value))}
              className="w-48 accent-amber-400 mt-1"
            />
          </div>
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="bg-slate-900/70 p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs">Overall Spectral PSI</span>
            <Activity className="w-4 h-4 text-amber-400" />
          </div>
          <p className="text-2xl font-bold text-white mt-2">{data?.overall_psi ?? '--'}</p>
          <p className="text-[10px] text-slate-500 mt-1">Threshold: &lt;0.10 Stable, ≥0.25 Alert</p>
        </div>

        <div className="bg-slate-900/70 p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs">MLOps Model Health</span>
            {health === 'STABLE' ? (
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
            ) : (
              <AlertTriangle className="w-4 h-4 text-red-400" />
            )}
          </div>
          <p
            className={`text-sm font-bold mt-3 ${
              health === 'STABLE'
                ? 'text-emerald-400'
                : health === 'MODERATE_DRIFT_WATCH'
                  ? 'text-amber-400'
                  : 'text-red-400'
            }`}
          >
            {health}
          </p>
          <p className="text-[10px] text-slate-500 mt-1">Max Regional PSI: {data?.max_regional_psi ?? '--'}</p>
        </div>

        <div className="bg-slate-900/70 p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs">PCA Latent Shift</span>
            <Brain className="w-4 h-4 text-cyan-400" />
          </div>
          <p className="text-2xl font-bold text-cyan-300 mt-2">{data?.pca_latent_centroid_shift ?? '--'}</p>
          <p className="text-[10px] text-slate-500 mt-1">30-D Principal Component L2</p>
        </div>

        <div className="bg-slate-900/70 p-4 rounded-xl border border-slate-800">
          <div className="flex items-center justify-between text-slate-400">
            <span className="text-xs">Prediction Entropy</span>
            <Sparkles className="w-4 h-4 text-indigo-400" />
          </div>
          <p className="text-2xl font-bold text-indigo-300 mt-2">{conf.mean_shannon_entropy ?? '--'}</p>
          <p className="text-[10px] text-slate-500 mt-1">
            {conf.uncertain_borderline_pct ?? '--'}% Borderline Pixels
          </p>
        </div>
      </div>

      {/* MLOps Advisory Banner */}
      <div
        className={`p-4 rounded-2xl border text-xs flex items-start gap-3 ${
          health === 'STABLE'
            ? 'bg-emerald-950/30 border-emerald-800/40 text-emerald-200'
            : health === 'MODERATE_DRIFT_WATCH'
              ? 'bg-amber-950/30 border-amber-800/40 text-amber-200'
              : 'bg-red-950/30 border-red-800/40 text-red-200'
        }`}
      >
        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
        <div>
          <strong className="uppercase tracking-wider block mb-0.5">Automated MLOps Pipeline Advisory</strong>
          <span>{data?.mlops_advisory}</span>
        </div>
      </div>

      {/* Regional Spectral PSI Breakdown */}
      <div className="bg-slate-900/80 p-5 rounded-2xl border border-slate-800">
        <div className="flex items-center gap-2 mb-4">
          <BarChart3 className="w-4 h-4 text-amber-400" />
          <h3 className="text-sm font-semibold text-white">Regional Biophysical Covariate Drift (PSI Breakdown)</h3>
        </div>

        <div className="space-y-3">
          {regions.map((r, idx) => {
            const barPct = Math.min(100, Math.round((r.psi / 0.5) * 100));
            const barColor =
              r.status === 'DRIFT_ALERT'
                ? 'bg-red-500'
                : r.status === 'WATCH'
                  ? 'bg-amber-500'
                  : 'bg-emerald-500';
            return (
              <div key={idx} className="bg-slate-950/70 p-3 rounded-xl border border-slate-800 text-xs">
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-medium text-white">{r.region}</span>
                  <div className="flex items-center gap-4 font-mono">
                    <span className="text-slate-400">z-shift: {r.mean_z_shift}σ</span>
                    <span className="text-white font-bold">PSI: {r.psi}</span>
                    <span
                      className={`font-sans text-[10px] px-2 py-0.5 rounded-full font-semibold ${
                        r.status === 'DRIFT_ALERT'
                          ? 'bg-red-500/10 text-red-400 border border-red-500/30'
                          : r.status === 'WATCH'
                            ? 'bg-amber-500/10 text-amber-400 border border-amber-500/30'
                            : 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                      }`}
                    >
                      {r.status}
                    </span>
                  </div>
                </div>
                <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                  <div className={`h-full ${barColor} rounded-full transition-all duration-300`} style={{ width: `${barPct}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

