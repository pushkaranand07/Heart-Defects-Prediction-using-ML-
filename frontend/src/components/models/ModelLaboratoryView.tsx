import React, { useState, useEffect } from 'react';
import {
  FlaskConical,
  Activity,
  CheckCircle2,
  TrendingUp,
  BarChart3,
  Layers,
  ShieldCheck,
  Zap
} from 'lucide-react';
import { ModelLaboratoryReport } from '../../types';
import { ApiService } from '../../services/api';

export const ModelLaboratoryView: React.FC = () => {
  const [report, setReport] = useState<ModelLaboratoryReport | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadLaboratory();
  }, []);

  const loadLaboratory = async () => {
    try {
      setLoading(true);
      const data = await ApiService.getModelLaboratory();
      setReport(data);
    } catch (err) {
      console.error('Failed to load model laboratory:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading || !report) {
    return (
      <div className="flex items-center justify-center p-12 text-slate-400">
        <FlaskConical className="w-6 h-6 animate-spin mr-2 text-sky-400" />
        <span>Loading prospective model laboratory & cross-validation metrics...</span>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400">
            <FlaskConical className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Model Laboratory & Prospective Validation</h2>
            <p className="text-xs text-slate-400">
              5-Fold Stratified Cross-Validation on {report.total_samples} clinical cohort records with sigmoid probability calibration.
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-2 px-3 py-1.5 rounded-xl bg-slate-900/60 border border-slate-700/60 text-xs text-slate-300">
          <ShieldCheck className="w-4 h-4 text-emerald-400" />
          <span>Validated: {report.evaluated_at}</span>
        </div>
      </div>

      {/* Head-to-Head Comparison Table */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
          <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
            <Layers className="w-4 h-4 text-sky-400" />
            <span>Head-to-Head Multi-Model Evaluation</span>
          </h3>
          <span className="text-xs text-slate-400">Out-of-Fold Test Performance</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-700/60 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                <th className="py-3 px-4">Architecture</th>
                <th className="py-3 px-4">Accuracy</th>
                <th className="py-3 px-4">ROC-AUC</th>
                <th className="py-3 px-4">PR-AUC</th>
                <th className="py-3 px-4">Sensitivity (Recall)</th>
                <th className="py-3 px-4">Specificity</th>
                <th className="py-3 px-4">Brier Score</th>
                <th className="py-3 px-4 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800 text-sm">
              {report.models.map((m, idx) => (
                <tr
                  key={idx}
                  className={`hover:bg-slate-800/40 transition-colors ${
                    m.is_selected ? 'bg-sky-500/5' : ''
                  }`}
                >
                  <td className="py-3.5 px-4 font-semibold text-white flex items-center space-x-2">
                    {m.is_selected && <Zap className="w-3.5 h-3.5 text-amber-400" />}
                    <span>{m.model_name}</span>
                  </td>
                  <td className="py-3.5 px-4 font-mono text-slate-300">{(m.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono font-bold text-indigo-400">{m.roc_auc.toFixed(3)}</td>
                  <td className="py-3.5 px-4 font-mono text-slate-300">{m.pr_auc.toFixed(3)}</td>
                  <td className="py-3.5 px-4 font-mono text-emerald-400">{(m.sensitivity * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono text-slate-300">{(m.specificity * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono text-amber-400">{m.brier_score.toFixed(3)}</td>
                  <td className="py-3.5 px-4 text-right">
                    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-semibold ${
                      m.is_selected
                        ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                        : 'bg-slate-800 text-slate-400 border border-slate-700'
                    }`}>
                      {m.is_selected ? 'Validated Primary' : 'Evaluated'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Global Feature Importance Hierarchy */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
          <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center space-x-2">
            <BarChart3 className="w-4 h-4 text-sky-400" />
            <span>Global Gini Feature Importance Ranking (XAI)</span>
          </h3>
          <span className="text-xs text-slate-400">Cohort Biomarker Predictive Weights</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {report.feature_importance_ranking.slice(0, 10).map((feat, idx) => (
            <div
              key={idx}
              className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-white">{idx + 1}. {feat.name}</span>
                <span className="font-mono text-sky-400 font-bold">{(feat.importance * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-sky-500 to-indigo-500 rounded-full"
                  style={{ width: `${feat.importance * 100 * 4}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
