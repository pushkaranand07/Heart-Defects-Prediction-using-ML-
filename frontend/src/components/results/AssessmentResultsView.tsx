import React, { useState } from 'react';
import {
  HeartPulse,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  Activity,
  Sparkles,
  Printer,
  ChevronRight,
  TrendingDown,
  Info,
  BookOpen,
  ArrowLeft,
  FileText
} from 'lucide-react';
import { AssessmentResponse } from '../../types';

interface AssessmentResultsViewProps {
  result: AssessmentResponse;
  onBack: () => void;
}

export const AssessmentResultsView: React.FC<AssessmentResultsViewProps> = ({
  result,
  onBack
}) => {
  const [showPrintModal, setShowPrintModal] = useState(false);
  const [simulatedRisk, setSimulatedRisk] = useState<number | null>(null);

  const riskPercent = (result.calibrated_risk * 100);
  const [ciLower, ciUpper] = result.confidence_interval;

  const isCritical = result.risk_category === 'CRITICAL';
  const isHigh = result.risk_category === 'HIGH';
  const isElevated = result.risk_category === 'ELEVATED';
  const isModerate = result.risk_category === 'MODERATE';
  const isLow = result.risk_category === 'LOW';

  const getThemeColor = () => {
    if (isCritical || isHigh) return 'rose';
    if (isElevated) return 'amber';
    if (isModerate) return 'sky';
    return 'emerald';
  };

  const theme = getThemeColor();

  const handlePrint = () => {
    window.print();
  };

  // Add ESC key listener to easily dismiss modal
  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && showPrintModal) {
        setShowPrintModal(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [showPrintModal]);

  return (
    <div className="space-y-6">
      {/* Top Action Bar */}
      <div className="flex items-center justify-between p-4 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg">
        <button
          onClick={onBack}
          className="flex items-center space-x-2 px-3 py-1.5 rounded-xl bg-slate-700/60 hover:bg-slate-700 text-slate-200 text-xs font-semibold transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Edit Patient Biomarkers</span>
        </button>

        <div className="flex items-center space-x-3">
          <div className="text-right hidden sm:block">
            <div className="text-xs font-bold text-white">{result.patient_name}</div>
            <div className="text-[10px] text-slate-400 font-mono">ID: {result.patient_id} • {result.timestamp}</div>
          </div>
          <button
            onClick={() => setShowPrintModal(true)}
            className="flex items-center space-x-1.5 px-4 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold shadow-md transition-colors"
          >
            <Printer className="w-3.5 h-3.5" />
            <span>Generate Clinical Report</span>
          </button>
        </div>
      </div>

      {/* Primary Risk Stratification Gauge & Uncertainty Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Risk Score Card */}
        <div className="lg:col-span-2 glass-panel p-6 space-y-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <HeartPulse className={`w-5 h-5 text-${theme}-400`} />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">
                Cardiovascular Disease Probability
              </h3>
            </div>
            <span className={`px-3 py-1 rounded-full text-xs font-bold border ${
              isCritical || isHigh
                ? 'bg-rose-500/10 text-rose-400 border-rose-500/30'
                : isElevated
                ? 'bg-amber-500/10 text-amber-400 border-amber-500/30'
                : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
            }`}>
              {result.risk_category} RISK PROFILE
            </span>
          </div>

          <div className="flex flex-col sm:flex-row items-baseline sm:items-end justify-between gap-2 border-b border-slate-700/60 pb-4">
            <div>
              <div className="text-4xl sm:text-5xl font-extrabold font-mono tracking-tight text-white flex items-baseline space-x-2">
                <span className={`text-${theme}-400`}>{riskPercent.toFixed(1)}%</span>
                <span className="text-xs text-slate-400 font-normal">calibrated risk</span>
              </div>
              <p className="text-xs text-slate-400 mt-1">
                95% Confidence Interval: <span className="font-mono text-slate-300">[{(ciLower * 100).toFixed(1)}% - {(ciUpper * 100).toFixed(1)}%]</span>
              </p>
            </div>

            <div className="text-xs text-slate-400 text-left sm:text-right">
              <div>Model: <span className="text-slate-200 font-semibold">{result.model_used}</span></div>
              <div>Algorithm: <span className="text-slate-200">Ensemble v2.1 (Sigmoid Calibrated)</span></div>
            </div>
          </div>

          {/* Visual Risk Meter */}
          <div className="space-y-2">
            <div className="w-full h-3 bg-slate-900 rounded-full overflow-hidden relative border border-slate-700">
              <div
                className="h-full rounded-full transition-all duration-700 bg-gradient-to-r from-emerald-500 via-amber-500 to-rose-500"
                style={{ width: `${Math.min(100, Math.max(5, riskPercent))}%` }}
              />
            </div>
            <div className="flex justify-between text-[10px] text-slate-400 font-semibold px-1">
              <span>0% (Optimal)</span>
              <span>20% (Moderate)</span>
              <span>40% (Elevated)</span>
              <span>60% (High)</span>
              <span>80%+ (Critical)</span>
            </div>
          </div>

          <p className="text-xs text-slate-300 leading-relaxed bg-slate-900/60 p-3.5 rounded-xl border border-slate-800">
            {result.clinical_summary.split('\n\n')[0]}
          </p>
        </div>

        {/* Model Uncertainty & Distribution Card */}
        <div className="glass-panel p-6 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <Activity className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">Uncertainty & OOD Analysis</h3>
          </div>

          <div className="space-y-3">
            <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1">
              <div className="text-[11px] text-slate-400 font-semibold">Model Epistemic Uncertainty</div>
              <div className="text-xl font-bold font-mono text-white flex items-center justify-between">
                <span>{(result.uncertainty_score * 100).toFixed(1)}%</span>
                <span className={`text-xs px-2 py-0.5 rounded-md font-semibold ${
                  result.uncertainty_score < 0.30
                    ? 'bg-emerald-500/10 text-emerald-400'
                    : result.uncertainty_score < 0.60
                    ? 'bg-amber-500/10 text-amber-400'
                    : 'bg-rose-500/10 text-rose-400'
                }`}>
                  {result.uncertainty_score < 0.30 ? 'Low / High Confidence' : (result.uncertainty_score < 0.60 ? 'Moderate Confidence' : 'High Uncertainty')}
                </span>
              </div>
            </div>

            <div className={`p-3.5 rounded-xl border text-xs space-y-1.5 ${
              result.is_out_of_distribution
                ? 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
            }`}>
              <div className="font-bold flex items-center space-x-1.5">
                {result.is_out_of_distribution ? (
                  <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                )}
                <span>{result.is_out_of_distribution ? 'Atypical Outlier Pattern' : 'In-Distribution Cohort'}</span>
              </div>
              <p className="text-[11px] text-slate-300 leading-relaxed">
                {result.ood_reason || 'Patient biomarker vectors conform smoothly to the validation baseline training distribution.'}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* SHAP Patient-Level Feature Contributors */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
          <div className="flex items-center space-x-2">
            <Sparkles className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Explainable AI (XAI) — Patient-Specific Risk Contributors
            </h3>
          </div>
          <span className="text-[11px] text-slate-400">Local Directional Attributions</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {result.top_contributors.map((c, idx) => {
            const isIncrease = c.direction === 'increases_risk';
            const isDecrease = c.direction === 'decreases_risk';

            return (
              <div
                key={idx}
                className="p-4 rounded-xl bg-slate-900/60 border border-slate-800/80 space-y-2 hover:border-slate-700 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-white">{c.feature_name}</span>
                  <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full border ${
                    isIncrease
                      ? 'bg-rose-500/10 text-rose-400 border-rose-500/20'
                      : isDecrease
                      ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20'
                      : 'bg-slate-800 text-slate-400 border-slate-700'
                  }`}>
                    {isIncrease ? '▲ Increases Risk' : (isDecrease ? '▼ Lowers Risk' : '• Neutral')}
                  </span>
                </div>

                <div className="flex items-center justify-between text-xs text-slate-400">
                  <span>Patient Value: <strong className="text-slate-200">{String(c.patient_value)}</strong></span>
                  <span className="font-mono text-slate-400">Impact: {(c.impact_score * 100).toFixed(1)}%</span>
                </div>

                <p className="text-[11px] text-slate-400 leading-relaxed border-t border-slate-800/60 pt-2">
                  {c.clinical_note}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      {/* Counterfactual "What-If" Interventions */}
      {result.counterfactuals.length > 0 && (
        <div className="glass-panel p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
            <div className="flex items-center space-x-2">
              <TrendingDown className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">
                Counterfactual Intervention Simulator (What-If Analysis)
              </h3>
            </div>
            <span className="text-[11px] text-emerald-400/80 font-medium">Model Projections Only</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {result.counterfactuals.map((cf, idx) => (
              <div
                key={idx}
                className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2 hover:border-emerald-500/30 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-200">{cf.factor}</span>
                  <span className="text-xs font-bold font-mono text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 px-2 py-0.5 rounded-lg">
                    {cf.projected_risk_change_percent.toFixed(1)}% Projected
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs py-1">
                  <div className="bg-slate-950/60 p-2 rounded-lg">
                    <span className="text-[10px] text-slate-400 block">Baseline Value:</span>
                    <strong className="text-slate-300">{cf.current_value}</strong>
                  </div>
                  <div className="bg-emerald-950/20 p-2 rounded-lg border border-emerald-900/30">
                    <span className="text-[10px] text-emerald-400 block">Target Intervention:</span>
                    <strong className="text-emerald-300">{cf.target_value}</strong>
                  </div>
                </div>

                <p className="text-[11px] text-slate-400 leading-relaxed">
                  {cf.rationale}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Deterministic Clinical Flags & Triage Guidance */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Clinical Flags */}
        <div className="glass-panel p-6 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Deterministic Clinical Rule Flags ({result.clinical_flags.length})
            </h3>
          </div>

          <div className="space-y-3">
            {result.clinical_flags.length === 0 ? (
              <div className="text-xs text-slate-400 p-4 rounded-xl bg-slate-900/50">
                No acute guideline threshold violations detected.
              </div>
            ) : (
              result.clinical_flags.map((flag, idx) => {
                const isCrit = flag.severity === 'CRITICAL';
                return (
                  <div
                    key={idx}
                    className={`p-3.5 rounded-xl border text-xs space-y-1 ${
                      isCrit
                        ? 'bg-rose-500/10 border-rose-500/30'
                        : 'bg-amber-500/10 border-amber-500/30'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className={`font-bold ${isCrit ? 'text-rose-400' : 'text-amber-400'}`}>
                        {flag.title}
                      </span>
                      <span className="text-[10px] text-slate-400 font-mono">{flag.category}</span>
                    </div>
                    <p className="text-[11px] text-slate-300 leading-relaxed">{flag.description}</p>
                    <div className="text-[10px] text-slate-400 font-semibold pt-1">
                      Ref: {flag.guideline_ref}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Triage Actions & Guideline Citations */}
        <div className="glass-panel p-6 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <BookOpen className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Recommended Clinical Triage Pathways
            </h3>
          </div>

          <div className="space-y-3">
            {result.triage_actions.map((action, idx) => (
              <div
                key={idx}
                className="p-3.5 rounded-xl bg-slate-900/60 border border-slate-800 space-y-1.5"
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-white">
                    {action.priority}. {action.title}
                  </span>
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-sky-500/10 text-sky-400 border border-sky-500/20">
                    {action.action_type}
                  </span>
                </div>
                <p className="text-[11px] text-slate-300 leading-relaxed">{action.recommendation}</p>
                <div className="text-[10px] text-emerald-400 font-medium">
                  Evidence Grade: {action.evidence_level}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Clinical Consultation Report Modal */}
      {showPrintModal && (
        <div
          onClick={() => setShowPrintModal(false)}
          className="fixed inset-0 z-50 bg-slate-950/85 backdrop-blur-sm flex items-center justify-center p-4 sm:p-6 overflow-y-auto"
        >
          {/* Floating Escape / Close Button on Backdrop */}
          <button
            onClick={() => setShowPrintModal(false)}
            className="fixed top-4 right-4 z-50 p-2.5 rounded-full bg-slate-800 text-white hover:bg-slate-700 shadow-2xl border border-slate-600 transition-colors flex items-center space-x-1.5 text-xs font-bold"
            title="Press Esc to Close"
          >
            <span>✕ Close</span>
          </button>

          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-white text-slate-900 rounded-2xl max-w-3xl w-full max-h-[90vh] flex flex-col shadow-2xl overflow-hidden border border-slate-200 animate-in fade-in zoom-in duration-150"
          >
            {/* Sticky Header */}
            <div className="p-6 border-b border-slate-200 flex items-center justify-between bg-slate-50 shrink-0">
              <div>
                <h2 className="text-xl font-extrabold text-slate-900 tracking-tight">HEARTGUARD CARDIOVASCULAR REPORT</h2>
                <p className="text-xs text-slate-500">Clinical Decision Support Consultation Record • Non-Diagnostic Triage</p>
              </div>
              <button
                onClick={() => setShowPrintModal(false)}
                className="px-3.5 py-1.5 rounded-xl bg-slate-200 hover:bg-rose-100 hover:text-rose-700 text-slate-700 text-xs font-bold transition-colors flex items-center space-x-1"
              >
                <span>✕ Close</span>
              </button>
            </div>

            {/* Scrollable Modal Content */}
            <div className="p-6 sm:p-8 space-y-6 overflow-y-auto flex-1">
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs bg-slate-50 p-4 rounded-xl border border-slate-200">
                <div><strong>Patient Name:</strong> {result.patient_name}</div>
                <div><strong>Patient ID:</strong> {result.patient_id}</div>
                <div><strong>Date:</strong> {result.timestamp}</div>
                <div><strong>Model Used:</strong> {result.model_used}</div>
                <div><strong>Estimated Risk:</strong> {(result.calibrated_risk * 100).toFixed(1)}%</div>
                <div><strong>Category:</strong> {result.risk_category}</div>
              </div>

              <div className="space-y-3 text-xs">
                <h4 className="font-bold uppercase tracking-wider text-slate-700 border-b pb-1">Executive Clinical Summary</h4>
                <pre className="whitespace-pre-wrap font-sans text-slate-700 text-xs leading-relaxed bg-slate-50 p-4 rounded-xl border border-slate-200">
                  {result.clinical_summary}
                </pre>
              </div>

              <div className="space-y-2 text-xs">
                <h4 className="font-bold uppercase tracking-wider text-slate-700 border-b pb-1">Primary Risk Contributors</h4>
                <ul className="list-disc list-inside space-y-1 text-slate-700">
                  {result.top_contributors.slice(0, 4).map((c, i) => (
                    <li key={i}>
                      <strong>{c.feature_name}:</strong> {String(c.patient_value)} ({c.direction.replace('_', ' ')}) — {c.clinical_note}
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Sticky Footer */}
            <div className="p-4 border-t border-slate-200 bg-slate-50 flex items-center justify-between text-xs shrink-0">
              <span className="text-slate-500 text-[10px] hidden sm:block">
                HeartGuard CDSP v2.0 • Digital Audit Hash: {result.assessment_id}
              </span>
              <div className="flex items-center space-x-2 w-full sm:w-auto justify-end">
                <button
                  onClick={() => setShowPrintModal(false)}
                  className="px-4 py-2 rounded-xl bg-slate-200 hover:bg-slate-300 text-slate-700 text-xs font-semibold transition-colors"
                >
                  Cancel / Close
                </button>
                <button
                  onClick={handlePrint}
                  className="px-5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-semibold transition-colors flex items-center space-x-2 shadow-md"
                >
                  <Printer className="w-4 h-4" />
                  <span>Print Official PDF Record</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
