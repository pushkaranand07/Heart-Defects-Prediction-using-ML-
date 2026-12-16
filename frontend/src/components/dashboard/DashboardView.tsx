import React from 'react';
import {
  Users,
  AlertTriangle,
  Activity,
  HeartPulse,
  ArrowRight,
  TrendingUp,
  ShieldCheck,
  Stethoscope,
  Clock
} from 'lucide-react';
import { PatientSummaryItem } from '../../types';

interface DashboardViewProps {
  patients: PatientSummaryItem[];
  onSelectPatient: (patientId: string) => void;
  onStartAssessment: () => void;
}

export const DashboardView: React.FC<DashboardViewProps> = ({
  patients,
  onSelectPatient,
  onStartAssessment
}) => {
  const highRiskPatients = patients.filter(p => p.latest_risk_score >= 0.60);
  const moderatePatients = patients.filter(p => p.latest_risk_score >= 0.40 && p.latest_risk_score < 0.60);

  return (
    <div className="space-y-6">
      {/* Top Clinical Header & Call-to-Action */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 p-6 rounded-2xl bg-gradient-to-r from-slate-800/90 via-slate-800/60 to-sky-950/40 border border-slate-700/60 shadow-lg">
        <div className="space-y-1">
          <div className="flex items-center space-x-2">
            <span className="text-xs font-semibold px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
              Department of Cardiology
            </span>
            <span className="text-xs text-slate-400">Shift Active</span>
          </div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Good morning, Dr. Sharma</h2>
          <p className="text-sm text-slate-400">
            {highRiskPatients.length} patients require immediate cardiovascular triage review today.
          </p>
        </div>
        <button
          onClick={onStartAssessment}
          className="flex items-center space-x-2 px-5 py-3 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-600 hover:from-sky-400 hover:to-indigo-500 text-white text-sm font-semibold shadow-lg shadow-sky-500/25 transition-all duration-150 shrink-0"
        >
          <Stethoscope className="w-4 h-4" />
          <span>New Patient Assessment</span>
          <ArrowRight className="w-4 h-4 ml-1" />
        </button>
      </div>

      {/* KPI Stats Overview */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card p-5 border-slate-700/60 flex items-center justify-between">
          <div className="space-y-1">
            <span className="text-xs font-medium text-slate-400">Monitored Cohort</span>
            <div className="text-2xl font-bold text-white">{patients.length}</div>
            <span className="text-[11px] text-slate-400 flex items-center">
              Active registered records
            </span>
          </div>
          <div className="w-12 h-12 rounded-xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-400">
            <Users className="w-6 h-6" />
          </div>
        </div>

        <div className="glass-card p-5 border-slate-700/60 flex items-center justify-between">
          <div className="space-y-1">
            <span className="text-xs font-medium text-slate-400">High Risk Queue</span>
            <div className="text-2xl font-bold text-rose-400">{highRiskPatients.length}</div>
            <span className="text-[11px] text-rose-400/80 flex items-center">
              Requires clinical audit
            </span>
          </div>
          <div className="w-12 h-12 rounded-xl bg-rose-500/10 border border-rose-500/20 flex items-center justify-center text-rose-400">
            <AlertTriangle className="w-6 h-6" />
          </div>
        </div>

        <div className="glass-card p-5 border-slate-700/60 flex items-center justify-between">
          <div className="space-y-1">
            <span className="text-xs font-medium text-slate-400">Model ROC-AUC</span>
            <div className="text-2xl font-bold text-indigo-400">0.894</div>
            <span className="text-[11px] text-slate-400">5-Fold Stratified CV</span>
          </div>
          <div className="w-12 h-12 rounded-xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400">
            <Activity className="w-6 h-6" />
          </div>
        </div>

        <div className="glass-card p-5 border-slate-700/60 flex items-center justify-between">
          <div className="space-y-1">
            <span className="text-xs font-medium text-slate-400">Brier Score Calibration</span>
            <div className="text-2xl font-bold text-emerald-400">0.108</div>
            <span className="text-[11px] text-emerald-400/80">Sigmoid calibrated</span>
          </div>
          <div className="w-12 h-12 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
            <ShieldCheck className="w-6 h-6" />
          </div>
        </div>
      </div>

      {/* Priority Patient Triage Queue */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-base font-bold text-white flex items-center space-x-2">
              <HeartPulse className="w-5 h-5 text-rose-500" />
              <span>Priority Patient Triage Queue</span>
            </h3>
            <p className="text-xs text-slate-400">
              Patients ranked by latest calibrated cardiovascular probability and active clinical alert flags.
            </p>
          </div>
          <span className="text-xs font-semibold px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 border border-slate-700">
            Showing {patients.length} records
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-700/60 text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                <th className="py-3 px-4">Patient Record</th>
                <th className="py-3 px-4">Age / Sex</th>
                <th className="py-3 px-4">Last Assessment</th>
                <th className="py-3 px-4">Calibrated Risk</th>
                <th className="py-3 px-4">Triage Category</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800 text-sm">
              {patients.map((p) => {
                const isHigh = p.latest_risk_score >= 0.60;
                const isModerate = p.latest_risk_score >= 0.40 && p.latest_risk_score < 0.60;

                return (
                  <tr
                    key={p.id}
                    className="hover:bg-slate-800/40 transition-colors group cursor-pointer"
                    onClick={() => onSelectPatient(p.id)}
                  >
                    <td className="py-3.5 px-4 font-semibold text-white flex items-center space-x-3">
                      <div className="w-8 h-8 rounded-lg bg-slate-700/60 flex items-center justify-center text-xs font-bold text-slate-300 group-hover:bg-sky-500/20 group-hover:text-sky-400 transition-colors">
                        {p.name.split(' ').map(n => n[0]).join('')}
                      </div>
                      <div>
                        <div>{p.name}</div>
                        <div className="text-xs text-slate-400 font-mono">{p.id}</div>
                      </div>
                    </td>
                    <td className="py-3.5 px-4 text-slate-300">
                      {p.age} yrs • {p.sex}
                    </td>
                    <td className="py-3.5 px-4 text-slate-400 text-xs flex items-center space-x-1">
                      <Clock className="w-3.5 h-3.5 text-slate-400 inline" />
                      <span>{p.last_assessment_date}</span>
                    </td>
                    <td className="py-3.5 px-4 font-mono font-bold">
                      <span className={isHigh ? 'text-rose-400' : (isModerate ? 'text-amber-400' : 'text-emerald-400')}>
                        {(p.latest_risk_score * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3.5 px-4">
                      <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold border ${
                        isHigh
                          ? 'bg-rose-500/10 text-rose-400 border-rose-500/30'
                          : isModerate
                          ? 'bg-amber-500/10 text-amber-400 border-amber-500/30'
                          : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                      }`}>
                        {p.latest_risk_category}
                      </span>
                    </td>
                    <td className="py-3.5 px-4 text-right">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectPatient(p.id);
                        }}
                        className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-sky-600 hover:text-white text-xs font-medium text-slate-300 border border-slate-700 transition-colors inline-flex items-center space-x-1"
                      >
                        <span>Open Record</span>
                        <ArrowRight className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
