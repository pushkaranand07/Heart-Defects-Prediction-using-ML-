import React, { useState, useEffect } from 'react';
import {
  User,
  Activity,
  Heart,
  FlaskConical,
  Clock,
  ArrowLeft,
  Calendar,
  Stethoscope,
  TrendingUp,
  AlertCircle
} from 'lucide-react';
import { PatientFullProfile } from '../../types';
import { ApiService } from '../../services/api';

interface PatientProfileViewProps {
  patientId: string;
  onBack: () => void;
  onStartAssessmentForPatient: (profile: PatientFullProfile) => void;
}

export const PatientProfileView: React.FC<PatientProfileViewProps> = ({
  patientId,
  onBack,
  onStartAssessmentForPatient
}) => {
  const [profile, setProfile] = useState<PatientFullProfile | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadProfile();
  }, [patientId]);

  const loadProfile = async () => {
    try {
      setLoading(true);
      const data = await ApiService.getPatientProfile(patientId);
      setProfile(data);
    } catch (err) {
      console.error('Failed to load profile:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading || !profile) {
    return (
      <div className="flex items-center justify-center p-12 text-slate-400">
        <Activity className="w-6 h-6 animate-spin mr-2 text-sky-400" />
        <span>Loading clinical records for {patientId}...</span>
      </div>
    );
  }

  const demo = profile.demographics;
  const vitals = profile.vitals;
  const labs = profile.labs;
  const history = profile.longitudinal_history;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg">
        <div className="flex items-center space-x-4">
          <button
            onClick={onBack}
            className="p-2 rounded-xl bg-slate-700/60 hover:bg-slate-700 text-slate-300 transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
          </button>
          <div className="w-12 h-12 rounded-xl bg-gradient-to-tr from-sky-600 to-indigo-600 flex items-center justify-center text-white font-bold text-lg shadow-md">
            {demo.name ? demo.name.split(' ').map(n => n[0]).join('') : 'P'}
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h2 className="text-xl font-bold text-white tracking-tight">{demo.name}</h2>
              <span className="text-xs font-mono text-slate-400 bg-slate-900/60 px-2 py-0.5 rounded border border-slate-700">
                {demo.patient_id}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              {demo.age} Years • {demo.sex === 1 ? 'Male' : 'Female'} • Smoking: {demo.smoking_status} • Family History: {demo.family_history_cad ? 'Positive' : 'Negative'}
            </p>
          </div>
        </div>

        <button
          onClick={() => onStartAssessmentForPatient(profile)}
          className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-600 hover:from-sky-400 hover:to-indigo-500 text-white text-xs font-bold shadow-lg shadow-sky-500/25 transition-all"
        >
          <Stethoscope className="w-4 h-4" />
          <span>Launch AI Assessment</span>
        </button>
      </div>

      {/* Longitudinal Patient Timeline */}
      <div className="glass-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
          <div className="flex items-center space-x-2">
            <TrendingUp className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Longitudinal Risk Trajectory & Biomarker Timeline
            </h3>
          </div>
          <span className="text-xs text-slate-400">Longitudinal Trend Analysis</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {history.map((entry, idx) => (
            <div
              key={idx}
              className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 space-y-2 hover:border-slate-700 transition-colors"
            >
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="flex items-center space-x-1 font-semibold text-slate-300">
                  <Calendar className="w-3.5 h-3.5 text-sky-400" />
                  <span>{entry.date}</span>
                </span>
                <span className={`font-mono font-bold px-2 py-0.5 rounded ${
                  entry.risk_score >= 0.60
                    ? 'bg-rose-500/10 text-rose-400'
                    : 'bg-emerald-500/10 text-emerald-400'
                }`}>
                  Risk: {(entry.risk_score * 100).toFixed(1)}%
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2 py-1 text-xs border-y border-slate-800/60">
                <div>
                  <span className="text-[10px] text-slate-400 block">Systolic BP</span>
                  <strong className="text-slate-200">{entry.systolic_bp} mmHg</strong>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block">LDL-C</span>
                  <strong className="text-slate-200">{entry.ldl_cholesterol} mg/dL</strong>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block">HbA1c</span>
                  <strong className="text-slate-200">{entry.hba1c}%</strong>
                </div>
              </div>

              <p className="text-[11px] text-slate-400 italic">"{entry.notes}"</p>
            </div>
          ))}
        </div>
      </div>

      {/* Detailed Clinical Panels */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Vitals */}
        <div className="glass-panel p-5 space-y-3">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-2">
            <Activity className="w-4 h-4 text-sky-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Current Vital Signs</h4>
          </div>
          <div className="space-y-2 text-xs">
            <div className="flex justify-between py-1 border-b border-slate-800">
              <span className="text-slate-400">Resting Blood Pressure:</span>
              <span className="font-semibold text-white">{vitals.resting_bp_systolic} / {vitals.resting_bp_diastolic || 80} mm Hg</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800">
              <span className="text-slate-400">Heart Rate (Max/Rest):</span>
              <span className="font-semibold text-white">{vitals.heart_rate} bpm</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Body Mass Index (BMI):</span>
              <span className="font-semibold text-white">{vitals.bmi || 27.5} kg/m²</span>
            </div>
          </div>
        </div>

        {/* Labs */}
        <div className="glass-panel p-5 space-y-3">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-2">
            <FlaskConical className="w-4 h-4 text-indigo-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Laboratory Panel</h4>
          </div>
          <div className="space-y-2 text-xs">
            <div className="flex justify-between py-1 border-b border-slate-800">
              <span className="text-slate-400">Total Serum Cholesterol:</span>
              <span className="font-semibold text-white">{labs.total_cholesterol} mg/dL</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-800">
              <span className="text-slate-400">LDL / HDL / Triglycerides:</span>
              <span className="font-semibold text-white">{labs.ldl_cholesterol || 130} / {labs.hdl_cholesterol || 45} / {labs.triglycerides || 150}</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">HbA1c / eGFR:</span>
              <span className="font-semibold text-white">{labs.hba1c || 5.7}% / {labs.egfr || 85} mL/min</span>
            </div>
          </div>
        </div>

        {/* Known Conditions & Meds */}
        <div className="glass-panel p-5 space-y-3">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-2">
            <Heart className="w-4 h-4 text-rose-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">Conditions & Therapy</h4>
          </div>
          <div className="space-y-2 text-xs">
            <div>
              <span className="text-slate-400 block mb-1">Diagnosed Conditions:</span>
              <div className="flex flex-wrap gap-1">
                {(demo.known_conditions || []).map((c, i) => (
                  <span key={i} className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 text-[10px] font-medium border border-slate-700">
                    {c}
                  </span>
                ))}
              </div>
            </div>
            <div className="pt-1">
              <span className="text-slate-400 block mb-1">Current Medications:</span>
              <div className="flex flex-wrap gap-1">
                {(demo.current_medications || []).map((m, i) => (
                  <span key={i} className="px-2 py-0.5 rounded bg-sky-950/40 text-sky-300 text-[10px] font-medium border border-sky-800/40">
                    {m}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
