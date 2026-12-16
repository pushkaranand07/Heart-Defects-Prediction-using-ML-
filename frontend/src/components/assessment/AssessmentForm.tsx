import React, { useState } from 'react';
import {
  Stethoscope,
  Activity,
  FlaskConical,
  Heart,
  FileCode2,
  Sparkles,
  AlertCircle,
  Upload,
  CheckCircle2
} from 'lucide-react';
import { AssessmentRequest } from '../../types';
import { ApiService } from '../../services/api';

interface AssessmentFormProps {
  initialData?: AssessmentRequest;
  onSubmit: (data: AssessmentRequest) => void;
  isLoading: boolean;
}

export const AssessmentForm: React.FC<AssessmentFormProps> = ({
  initialData,
  onSubmit,
  isLoading
}) => {
  const [formData, setFormData] = useState<AssessmentRequest>(initialData || {
    demographics: {
      patient_id: 'HG-NEW',
      name: 'Rajesh Kumar',
      age: 57,
      sex: 1,
      smoking_status: 'Current',
      family_history_cad: true,
      known_conditions: ['Stage 2 Hypertension', 'Type 2 Diabetes'],
      current_medications: ['Amlodipine 5mg', 'Metformin 500mg']
    },
    vitals: {
      resting_bp_systolic: 146,
      resting_bp_diastolic: 92,
      heart_rate: 134,
      bmi: 28.4
    },
    labs: {
      total_cholesterol: 242,
      ldl_cholesterol: 158,
      hdl_cholesterol: 36,
      triglycerides: 210,
      fasting_blood_sugar_gt_120: true,
      hba1c: 7.3,
      serum_creatinine: 1.2,
      egfr: 74
    },
    ecg_stress: {
      chest_pain_type: 4, // Asymptomatic
      resting_ecg: 2, // LVH
      exercise_angina: true,
      oldpeak: 2.2,
      slope: 2, // Flat
      num_major_vessels: 2,
      thalassemia: 7 // Reversible Defect
    },
    selected_model: 'Random Forest'
  });

  const [fhirModalOpen, setFhirModalOpen] = useState(false);
  const [fhirLoading, setFhirLoading] = useState(false);
  const [fhirSuccess, setFhirSuccess] = useState(false);

  const handleFhirImport = async () => {
    try {
      setFhirLoading(true);
      const sampleBundle = await ApiService.getSampleFHIRBundle();
      const parsedRequest = await ApiService.importFHIRBundle(sampleBundle);
      setFormData(parsedRequest);
      setFhirSuccess(true);
      setTimeout(() => {
        setFhirSuccess(false);
        setFhirModalOpen(false);
      }, 1200);
    } catch (err) {
      console.error('Failed to import FHIR bundle:', err);
    } finally {
      setFhirLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmit(formData);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* Header Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-400">
            <Stethoscope className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Multi-Parametric Clinical Intake Form</h2>
            <p className="text-xs text-slate-400">Enter patient biomarkers, vitals, and diagnostic stress markers for calibrated risk assessment.</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setFhirModalOpen(true)}
          className="flex items-center space-x-2 px-4 py-2 rounded-xl bg-slate-700/60 hover:bg-slate-700 text-slate-200 border border-slate-600 text-xs font-semibold transition-colors shrink-0"
        >
          <FileCode2 className="w-4 h-4 text-sky-400" />
          <span>Import HL7/FHIR Bundle</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Section 1: Demographics & History */}
        <div className="glass-panel p-5 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <Activity className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">1. Demographics & History</h3>
          </div>

          <div className="space-y-3">
            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Patient Full Name</label>
              <input
                type="text"
                value={formData.demographics.name}
                onChange={(e) => setFormData({
                  ...formData,
                  demographics: { ...formData.demographics, name: e.target.value }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Age (Years)</label>
                <input
                  type="number"
                  min="18"
                  max="100"
                  value={formData.demographics.age}
                  onChange={(e) => setFormData({
                    ...formData,
                    demographics: { ...formData.demographics, age: parseInt(e.target.value) || 50 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Biological Sex</label>
                <select
                  value={formData.demographics.sex}
                  onChange={(e) => setFormData({
                    ...formData,
                    demographics: { ...formData.demographics, sex: parseInt(e.target.value) }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
                >
                  <option value={1}>Male</option>
                  <option value={0}>Female</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Smoking History</label>
                <select
                  value={formData.demographics.smoking_status}
                  onChange={(e) => setFormData({
                    ...formData,
                    demographics: { ...formData.demographics, smoking_status: e.target.value }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
                >
                  <option value="Never">Never</option>
                  <option value="Former">Former</option>
                  <option value="Current">Current Smoker</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Family CAD History</label>
                <select
                  value={formData.demographics.family_history_cad ? 'yes' : 'no'}
                  onChange={(e) => setFormData({
                    ...formData,
                    demographics: { ...formData.demographics, family_history_cad: e.target.value === 'yes' }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
                >
                  <option value="no">No</option>
                  <option value="yes">Yes (Premature CAD)</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Resting SBP (mm Hg)</label>
              <input
                type="number"
                min="70"
                max="240"
                value={formData.vitals.resting_bp_systolic}
                onChange={(e) => setFormData({
                  ...formData,
                  vitals: { ...formData.vitals, resting_bp_systolic: parseFloat(e.target.value) || 120 }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Max Exercise HR (bpm)</label>
              <input
                type="number"
                min="50"
                max="220"
                value={formData.vitals.heart_rate}
                onChange={(e) => setFormData({
                  ...formData,
                  vitals: { ...formData.vitals, heart_rate: parseFloat(e.target.value) || 150 }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
              />
            </div>
          </div>
        </div>

        {/* Section 2: Laboratory Panel */}
        <div className="glass-panel p-5 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <FlaskConical className="w-4 h-4 text-indigo-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">2. Laboratory Intelligence</h3>
          </div>

          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Total Chol (mg/dL)</label>
                <input
                  type="number"
                  min="100"
                  max="600"
                  value={formData.labs.total_cholesterol}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, total_cholesterol: parseFloat(e.target.value) || 200 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">LDL-C (mg/dL)</label>
                <input
                  type="number"
                  min="30"
                  max="400"
                  value={formData.labs.ldl_cholesterol}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, ldl_cholesterol: parseFloat(e.target.value) || 100 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">HDL-C (mg/dL)</label>
                <input
                  type="number"
                  min="15"
                  max="120"
                  value={formData.labs.hdl_cholesterol}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, hdl_cholesterol: parseFloat(e.target.value) || 50 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Triglycerides (mg/dL)</label>
                <input
                  type="number"
                  min="30"
                  max="800"
                  value={formData.labs.triglycerides}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, triglycerides: parseFloat(e.target.value) || 150 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">HbA1c (%)</label>
                <input
                  type="number"
                  step="0.1"
                  min="4.0"
                  max="15.0"
                  value={formData.labs.hba1c}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, hba1c: parseFloat(e.target.value) || 5.6 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">eGFR (mL/min)</label>
                <input
                  type="number"
                  min="10"
                  max="140"
                  value={formData.labs.egfr}
                  onChange={(e) => setFormData({
                    ...formData,
                    labs: { ...formData.labs, egfr: parseFloat(e.target.value) || 90 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Fasting Blood Sugar &gt; 120 mg/dL</label>
              <select
                value={formData.labs.fasting_blood_sugar_gt_120 ? 'yes' : 'no'}
                onChange={(e) => setFormData({
                  ...formData,
                  labs: { ...formData.labs, fasting_blood_sugar_gt_120: e.target.value === 'yes' }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-indigo-500"
              >
                <option value="no">No (Normal &le; 120 mg/dL)</option>
                <option value="yes">Yes (Elevated &gt; 120 mg/dL)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Section 3: Electrocardiography & Stress Test */}
        <div className="glass-panel p-5 space-y-4">
          <div className="flex items-center space-x-2 border-b border-slate-700/60 pb-3">
            <Heart className="w-4 h-4 text-rose-400" />
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">3. Stress & ECG Diagnostics</h3>
          </div>

          <div className="space-y-3">
            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Chest Pain Pattern</label>
              <select
                value={formData.ecg_stress.chest_pain_type}
                onChange={(e) => setFormData({
                  ...formData,
                  ecg_stress: { ...formData.ecg_stress, chest_pain_type: parseInt(e.target.value) }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
              >
                <option value={1}>1: Typical Angina Pectoris</option>
                <option value={2}>2: Atypical Angina</option>
                <option value={3}>3: Non-Anginal Chest Pain</option>
                <option value={4}>4: Asymptomatic Ischemia</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1">Resting 12-Lead ECG</label>
              <select
                value={formData.ecg_stress.resting_ecg}
                onChange={(e) => setFormData({
                  ...formData,
                  ecg_stress: { ...formData.ecg_stress, resting_ecg: parseInt(e.target.value) }
                })}
                className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
              >
                <option value={0}>0: Normal Resting ECG</option>
                <option value={1}>1: ST-T Wave Abnormality</option>
                <option value={2}>2: Left Ventricular Hypertrophy (LVH)</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Exercise Angina</label>
                <select
                  value={formData.ecg_stress.exercise_angina ? 'yes' : 'no'}
                  onChange={(e) => setFormData({
                    ...formData,
                    ecg_stress: { ...formData.ecg_stress, exercise_angina: e.target.value === 'yes' }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
                >
                  <option value="no">No</option>
                  <option value="yes">Yes (Induced)</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">ST Depr. Oldpeak (mm)</label>
                <input
                  type="number"
                  step="0.1"
                  min="0.0"
                  max="6.5"
                  value={formData.ecg_stress.oldpeak}
                  onChange={(e) => setFormData({
                    ...formData,
                    ecg_stress: { ...formData.ecg_stress, oldpeak: parseFloat(e.target.value) || 0.0 }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Fluoroscopy Vessels</label>
                <select
                  value={formData.ecg_stress.num_major_vessels}
                  onChange={(e) => setFormData({
                    ...formData,
                    ecg_stress: { ...formData.ecg_stress, num_major_vessels: parseInt(e.target.value) }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
                >
                  <option value={0}>0 Vessels</option>
                  <option value={1}>1 Vessel</option>
                  <option value={2}>2 Vessels</option>
                  <option value={3}>3 Vessels</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-300 mb-1">Myocardial Perfusion</label>
                <select
                  value={formData.ecg_stress.thalassemia}
                  onChange={(e) => setFormData({
                    ...formData,
                    ecg_stress: { ...formData.ecg_stress, thalassemia: parseInt(e.target.value) }
                  })}
                  className="w-full bg-slate-900/90 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-rose-500"
                >
                  <option value={3}>3: Normal Perfusion</option>
                  <option value={6}>6: Fixed Infarct Defect</option>
                  <option value={7}>7: Reversible Ischemia</option>
                </select>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Action Footer & Model Selector */}
      <div className="p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="flex items-center space-x-3 w-full sm:w-auto">
          <label className="text-xs font-semibold text-slate-300 whitespace-nowrap">Inference Model:</label>
          <select
            value={formData.selected_model}
            onChange={(e) => setFormData({ ...formData, selected_model: e.target.value })}
            className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-sky-500"
          >
            <option value="Random Forest">Random Forest (Calibrated Ensemble)</option>
            <option value="Gradient Boosting">Gradient Boosting Classifier</option>
            <option value="Extra Trees">Extra Trees Ensemble</option>
            <option value="Logistic Regression">Logistic Regression (Standardized)</option>
          </select>
        </div>

        <button
          type="submit"
          disabled={isLoading}
          className="w-full sm:w-auto flex items-center justify-center space-x-2 px-8 py-3.5 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-600 hover:from-sky-400 hover:to-indigo-500 text-white font-bold text-sm shadow-lg shadow-sky-500/25 transition-all duration-150 disabled:opacity-50"
        >
          {isLoading ? (
            <>
              <Sparkles className="w-4 h-4 animate-spin" />
              <span>Analyzing Biomarkers & Simulating Risk...</span>
            </>
          ) : (
            <>
              <Sparkles className="w-4 h-4" />
              <span>Execute Cardiovascular Assessment</span>
            </>
          )}
        </button>
      </div>

      {/* FHIR Modal */}
      {fhirModalOpen && (
        <div
          onClick={() => setFhirModalOpen(false)}
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-slate-900 border border-slate-700 rounded-2xl max-w-lg w-full p-6 space-y-4 shadow-2xl animate-in fade-in zoom-in duration-150"
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center space-x-2 text-white font-bold text-base">
                <FileCode2 className="w-5 h-5 text-sky-400" />
                <span>HL7 / FHIR Ingestion Bridge</span>
              </div>
              <button
                type="button"
                onClick={() => setFhirModalOpen(false)}
                className="text-slate-400 hover:text-white text-xs px-2 py-1 rounded-lg hover:bg-slate-800 transition-colors"
              >
                ✕ Close
              </button>
            </div>

            <p className="text-xs text-slate-300 leading-relaxed">
              HeartGuard ingests standard FHIR JSON bundles containing <code className="text-sky-400">Patient</code>, <code className="text-sky-400">Observation</code> (BP, Lipids, Heart Rate with LOINC codes), and <code className="text-sky-400">Condition</code> resources.
            </p>

            <div className="p-4 rounded-xl bg-slate-800/60 border border-slate-700/60 text-xs text-slate-300 space-y-2">
              <div className="font-semibold text-white">Sample FHIR Test Resource:</div>
              <div className="font-mono text-[11px] text-slate-400 bg-slate-950 p-2.5 rounded-lg overflow-x-auto">
                Patient: Suresh Menon (58M)<br/>
                LOINC 8480-6: Systolic BP 144 mmHg<br/>
                LOINC 2093-3: Cholesterol 235 mg/dL<br/>
                LOINC 13457-7: LDL-C 152 mg/dL
              </div>
            </div>

            <div className="flex items-center justify-end space-x-3 pt-2">
              <button
                type="button"
                onClick={() => setFhirModalOpen(false)}
                className="px-4 py-2 rounded-xl bg-slate-800 text-slate-300 text-xs font-semibold hover:bg-slate-700 transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={fhirLoading || fhirSuccess}
                onClick={handleFhirImport}
                className="flex items-center space-x-2 px-5 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {fhirSuccess ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-emerald-300" />
                    <span>Bundle Loaded Successfully!</span>
                  </>
                ) : (
                  <>
                    <Upload className="w-4 h-4" />
                    <span>{fhirLoading ? 'Parsing Bundle...' : 'Load & Populate Form'}</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </form>
  );
};
