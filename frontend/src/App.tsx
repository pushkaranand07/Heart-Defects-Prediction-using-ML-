import React, { useState, useEffect } from 'react';
import { Header } from './components/layout/Header';
import { Sidebar } from './components/layout/Sidebar';
import { DashboardView } from './components/dashboard/DashboardView';
import { AssessmentForm } from './components/assessment/AssessmentForm';
import { AssessmentResultsView } from './components/results/AssessmentResultsView';
import { PatientProfileView } from './components/patients/PatientProfileView';
import { ModelLaboratoryView } from './components/models/ModelLaboratoryView';
import { GuidelinesView } from './components/guidelines/GuidelinesView';
import { ApiService } from './services/api';
import {
  PatientSummaryItem,
  AssessmentRequest,
  AssessmentResponse,
  PatientFullProfile
} from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<string>('dashboard');
  const [patients, setPatients] = useState<PatientSummaryItem[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(null);
  const [assessmentFormData, setAssessmentFormData] = useState<AssessmentRequest | undefined>(undefined);
  const [assessmentResult, setAssessmentResult] = useState<AssessmentResponse | null>(null);
  const [isAssessing, setIsAssessing] = useState<boolean>(false);
  const [appLoading, setAppLoading] = useState<boolean>(true);

  useEffect(() => {
    loadInitialPatients();
  }, []);

  const loadInitialPatients = async () => {
    try {
      setAppLoading(true);
      const data = await ApiService.getPatients();
      setPatients(data);
    } catch (err) {
      console.error('Failed to load patients list:', err);
    } finally {
      setAppLoading(false);
    }
  };

  const handleSelectPatient = (patientId: string) => {
    setSelectedPatientId(patientId);
    setActiveTab('patient-detail');
  };

  const handleStartAssessmentForPatient = (profile: PatientFullProfile) => {
    setAssessmentFormData({
      demographics: profile.demographics,
      vitals: profile.vitals,
      labs: profile.labs,
      ecg_stress: profile.ecg_stress,
      selected_model: 'Random Forest'
    });
    setActiveTab('assessment');
  };

  const handleRunAssessment = async (data: AssessmentRequest) => {
    try {
      setIsAssessing(true);
      const res = await ApiService.runAssessment(data);
      setAssessmentResult(res);
      setActiveTab('results');
      // Refresh patient list in background to update latest risk score
      loadInitialPatients();
    } catch (err: any) {
      alert(`Assessment execution failed: ${err.message || err}`);
    } finally {
      setIsAssessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 flex flex-col font-sans text-slate-100">
      <Header activeTab={activeTab} />

      <div className="flex-1 flex overflow-hidden">
        <Sidebar
          activeTab={activeTab === 'patient-detail' ? 'patients' : (activeTab === 'results' ? 'assessment' : activeTab)}
          setActiveTab={(tab) => {
            if (tab === 'assessment') {
              setAssessmentFormData(undefined);
            }
            setActiveTab(tab);
          }}
          pendingAlertsCount={patients.filter(p => p.latest_risk_score >= 0.60).length}
        />

        <main className="flex-1 overflow-y-auto p-6 md:p-8">
          <div className="max-w-7xl mx-auto">
            {activeTab === 'dashboard' && (
              <DashboardView
                patients={patients}
                onSelectPatient={handleSelectPatient}
                onStartAssessment={() => {
                  setAssessmentFormData(undefined);
                  setActiveTab('assessment');
                }}
              />
            )}

            {activeTab === 'assessment' && (
              <AssessmentForm
                initialData={assessmentFormData}
                onSubmit={handleRunAssessment}
                isLoading={isAssessing}
              />
            )}

            {activeTab === 'results' && assessmentResult && (
              <AssessmentResultsView
                result={assessmentResult}
                onBack={() => setActiveTab('assessment')}
              />
            )}

            {activeTab === 'patients' && (
              <div className="space-y-6">
                <div className="flex items-center justify-between p-5 rounded-2xl bg-slate-800/80 border border-slate-700/60 shadow-lg">
                  <div>
                    <h2 className="text-lg font-bold text-white tracking-tight">Patient Registry & Clinical Records</h2>
                    <p className="text-xs text-slate-400">Cardiology patient longitudinal records with real-time risk indicators.</p>
                  </div>
                  <button
                    onClick={() => {
                      setAssessmentFormData(undefined);
                      setActiveTab('assessment');
                    }}
                    className="px-4 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-xs font-bold transition-colors"
                  >
                    + New Patient Record
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {patients.map((p) => (
                    <div
                      key={p.id}
                      onClick={() => handleSelectPatient(p.id)}
                      className="glass-panel p-5 space-y-3 hover:border-sky-500/50 cursor-pointer transition-all hover:scale-[1.01]"
                    >
                      <div className="flex items-center justify-between">
                        <div className="font-bold text-white text-base">{p.name}</div>
                        <span className="text-xs font-mono text-slate-400 bg-slate-900 px-2 py-0.5 rounded border border-slate-800">
                          {p.id}
                        </span>
                      </div>
                      <div className="text-xs text-slate-400">
                        {p.age} Years • {p.sex} • Last visit: {p.last_assessment_date}
                      </div>
                      <div className="flex items-center justify-between pt-2 border-t border-slate-800 text-xs">
                        <span className="text-slate-400">Latest Risk:</span>
                        <span className={`font-mono font-bold ${
                          p.latest_risk_score >= 0.60 ? 'text-rose-400' : 'text-emerald-400'
                        }`}>
                          {(p.latest_risk_score * 100).toFixed(1)}% ({p.latest_risk_category})
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeTab === 'patient-detail' && selectedPatientId && (
              <PatientProfileView
                patientId={selectedPatientId}
                onBack={() => setActiveTab('dashboard')}
                onStartAssessmentForPatient={handleStartAssessmentForPatient}
              />
            )}

            {activeTab === 'models' && (
              <ModelLaboratoryView />
            )}

            {activeTab === 'guidelines' && (
              <GuidelinesView />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
