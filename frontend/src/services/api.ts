import type {
  AssessmentRequest, AssessmentResponse, PatientSummaryItem,
  PatientFullProfile, ModelLaboratoryReport
} from '../types';

const API_BASE_URL = 'http://127.0.0.1:8000/api/v1';

export class ApiService {
  private static async request<T>(endpoint: string, options?: RequestInit): Promise<T> {
    try {
      const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        headers: {
          'Content-Type': 'application/json',
          ...(options?.headers || {})
        },
        ...options
      });

      if (!response.ok) {
        const errorBody = await response.json().catch(() => ({}));
        throw new Error(errorBody.detail || `HTTP error ${response.status}: ${response.statusText}`);
      }

      return await response.json();
    } catch (err: any) {
      console.error(`API Request to ${endpoint} failed:`, err);
      throw err;
    }
  }

  // Assessment & ML Laboratory
  static async runAssessment(data: AssessmentRequest): Promise<AssessmentResponse> {
    return this.request<AssessmentResponse>('/assess', {
      method: 'POST',
      body: JSON.stringify(data)
    });
  }

  static async getModelLaboratory(): Promise<ModelLaboratoryReport> {
    return this.request<ModelLaboratoryReport>('/models/laboratory');
  }

  // Patients
  static async getPatients(): Promise<PatientSummaryItem[]> {
    return this.request<PatientSummaryItem[]>('/patients');
  }

  static async getPatientProfile(patientId: string): Promise<PatientFullProfile> {
    return this.request<PatientFullProfile>(`/patients/${patientId}`);
  }

  // FHIR Interoperability
  static async importFHIRBundle(bundle: any): Promise<AssessmentRequest> {
    return this.request<AssessmentRequest>('/fhir/import', {
      method: 'POST',
      body: JSON.stringify({ fhir_bundle: bundle })
    });
  }

  static async getSampleFHIRBundle(): Promise<any> {
    return this.request<any>('/fhir/sample-bundle');
  }

  // Guidelines
  static async searchGuidelines(query: string = ''): Promise<any[]> {
    return this.request<any[]>(`/guidelines/search?q=${encodeURIComponent(query)}`);
  }
}
