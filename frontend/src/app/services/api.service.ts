import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  DashboardResponse,
  EvaluationResponse,
  IntegrationTemplatesResponse,
  ModelStatus,
  ScanRecord,
} from '../models/api.models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);
  private readonly baseUrl = '/api';

  getHealth(): Observable<{ status: string; model_status: ModelStatus }> {
    return this.http.get<{ status: string; model_status: ModelStatus }>(`${this.baseUrl}/health`);
  }

  getDashboard(): Observable<DashboardResponse> {
    return this.http.get<DashboardResponse>(`${this.baseUrl}/dashboard`);
  }

  getModelStatus(): Observable<ModelStatus> {
    return this.http.get<ModelStatus>(`${this.baseUrl}/model/status`);
  }

  getIntegrationTemplates(): Observable<IntegrationTemplatesResponse> {
    return this.http.get<IntegrationTemplatesResponse>(`${this.baseUrl}/integration/templates`);
  }

  uploadScan(file: File): Observable<ScanRecord> {
    const formData = new FormData();
    formData.append('file', file);
    return this.http.post<ScanRecord>(`${this.baseUrl}/scans/upload`, formData);
  }

  analyzeScan(scanId: string): Observable<ScanRecord> {
    return this.http.post<ScanRecord>(`${this.baseUrl}/scans/${encodeURIComponent(scanId)}/analyze`, {});
  }

  getScans(): Observable<{ count: number; scans: ScanRecord[] }> {
    return this.http.get<{ count: number; scans: ScanRecord[] }>(`${this.baseUrl}/scans`);
  }

  getScan(scanId: string): Observable<ScanRecord> {
    return this.http.get<ScanRecord>(`${this.baseUrl}/scans/${encodeURIComponent(scanId)}`);
  }

  updateRadiologistReview(
    scanId: string,
    radiologistStatus: 'pending_review' | 'reviewed' | 'needs_followup',
    radiologistNotes: string,
  ): Observable<ScanRecord> {
    return this.http.patch<ScanRecord>(`${this.baseUrl}/scans/${encodeURIComponent(scanId)}/review`, {
      radiologist_status: radiologistStatus,
      radiologist_notes: radiologistNotes,
    });
  }

  deleteScan(scanId: string): Observable<{ deleted: boolean; scan_id: string }> {
    return this.http.delete<{ deleted: boolean; scan_id: string }>(
      `${this.baseUrl}/scans/${encodeURIComponent(scanId)}`,
    );
  }

  getEvaluation(): Observable<EvaluationResponse> {
    return this.http.get<EvaluationResponse>(`${this.baseUrl}/evaluation`);
  }

  getExportCsvUrl(): string {
    return `${this.baseUrl}/scans/export.csv`;
  }

  getConfusionMatrixPngUrl(): string {
    return `${this.baseUrl}/evaluation/confusion-matrix.png`;
  }
}
