export interface ModelStatus {
  model_loaded: boolean;
  status_code: 'ready' | 'awaiting_model' | 'awaiting_config' | 'load_error' | string;
  message: string;
  models_directory: string;
  model_file_found: string | null;
  config_found: boolean;
  custom_predict_found: boolean;
  framework: string | null;
  model_name: string | null;
  model_version: string | null;
  class_labels: string[] | null;
  preprocessing_configured: boolean;
  score_calibrated: boolean | null;
  flagging_configured: boolean;
  missing_requirements: string[];
}

export interface ValidationCheck {
  check: string;
  status: string;
  detail: string;
}

export interface IntensityStats {
  min: number;
  max: number;
  mean: number;
  std: number;
  median: number;
  background_ratio_pct: number;
}

export interface QualityMetrics {
  opencv_available: boolean;
  laplacian_variance?: number;
}

export interface ScanMetadata {
  filename: string;
  format: string;
  extension: string;
  mode: string;
  width: number;
  height: number;
  dimensions: string;
  channels: number;
  is_grayscale_content: boolean;
  aspect_ratio: string;
  file_size_bytes: number;
  file_size_kb: number;
  dpi: [number, number] | null;
  sha256: string;
  intensity_stats: IntensityStats;
  quality_metrics: QualityMetrics;
  validation_passed: boolean;
  validation_checks: ValidationCheck[];
}

export interface ClassScore {
  label: string;
  score: number;
}

export interface AnalysisResult {
  analysis_status: 'not_analyzed' | 'completed' | 'awaiting_model' | 'awaiting_config' | 'error' | string;
  model_used: string | null;
  model_version: string | null;
  framework: string | null;
  analyzed_at: string | null;
  predicted_label: string | null;
  model_score: number | null;
  score_type: 'calibrated_probability' | 'uncalibrated_model_score' | null;
  score_calibrated: boolean | null;
  class_scores: ClassScore[] | null;
  slice_review_status: string;
  is_flagged: boolean | null;
  flag_reason: string | null;
  requires_radiologist_review: boolean;
  message: string;
  missing_requirements: string[];
}

export interface ReviewSummary {
  scan_id: string;
  generated_at: string;
  analysis_status: string;
  analysis_status_code: string;
  flagged_slices: string;
  flagged_slice_ids: string[];
  model_observations: string[];
  limitations: string[];
  radiologist_review_required: boolean;
  radiologist_review_statement: string;
  formatted_text: string;
}

export interface ScanRecord {
  scan_id: string;
  uploaded_at: string;
  preview_url: string;
  metadata: ScanMetadata;
  analysis: AnalysisResult;
  summary: ReviewSummary;
  radiologist_status: 'pending_review' | 'reviewed' | 'needs_followup' | string;
  radiologist_notes: string;
  reviewed_at?: string;
}

export interface RecentScanItem {
  scan_id: string;
  filename: string;
  dimensions: string;
  format: string;
  uploaded_at: string;
  analysis_status: string;
  predicted_label: string | null;
  is_flagged: boolean | null;
  slice_review_status: string;
  radiologist_status: string;
  preview_url: string;
}

export interface DashboardStats {
  total_scans: number;
  analyzed_scans: number;
  flagged_slices: number;
  awaiting_model_scans: number;
  reviewed_by_radiologist: number;
  recent_scans: RecentScanItem[];
}

export interface DashboardResponse {
  stats: DashboardStats;
  model_status: ModelStatus;
  evaluation_available: boolean;
}

export interface EvaluationMetrics {
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
}

export interface PerClassMetric {
  label: string;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  support?: number | null;
}

export interface EvaluationMetadata {
  model_name: string | null;
  model_version: string | null;
  dataset_name: string | null;
  sample_count: number | null;
  averaging_method: string | null;
  evaluated_at: string | null;
  notes: string | null;
}

export interface EvaluationResponse {
  available: boolean;
  message: string;
  expected_path: string;
  metrics: EvaluationMetrics | null;
  confusion_matrix: number[][] | null;
  class_labels: string[] | null;
  per_class_metrics: PerClassMetric[] | null;
  metadata: EvaluationMetadata | null;
}

export interface IntegrationTemplatesResponse {
  model_config_template: Record<string, unknown>;
  evaluation_results_template: Record<string, unknown>;
}
