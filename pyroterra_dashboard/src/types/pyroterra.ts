export type PageId =
  | "overview"
  | "projects"
  | "upload"
  | "study-area"
  | "processing"
  | "results"
  | "vegetation"
  | "burn-severity"
  | "boundary-refinement"
  | "similipal"
  | "benchmarking"
  | "satellites"
  | "reports";

export interface NavItem {
  id: PageId;
  label: string;
  shortLabel?: string;
  group: "primary" | "module";
  description: string;
}

export type ImageRole =
  | "pre_fire"
  | "post_fire"
  | "single_scene"
  | "reference_mask"
  | "terrain_5band"
  | "watershed_hybas_l12"
  | "watershed_valid_mask"
  | "visualization_only";

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  api_key_required: boolean;
  research_python_available: boolean;
  frozen_models: string[];
  storage_dir: string;
}

export interface ModelSpec {
  id: "mtu_net" | "siamese_unet" | "wst_mtunet";
  name: string;
  architecture: string;
  description: string;
  required_roles: string[];
  optional_roles: string[];
  requires_terrain: boolean;
  requires_watershed: boolean;
  required_bands: string[];
  input_channels: number;
  terrain_channels: number;
  frozen: boolean;
  checkpoints: Array<{
    seed: number;
    filename: string;
    exists: boolean;
    size_mb: number | null;
    locked_threshold: number;
  }>;
}

export interface StudyArea {
  id: string;
  project_id: string;
  name: string;
  geometry: GeoJSON.Polygon | GeoJSON.MultiPolygon;
  bbox: [number, number, number, number];
  area_ha: number;
  area_km2: number;
  crs: string;
  source: string;
  created_utc?: string;
  updated_utc?: string;
  imagery_downloaded?: boolean;
  note?: string;
}

export interface UploadMetadata {
  format_type?: "geotiff" | "npz";
  detected_format?: string;
  temporal_structure?: string;
  array_keys?: string[];
  arrays?: Record<string, { shape: number[]; dtype: string }>;
  nodata_description?: string;
  georef_recovered?: boolean;
  metadata_source?: string | null;
  width: number;
  height: number;
  band_count: number;
  band_names: Array<string | null>;
  dtype: string;
  crs: string | null;
  resolution: [number, number] | null;
  bounds_native: [number, number, number, number] | null;
  bounds_wgs84: [number, number, number, number] | null;
  corners_wgs84: [number, number][] | null;
  nodata: number | null;
  transform: number[] | null;
}

export interface UploadRecord {
  id: string;
  project_id: string;
  original_filename: string;
  stored_path: string;
  preview_path: string | null;
  preview_url?: string | null;
  file_ext: string;
  file_size_bytes: number;
  sha256: string;
  role: ImageRole;
  classification: "georeferenced_analysis_ready" | "requires_preprocessing" | "visualization_only";
  is_georeferenced: boolean;
  metadata: UploadMetadata;
  validation: {
    status: string;
    is_analysis_ready: boolean;
    has_canonical_9_band_names?: boolean;
    warnings: string[];
    errors: string[];
    preprocessing_operations?: string[];
  };
  coverage?: {
    intersects: boolean;
    coverage_pct_of_study_area: number;
  } | null;
  created_utc: string;
}

export interface JobRecord {
  id: string;
  project_id: string;
  job_type: "preprocess" | "inference";
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  message: string;
  error_detail: string | null;
  params: Record<string, unknown>;
  output: Record<string, unknown> | null;
  created_utc: string;
  started_utc: string | null;
  finished_utc: string | null;
  duration_sec: number | null;
}

export interface ResultMetrics {
  precision: number;
  recall: number;
  dice_f1: number;
  iou: number;
  fp_rate: number;
  pr_auc: number | null;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  evaluated_pixels: number;
  reference_burned_pixels: number;
}

export interface ResultRecord {
  id: string;
  project_id: string;
  job_id: string;
  model_id: string;
  seed: number;
  threshold_used: number;
  burned_pixels: number;
  valid_pixels: number;
  burned_pct_of_valid: number;
  burned_area_ha: number | null;
  has_reference_mask: boolean;
  metrics: ResultMetrics | null;
  artifacts: {
    georeferenced?: boolean;
    device?: string;
    polygon_count?: number;
    reflectance_applied?: string;
    pre_fire_preview_url?: string | null;
    post_fire_preview_url?: string | null;
    pre_fire_corners_wgs84?: [number, number][] | null;
    [k: string]: unknown;
  };
  bounds_wgs84: [number, number][] | null;
  urls?: {
    predicted_mask_png: string;
    confidence_png: string;
    reference_mask_png: string | null;
    predicted_mask_geojson: string | null;
    predicted_mask_tif: string | null;
    probability_map_tif: string | null;
    report_json: string;
    report_csv: string;
    pre_fire_preview_url: string | null;
    post_fire_preview_url: string | null;
  };
  created_utc: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  description: string;
  created_utc: string;
  updated_utc: string;
  upload_count: number;
  job_count: number;
  result_count: number;
  study_area_summary: { area_ha: number; area_km2: number; name: string } | null;
}

export interface ProjectDetail {
  id: string;
  name: string;
  description: string;
  created_utc: string;
  updated_utc: string;
  study_area: StudyArea | null;
  uploads: UploadRecord[];
  jobs: JobRecord[];
  results: ResultRecord[];
}

export interface OverviewResponse {
  api_key_required: boolean;
  stats: {
    projects: number;
    uploads: number;
    georeferenced_uploads: number;
    jobs: number;
    completed_jobs: number;
    results: number;
    total_predicted_burned_ha: number;
  };
  models: ModelSpec[];
  recent_jobs: Array<Pick<JobRecord, "id" | "project_id" | "job_type" | "status" | "progress" | "message" | "duration_sec" | "created_utc">>;
  recent_results: Array<Pick<ResultRecord, "id" | "project_id" | "model_id" | "seed" | "burned_pixels" | "burned_pct_of_valid" | "burned_area_ha" | "has_reference_mask" | "created_utc">>;
  frozen_research_assets: Array<{ id: string; name: string; role: string; available: boolean }>;
}

export interface CompatibilityResponse {
  compatible: boolean;
  model_id: string;
  model_name: string;
  seed: number;
  locked_threshold: number;
  issues: string[];
  warnings: string[];
}

export interface BenchmarkModelSummary {
  id: string;
  name: string;
  label: string;
  color: string;
  params: number;
  uses_terrain: boolean;
  uses_watershed: boolean;
  seeds_completed: number;
  thresholds: Record<string, number>;
  total_eval_sec: number;
  pooled_pr_auc_mean: number;
  pooled_pr_auc_std: number;
  pooled_dice_mean: number;
  pooled_dice_std: number;
  pooled_iou_mean: number;
  pooled_iou_std: number;
  pooled_precision_mean: number;
  pooled_precision_std: number;
  pooled_recall_mean: number;
  pooled_recall_std: number;
  pooled_fp_rate_mean: number;
  pooled_fp_rate_std: number;
  macro_obs_pr_auc_mean: number;
  macro_obs_pr_auc_std: number;
  macro_obs_pr_auc_ci_lo: number;
  macro_obs_pr_auc_ci_hi: number;
  macro_obs_dice_mean: number;
  macro_obs_dice_std: number;
  macro_obs_dice_ci_lo: number;
  macro_obs_dice_ci_hi: number;
  macro_obs_iou_mean: number;
  macro_obs_iou_std: number;
  macro_obs_iou_ci_lo: number;
  macro_obs_iou_ci_hi: number;
  macro_obs_precision_mean: number;
  macro_obs_precision_std: number;
  macro_obs_precision_ci_lo: number;
  macro_obs_precision_ci_hi: number;
  macro_obs_recall_mean: number;
  macro_obs_recall_std: number;
  macro_obs_recall_ci_lo: number;
  macro_obs_recall_ci_hi: number;
  macro_obs_fp_rate_mean: number;
  macro_obs_fp_rate_std: number;
  macro_obs_fp_rate_ci_lo: number;
  macro_obs_fp_rate_ci_hi: number;
  macro_all_pr_auc_mean: number;
  macro_all_pr_auc_std: number;
  macro_all_dice_mean: number;
  macro_all_dice_std: number;
  macro_all_iou_mean: number;
  macro_all_iou_std: number;
  macro_all_precision_mean: number;
  macro_all_precision_std: number;
  macro_all_recall_mean: number;
  macro_all_recall_std: number;
  macro_all_fp_rate_mean: number;
  macro_all_fp_rate_std: number;
}

export interface BenchmarkRankingRow {
  id: string;
  name: string;
  params: number;
  pooled_pr_auc_mean: number;
  macro_obs_pr_auc_mean: number;
  pooled_dice_mean: number;
  pooled_iou_mean: number;
  pooled_precision_mean: number;
  pooled_recall_mean: number;
  pooled_fp_rate_mean: number;
  rank_pooled_pr_auc: number;
  rank_macro_obs_pr_auc: number;
  rank_pooled_dice: number;
  rank_pooled_iou: number;
  rank_pooled_fpr: number;
  avg_rank_core4: number;
}

export interface BenchmarkPairedTest {
  family: string;
  contrast: string;
  lhs: string;
  rhs: string;
  description: string;
  metric: string;
  n: number;
  mean_diff: number;
  median_diff: number;
  ci_lo: number;
  ci_hi: number;
  p_raw: number;
  p_holm: number;
  r_rb: number;
  w: number;
  l: number;
  t: number;
  significant_holm_005: boolean;
}

export interface BenchmarkEventRow {
  event_id: string;
  observable: boolean;
  valid_pos_px: number;
  dnbr_cohen_d: number | null;
  models: Record<string, {
    pr_auc: number | null;
    dice: number | null;
    iou: number | null;
    precision: number | null;
    recall: number | null;
    fp_rate: number | null;
  }>;
}

export interface BenchmarkParityRow {
  id: string;
  seed: number;
  checkpoint_sha256_prefix: string;
  manifest_sha_verified: boolean;
  saved_pooled_pr_auc: number;
  recomp_pooled_pr_auc: number;
  abs_diff_pooled_pr_auc: number;
  saved_macro_obs_pr_auc: number;
  recomp_macro_obs_pr_auc: number;
  abs_diff_macro_obs_pr_auc: number;
  saved_pooled_dice: number;
  recomp_pooled_dice: number;
  abs_diff_pooled_dice: number;
  nb27_max_event_pr_auc_diff: number | null;
  status: string;
}

export interface BenchmarkSummaryResponse {
  benchmark_id: string;
  generated_utc: string;
  total_runtime_sec: number;
  device: string;
  dataset: {
    name: string;
    split: string;
    locked_test_accessed: boolean;
    cohort: {
      total_val_rows_in_manifest: number;
      total_val_events_in_manifest: number;
      eligible_paired_terrain_samples: number;
      eligible_events: number;
      excluded_samples_count: number;
      excluded_reason_summary: string;
      watershed_partial_valid_notes: Array<{ sample_id: string; event_id: string; watershed_invalid_px: number; note: string }>;
    };
    valid_pixels_total: number;
    burned_pixels_total: number;
    burned_prevalence_pct: number;
    observable_events: number;
    non_observable_events: string[];
    observable_rule: string;
  };
  provenance: {
    split_manifest_sha256: string;
    spectral_norm_sha256: string;
    terrain_norm_sha256: string;
    statistical_protocol: string;
    checkpoints: Array<{ id: string; seed: number; filename: string; sha256: string; size_mb: number; locked_threshold: number; best_epoch: number }>;
  };
  models_summary: BenchmarkModelSummary[];
  model_ranking: BenchmarkRankingRow[];
  per_seed: Array<Record<string, unknown>>;
  paired_tests: BenchmarkPairedTest[];
  per_event: BenchmarkEventRow[];
  excluded_samples: Array<Record<string, string>>;
  failed_jobs: Array<Record<string, string>>;
  parity_checks: BenchmarkParityRow[];
  single_sample_cross_check: Array<{ model: string; seed: number; sample_id: string; dice: number; pr_auc: number | null; tp: number; fp: number; tn: number; fn: number }>;
  figures: Record<string, string>;
  scientific_conclusion: {
    any_holm_significant_pairwise_diff: boolean;
    note: string;
    primary_metric_note: string;
  };
}

export interface RefinementProvenance {
  split: "train" | "val" | "test" | "unknown";
  sample_id: string | null;
  event_id: string | null;
  source_filename: string | null;
}

export interface RefinementSource {
  result_id: string;
  project_id: string;
  project_name: string;
  model_id: string;
  seed: number;
  threshold_used: number;
  burned_pixels: number;
  valid_pixels: number;
  burned_area_ha: number | null;
  has_reference_mask: boolean;
  crs: string | null;
  shape: [number, number];
  resolution: [number, number];
  created_utc: string;
  original_metrics: Record<string, number | null> | null;
  provenance?: RefinementProvenance;
}

export interface RefinementParams {
  min_component_pixels: number;
  component_connectivity: 4 | 8;
  opening_radius: number;
  closing_radius: number;
  fill_holes: boolean;
  max_hole_pixels: number;
  smooth_radius: number;
  smooth_iterations: number;
  boundary_tolerance_px: number;
}

export interface RefinementMetricSet {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  evaluated_pixels: number;
  reference_burned_pixels: number;
  precision: number | null;
  recall: number | null;
  dice_f1: number | null;
  iou: number | null;
  fp_rate: number | null;
  boundary_precision: number | null;
  boundary_recall: number | null;
  boundary_f1: number | null;
  pred_boundary_px: number;
  ref_boundary_px: number;
  tolerance_px: number;
}

export interface RefinementRecord {
  id: string;
  project_id: string;
  source_result_id: string;
  model_id: string;
  seed: number;
  params: RefinementParams;
  stats: {
    valid_pixels: number;
    nodata_pixels: number;
    original_burned_pixels: number;
    refined_burned_pixels: number;
    original_burned_ha: number;
    refined_burned_ha: number;
    net_change_pixels: number;
    net_change_ha: number;
    retained_pixels: number;
    removed_pixels: number;
    added_pixels: number;
    original_components: number;
    refined_components: number;
    components_removed_by_filter: number;
    holes_filled_count: number;
    refined_polygon_count: number;
    reference_used_during_refinement: boolean;
    duration_sec: number;
    label: string;
  };
  metrics: {
    before: RefinementMetricSet;
    after: RefinementMetricSet;
    delta_after_minus_before: Record<string, number | null>;
    reference_filename: string | null;
    reference_sha256_prefix: string | null;
  } | null;
  artifacts: {
    pre_fire_corners_wgs84?: [number, number][] | null;
    pre_fire_preview_url?: string | null;
    post_fire_preview_url?: string | null;
    reference_mask_png?: string | null;
  };
  bounds_wgs84: [number, number][] | null;
  has_reference_mask: boolean;
  provenance?: RefinementProvenance;
  urls: {
    refined_mask_tif: string;
    refined_mask_geojson: string;
    original_mask_png: string;
    refined_mask_png: string;
    diff_overlay_png: string;
    metadata_json: string;
    report_csv: string;
    pre_fire_preview_url: string | null;
    post_fire_preview_url: string | null;
    reference_mask_png: string | null;
  };
  created_utc: string;
}

export interface RefinementCohortPairedTest {
  scope: string;
  config_id: string;
  metric: string;
  n: number;
  mean_diff: number;
  median_diff: number;
  ci_lo: number;
  ci_hi: number;
  p_raw: number;
  p_holm: number;
  r_rb: number;
  w: number;
  l: number;
  t: number;
  significant_holm_005: boolean;
}

export interface RefinementCohortSummary {
  experiment_id: string;
  generated_utc: string;
  total_runtime_sec: number;
  device: string;
  dataset: {
    name: string;
    split: string;
    locked_test_accessed: boolean;
    eligible_samples: number;
    excluded_samples: number;
    eligible_events: number;
    observable_events: number;
    size_tier_thresholds: Record<string, string>;
    size_tier_event_counts: Record<string, number>;
    small_ref_comp_max_px: number;
  };
  protocol: {
    models: string[];
    seeds: number[];
    total_sample_config_evals: number;
    statistical_test: string;
    selection_rule: string;
  };
  overall_config_summary: Array<{
    config_id: string;
    group: string;
    label: string;
    complexity: number;
    event_dice: number;
    event_iou: number;
    event_precision: number;
    event_recall: number;
    event_fpr: number;
    event_bf1_t1: number;
    event_bf1_t2: number;
    event_bf1_t3: number;
    delta_dice: number;
    delta_iou: number;
    delta_bf1_t2: number;
    total_removed_px_avg_per_run: number;
    total_added_px_avg_per_run: number;
    total_tp_removed_avg_per_run: number;
    total_small_ref_comps_lost: number;
  }>;
  model_config_summary: Array<{
    model_id: string;
    config_id: string;
    label: string;
    event_dice: number;
    event_iou: number;
    event_bf1_t2: number;
    delta_event_dice: number;
    delta_event_iou: number;
    delta_event_bf1_t2: number;
    mean_removed_px: number;
    mean_added_px: number;
    mean_tp_removed_px: number;
  }>;
  paired_tests_overall: RefinementCohortPairedTest[];
  paired_tests_by_model: Record<string, RefinementCohortPairedTest[]>;
  small_burn_analysis: Array<{
    size_tier: string;
    num_events: number;
    config_id: string;
    label: string;
    mean_delta_dice: number;
    mean_delta_iou: number;
    mean_delta_precision: number;
    mean_delta_recall: number;
    mean_delta_bf1_t2: number;
    tp_removed_px_total: number;
    tp_removed_pct_of_orig_tp: number;
    fn_delta_px_total: number;
    small_ref_comps_detected_total: number;
    small_ref_comps_lost_total: number;
    small_ref_comps_lost_pct: number;
  }>;
  selection_decisions: Array<{
    scope: string;
    selected_config: string;
    qualifying_count: number;
    rationale: string;
  }>;
  dashboard_reproduction_check: Array<{
    model: string;
    seed: number;
    dashboard_ref_id: string;
    config_id: string;
    dash_dice: number;
    exp_dice: number;
    dash_bf1_t2: number;
    exp_bf1_t2: number;
    exact_match: boolean;
  }>;
  independent_verification: {
    sample_rows_verified: number;
    max_event_dice_recomp_diff: number;
    status: string;
  };
  figures: Record<string, string>;
}

export interface VegCatalogDataset {
  id: string;
  name: string;
  sensor: string;
  native_res_m: number;
  crs: string;
  shape: [number, number];
  has_cloud_qa: boolean;
  qa_description: string;
  reference_burn_mask_path: string | null;
  reference_burn_mask_label: string | null;
  notes: string;
  observations: Array<{ date: string; stage: string; label: string; path: string; qa_path: string | null; reflectance_mode: string }>;
}

export interface VegIndexStats {
  mean: number | null;
  median: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  valid_px: number;
}

export interface VegAnalysisRecord {
  id: string;
  project_id: string | null;
  name: string;
  dataset_id: string;
  sensor: string;
  status: string;
  bounds_wgs84: [number, number][] | null;
  urls: Record<string, string>;
  created_utc: string;
  summary: {
    id: string;
    name: string;
    sensor: string;
    sensor_name: string;
    has_thermal_lst: boolean;
    assessment_type: string;
    formulas: Record<string, string>;
    grid: { crs: string; height: number; width: number; resolution: number[]; total_pixels: number; common_valid_pixels: number; valid_coverage_pct: number };
    cloud_mask_summary: string;
    reference_burn_mask_label: string | null;
    thresholds: { strong_decline: number; moderate_decline: number; moderate_increase: number; strong_increase: number; recovery_pct_target: number };
    timeline: Array<{
      date: string;
      stage: string;
      label: string;
      filename: string;
      qa_applied: boolean;
      qa_note: string;
      cloud_masked_px: number;
      valid_px: number;
      band_used: Record<string, string>;
      scale_note: string;
      ndvi: VegIndexStats;
      ndmi: VegIndexStats;
      nbr: VegIndexStats;
      burned_region_ndvi_mean?: number | null;
      unburned_region_ndvi_mean?: number | null;
      burned_region_ndmi_mean?: number | null;
      unburned_region_ndmi_mean?: number | null;
      burned_region_nbr_mean?: number | null;
      unburned_region_nbr_mean?: number | null;
    }>;
    diffs: {
      dndvi: VegIndexStats;
      dndmi: VegIndexStats;
      dnbr: VegIndexStats;
      negative_change_pct: number;
      negligible_change_pct: number;
      positive_change_pct: number;
    };
    change_classes: Array<{ code: number; key: string; label: string; rgba: number[]; pixels: number; pct_of_valid: number }>;
    recovery: {
      assessment_mode: string;
      label: string;
      pre_baseline_ndvi: number | null;
      min_post_ndvi: number | null;
      latest_post_ndvi: number | null;
      recovery_target_pct: number;
      baseline_greenness_recovered_pct: number | null;
      estimated_days_to_target: number | null;
      caveat: string;
    };
    warnings: string[];
    duration_sec: number;
  };
}

// ── Module 3: Burn Severity Assessment Types ─────────────────────────────────
export interface SeverityThresholds {
  t_regrowth: number;
  t_low_change: number;
  t_unburned_upper: number;
  t_low_upper: number;
  t_mod_low_upper: number;
  t_mod_high_upper: number;
}

export interface SeverityClassSpec {
  code: number;
  key: string;
  label: string;
  short: string;
  is_burned_severity: boolean;
  rgba: number[];
}

export interface SeverityClassStat extends SeverityClassSpec {
  range_label: string;
  pixels: number;
  area_ha: number;
  pct_of_valid: number;
}

export interface SeverityCatalogDataset {
  id: string;
  event_id: string;
  event_name: string;
  name: string;
  sensor: string;
  sensor_name: string;
  native_res_m: number;
  crs: string;
  shape: [number, number];
  has_cloud_qa: boolean;
  qa_description: string;
  has_thermal_lst: boolean;
  scale_info: string;
  default_clip_bbox_wgs84: number[] | null;
  pre_observation: { date: string; stage: string; label: string; path: string; qa_path: string | null; reflectance_mode: string };
  post_observations: Array<{ date: string; stage: string; label: string; path: string; qa_path: string | null; reflectance_mode: string }>;
  reference_burn_mask_path: string | null;
  reference_burn_mask_label: string | null;
  dem_path: string | null;
  notes: string;
}

export interface SeverityThresholdPreset {
  name: string;
  description: string;
  t_regrowth: number;
  t_low_change: number;
  t_unburned_upper: number;
  t_low_upper: number;
  t_mod_low_upper: number;
  t_mod_high_upper: number;
}

export interface ReferenceLabelAudit {
  bitemporal_severity_ground_truth_available: boolean;
  supervised_severity_evaluation_enabled: boolean;
  verdict: string;
  datasets: Array<{ id: string; label_type: string; is_severity_truth: boolean; note: string }>;
}

export interface SeverityAnalysisRecord {
  id: string;
  project_id: string | null;
  name: string;
  event_id: string;
  dataset_id: string;
  sensor: string;
  status: string;
  bounds_wgs84: [number, number][] | null;
  urls: Record<string, string>;
  created_utc: string;
  summary: {
    id: string;
    name: string;
    processing_version: string;
    event_id: string;
    event_name: string;
    sensor: string;
    sensor_name: string;
    has_thermal_lst: boolean;
    thermal_lst_note: string;
    pre_date: string;
    post_date: string;
    temporal_gap_days: number;
    threshold_scheme: string;
    threshold_scheme_label: string;
    thresholds: SeverityThresholds;
    formulas: Record<string, string | null>;
    grid: {
      crs: string;
      height: number;
      width: number;
      resolution: number[];
      native_res_m: number;
      total_pixels: number;
      common_valid_pixels: number;
      valid_coverage_pct: number;
      pixel_area_ha: number;
      pixel_area_method: string;
    };
    cloud_mask_summary: string;
    observations: Array<{
      role: string;
      date: string;
      label: string;
      filename: string;
      sha256: string;
      sensor: string;
      crs: string;
      resolution: number[];
      band_used: Record<string, string>;
      scale_note: string;
      qa_applied: boolean;
      qa_note: string;
      cloud_masked_px: number;
      valid_pct_native: number;
    }>;
    indices: Record<string, VegIndexStats | null>;
    zero_denom_masked: Record<string, number>;
    dnbr_histogram: Array<{ bin_start: number; bin_end: number; label: string; count: number; pct: number }>;
    classes: SeverityClassStat[];
    area_summary: {
      total_assessed_ha: number;
      enhanced_regrowth_ha: number;
      unburned_total_ha: number;
      low_severity_ha: number;
      moderate_severity_ha: number;
      moderate_low_ha: number;
      moderate_high_ha: number;
      high_severity_ha: number;
      burned_severity_combined_ha: number;
    };
    burn_mask_context: {
      label: string | null;
      note: string;
      burned_pixels_in_valid: number;
      unburned_pixels_in_valid: number;
      burned_region_dnbr_mean: number | null;
      unburned_region_dnbr_mean: number | null;
      burned_region_dndvi_mean: number | null;
      unburned_region_dndvi_mean: number | null;
    } | null;
    dem_context: { source: string; native_res_m: number; min_m: number; max_m: number; mean_m: number; note: string } | null;
    reference_validation: { supervised_metrics_computed: boolean; reason: string };
    scientific_disclaimer: string;
    warnings: string[];
    duration_sec: number;
  };
}

export interface SeverityCompareResponse {
  event_id: string;
  common_grid: {
    crs: string;
    height: number;
    width: number;
    resolution_m: number[];
    common_valid_pixels: number;
    thresholds_applied_for_agreement: SeverityThresholds;
  };
  native_and_common_summaries: Array<{
    id: string;
    name: string;
    sensor: string;
    sensor_name: string;
    pre_date: string;
    post_date: string;
    temporal_gap_days: number;
    native_res_m: number;
    crs: string;
    valid_coverage_pct: number;
    dnbr_mean_native: number | null;
    dnbr_median_native: number | null;
    dnbr_mean_common_grid: number | null;
    dnbr_median_common_grid: number | null;
    area_summary: SeverityAnalysisRecord["summary"]["area_summary"];
    classes: SeverityClassStat[];
  }>;
  pairwise_agreement: Array<{
    analysis_a: string;
    sensor_a: string;
    res_a_m: number;
    analysis_b: string;
    sensor_b: string;
    res_b_m: number;
    pre_date_diff_days: number;
    post_date_diff_days: number;
    common_pixels: number;
    pearson_r: number | null;
    spearman_rho: number | null;
    mae_dnbr: number | null;
    rmse_dnbr: number | null;
    bias_a_minus_b: number | null;
    class_agreement_pct: number | null;
    inter_sensor_kappa: number | null;
    metric_disclaimer: string;
  }>;
  resampling_notes: string[];
  limitations: string[];
}
