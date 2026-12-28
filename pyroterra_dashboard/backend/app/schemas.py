from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ImageRole = Literal[
    "pre_fire",
    "post_fire",
    "single_scene",
    "reference_mask",
    "terrain_5band",
    "watershed_hybas_l12",
    "watershed_valid_mask",
    "visualization_only",
]


class ProjectCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    description: str = Field(default="", max_length=800)


class StudyAreaSave(BaseModel):
    name: str = Field(default="Study Area", min_length=1, max_length=120)
    geometry: Dict[str, Any]
    source: Literal["drawn", "uploaded_geojson", "preset"] = "drawn"


class UploadRoleUpdate(BaseModel):
    role: ImageRole


class PreprocessRequest(BaseModel):
    upload_id: str
    clip_to_study_area: bool = True
    target_crs: Optional[str] = None
    align_to_upload_id: Optional[str] = None


class CompatibilityRequest(BaseModel):
    model_id: Literal["mtu_net", "siamese_unet", "wst_mtunet"]
    seed: Literal[42, 123, 2024] = 42
    pre_fire_upload_id: Optional[str] = None
    post_fire_upload_id: Optional[str] = None
    terrain_upload_id: Optional[str] = None
    hybas_upload_id: Optional[str] = None
    watershed_valid_upload_id: Optional[str] = None
    reference_mask_upload_id: Optional[str] = None
    reflectance_mode: Literal[
        "auto_from_metadata",
        "float_reflectance",
        "s2_uint16_no_offset",
        "s2_uint16_pb0400_0500_offset",
        "floga_legacy_float_minus_0100",
    ] = "auto_from_metadata"
    use_processed_if_available: bool = True


class InferenceRequest(CompatibilityRequest):
    threshold_override: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    allow_band_order_fallback: bool = False
    clip_to_study_area: bool = True


class RefinementParams(BaseModel):
    min_component_pixels: int = Field(default=0, ge=0, le=5000)
    component_connectivity: Literal[4, 8] = 8
    opening_radius: int = Field(default=0, ge=0, le=5)
    closing_radius: int = Field(default=0, ge=0, le=5)
    fill_holes: bool = False
    max_hole_pixels: int = Field(default=0, ge=0, le=50000)  # 0 = fill all interior holes
    smooth_radius: int = Field(default=0, ge=0, le=3)
    smooth_iterations: int = Field(default=0, ge=0, le=3)
    boundary_tolerance_px: int = Field(default=2, ge=1, le=5)


class RefinementRequest(BaseModel):
    source_result_id: str
    params: RefinementParams = Field(default_factory=RefinementParams)
    label: Optional[str] = Field(default=None, max_length=120)


SensorId = Literal["sentinel2_l2a", "landsat_8_9_l2", "modis_mod09ga"]
VegStage = Literal["pre_fire", "during_fire", "early_post_fire", "intermediate_post_fire", "long_term_post_fire"]


class VegObservationInput(BaseModel):
    date: str = Field(min_length=4, max_length=32)
    stage: VegStage = "early_post_fire"
    label: str = ""
    path: Optional[str] = None
    upload_id: Optional[str] = None
    qa_path: Optional[str] = None
    reflectance_mode: Literal[
        "auto", "uint16_x10000", "int16_x10000", "float_reflectance", "s2_pb0400_0500_offset", "landsat_c2_l2_raw"
    ] = "auto"


class VegThresholds(BaseModel):
    strong_decline: float = Field(default=-0.25, ge=-1.0, le=0.0)
    moderate_decline: float = Field(default=-0.10, ge=-0.8, le=0.0)
    moderate_increase: float = Field(default=0.10, ge=0.0, le=0.8)
    strong_increase: float = Field(default=0.25, ge=0.0, le=1.0)
    recovery_pct_target: float = Field(default=80.0, ge=10.0, le=100.0)


class VegAnalysisCreate(BaseModel):
    name: str = Field(min_length=2, max_length=140)
    project_id: Optional[str] = None
    catalog_dataset_id: Optional[str] = None
    sensor: SensorId = "modis_mod09ga"
    pre_observation: Optional[VegObservationInput] = None
    post_observations: List[VegObservationInput] = Field(default_factory=list)
    selected_dates: Optional[List[str]] = None
    clip_bbox_wgs84: Optional[List[float]] = None  # [minx, miny, maxx, maxy]
    apply_cloud_mask: bool = True
    thresholds: VegThresholds = Field(default_factory=VegThresholds)
    reference_burn_mask_path: Optional[str] = None
    reference_burn_mask_upload_id: Optional[str] = None
    auto_run: bool = True


# ── Module 3: Burn Severity Assessment Schemas ───────────────────────────────
SeverityScheme = Literal["usgs_reference", "sensitive_tropical", "conservative_high", "custom"]


class SeverityObservationInput(BaseModel):
    date: str = Field(min_length=4, max_length=32)
    stage: VegStage = "early_post_fire"
    label: str = ""
    path: Optional[str] = None
    upload_id: Optional[str] = None
    qa_path: Optional[str] = None
    reflectance_mode: Literal[
        "auto", "uint16_x10000", "int16_x10000", "float_reflectance", "s2_pb0400_0500_offset", "landsat_c2_l2_raw"
    ] = "auto"


class SeverityThresholds(BaseModel):
    t_regrowth: float = Field(default=-0.25, ge=-2.0, le=2.0)
    t_low_change: float = Field(default=-0.10, ge=-2.0, le=2.0)
    t_unburned_upper: float = Field(default=0.10, ge=-2.0, le=2.0)
    t_low_upper: float = Field(default=0.27, ge=-2.0, le=2.0)
    t_mod_low_upper: float = Field(default=0.44, ge=-2.0, le=2.0)
    t_mod_high_upper: float = Field(default=0.66, ge=-2.0, le=2.0)


class SeverityAnalysisCreate(BaseModel):
    name: str = Field(min_length=2, max_length=140)
    project_id: Optional[str] = None
    event_id: Optional[str] = None
    catalog_dataset_id: Optional[str] = None
    sensor: SensorId = "modis_mod09ga"
    pre_observation: Optional[SeverityObservationInput] = None
    post_observations: List[SeverityObservationInput] = Field(default_factory=list)
    clip_bbox_wgs84: Optional[List[float]] = None
    apply_cloud_mask: bool = True
    threshold_scheme: SeverityScheme = "usgs_reference"
    thresholds: SeverityThresholds = Field(default_factory=SeverityThresholds)
    compute_rdnbr: bool = True
    compute_rbr: bool = True
    include_dem_context: bool = True
    reference_burn_mask_path: Optional[str] = None
    reference_burn_mask_upload_id: Optional[str] = None


class SeverityCompareRequest(BaseModel):
    analysis_ids: List[str] = Field(min_length=2, max_length=6)


class SimilipalWorkflowRequest(BaseModel):
    name: str = Field(default="Similipal 2021 — Full Impact Assessment", min_length=2, max_length=140)
    season_id: Literal["similipal_2021", "similipal_2023"] = "similipal_2021"
    model_id: Literal["siamese_unet", "mtu_net"] = "siamese_unet"
    seed: Literal[42, 123, 2024] = 42
    bbox_wgs84: Optional[List[float]] = None
    tile_stride: int = Field(default=384, ge=128, le=512)
    threshold_override: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    refinement_params: Optional[RefinementParams] = None
