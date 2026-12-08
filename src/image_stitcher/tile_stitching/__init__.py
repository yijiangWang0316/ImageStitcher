"""2D/3D 全模态多视野显微图像物理拼接子包。"""

from .flatfield_correction import (
    VignettingProfile,
    apply_vignetting_correction,
    compute_vignetting_factor,
    estimate_additive_bowl_from_overlaps,
    estimate_vignetting,
    estimate_vignetting_from_overlaps,
)
from .grid_layout import (
    SUPPORTED_SCAN_ORDERS,
    build_nominal_grid_positions,
    generate_spiral_grid_order,
    infer_grid_shape,
)
from .modality import (
    MODALITY_AUTO,
    MODALITY_BRIGHTFIELD,
    MODALITY_FLUORESCENCE,
    MODALITY_POLICIES,
    MODALITY_QUANTITATIVE_PHASE,
    SUPPORTED_MODALITIES,
    ModalityPolicy,
    detect_imaging_modality,
    get_modality_policy,
    resolve_blend_mode,
)
from .periodic_dewrap import (
    PeriodicRieszDewrapPlan,
    aggregate_per_slice_riesz_diagnostics,
    detect_periodic_riesz_boundary_artifact,
    evaluate_and_build_periodic_riesz_plan,
    evaluate_slice_periodic_riesz,
)
from .photometry_equalizer import PhotometryResult, apply_photometry, equalize_photometry
from .pipeline import run_tile_stitching
from .pose_optimization import PoseGraphResult, compute_penalty_and_clip, optimize_pose_graph
from .registration_3d import (
    PairRegistration,
    register_overlapping_tiles,
    register_pair_3d_rbncc,
    resolve_auto_scan_order,
    score_scan_topology,
)
from .seam_blending import SUPPORTED_BLEND_MODES, assemble_tiles_stitch, build_raised_cosine_weights
from .streaming_pipeline import (
    LazyZTileReader,
    TileStackInfo,
    check_output_conflicts_with_inputs,
    connected_component_sizes,
    inspect_tiff_stack,
    run_streaming_3d_stitching,
    select_focus_z_slab,
    select_focus_z_slab_from_volumes,
)

__all__ = [
    "LazyZTileReader",
    "MODALITY_AUTO",
    "MODALITY_BRIGHTFIELD",
    "MODALITY_FLUORESCENCE",
    "MODALITY_POLICIES",
    "MODALITY_QUANTITATIVE_PHASE",
    "ModalityPolicy",
    "PairRegistration",
    "PeriodicRieszDewrapPlan",
    "PhotometryResult",
    "PoseGraphResult",
    "SUPPORTED_BLEND_MODES",
    "SUPPORTED_MODALITIES",
    "SUPPORTED_SCAN_ORDERS",
    "TileStackInfo",
    "VignettingProfile",
    "aggregate_per_slice_riesz_diagnostics",
    "apply_photometry",
    "apply_vignetting_correction",
    "assemble_tiles_stitch",
    "build_nominal_grid_positions",
    "build_raised_cosine_weights",
    "check_output_conflicts_with_inputs",
    "compute_penalty_and_clip",
    "compute_vignetting_factor",
    "connected_component_sizes",
    "detect_imaging_modality",
    "detect_periodic_riesz_boundary_artifact",
    "equalize_photometry",
    "estimate_additive_bowl_from_overlaps",
    "estimate_vignetting",
    "estimate_vignetting_from_overlaps",
    "evaluate_and_build_periodic_riesz_plan",
    "evaluate_slice_periodic_riesz",
    "generate_spiral_grid_order",
    "get_modality_policy",
    "infer_grid_shape",
    "inspect_tiff_stack",
    "optimize_pose_graph",
    "register_overlapping_tiles",
    "register_pair_3d_rbncc",
    "resolve_auto_scan_order",
    "resolve_blend_mode",
    "run_streaming_3d_stitching",
    "run_tile_stitching",
    "score_scan_topology",
    "select_focus_z_slab",
    "select_focus_z_slab_from_volumes",
]
