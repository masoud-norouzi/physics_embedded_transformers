from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class InputConfig:
    raw_video_dir: Path = Path(r"D:\Microfluidic loop projct\new loop experiments\confined droplets 2")
    video_file_name: str = "2.avi"
    max_analyzed_frames: int | None = None


@dataclass(frozen=True)
class OutputConfig:
    experiment_name: str = "2"
    output_dir: Path = Path("outputs")
    processed_dir: Path = output_dir / "processed"
    run_full_csv_export: bool = True


@dataclass(frozen=True)
class BackgroundConfig:
    crop_bottom_px: int = 35
    sample_every_n_frames: int = 20
    max_background_frames: int | None = 200
    method: str = "percentile"
    percentile: int = 80


@dataclass(frozen=True)
class DropletDetectionConfig:
    min_object_area: int = 100
    crop_bottom_px: int = 35
    background_threshold: int = 40
    fill_holes: bool = True
    use_watershed_split: bool = True
    use_prefill_hole_markers: bool = True
    prefill_hole_marker_min_area: int = 15
    prefill_hole_marker_max_area: int = 500
    watershed_min_distance: int = 10
    fallback_watershed_min_distance: int = 5
    merged_area_ratio: float = 1.5
    max_split_objects: int = 3


@dataclass(frozen=True)
class TrackingConfig:
    max_assignment_distance: float = 25
    max_missed: int = 10
    assignment_prediction_weight: float = 1
    max_assignment_speed_px_per_frame: float = 20


@dataclass(frozen=True)
class PreviewConfig:
    run_live_preview: bool = False
    video_playback_delay_ms: int = 1


@dataclass(frozen=True)
class PipelineConfig:
    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    detection: DropletDetectionConfig = field(default_factory=DropletDetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)


DEFAULT_CONFIG = PipelineConfig()


_SECTION_TYPES = {
    "input": InputConfig,
    "output": OutputConfig,
    "background": BackgroundConfig,
    "detection": DropletDetectionConfig,
    "tracking": TrackingConfig,
    "preview": PreviewConfig,
}
_PATH_FIELDS = {"raw_video_dir", "output_dir", "processed_dir"}


def pipeline_config_from_dict(overrides: dict | None) -> PipelineConfig:
    """Build a PipelineConfig from DEFAULT_CONFIG plus per-section overrides.

    Unknown sections or keys raise, so a typo in a tuned config can never be silently ignored.
    """
    from dataclasses import fields, replace

    config = DEFAULT_CONFIG
    for section, values in (overrides or {}).items():
        if section not in _SECTION_TYPES:
            raise KeyError(f"Unknown config section '{section}'. Expected one of {sorted(_SECTION_TYPES)}.")
        values = dict(values or {})
        known = {f.name for f in fields(_SECTION_TYPES[section])}
        unknown = sorted(set(values) - known)
        if unknown:
            raise KeyError(f"Unknown keys in config section '{section}': {unknown}")
        for key in _PATH_FIELDS & set(values):
            values[key] = Path(values[key])
        config = replace(config, **{section: replace(getattr(config, section), **values)})
    return config


def load_pipeline_config(path: Path | str | None) -> PipelineConfig:
    """Load a YAML file whose top-level `detection_tracking:` mapping (or the file root) holds overrides."""
    if path is None:
        return DEFAULT_CONFIG
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return pipeline_config_from_dict(loaded.get("detection_tracking", loaded))
