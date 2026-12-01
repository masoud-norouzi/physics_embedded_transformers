# physics_embedded_transformers

Local project repository for physics embedded transformers work.

## Droplet detection and tracking

`src/detection_tracking/` turns a raw video into `all_frame_features.csv` and
`tracked_features.csv` (background subtraction, watershed splitting, Kalman + Hungarian tracking).
Parameters live in one YAML file per experiment folder under `configs/detection/`.

```
python scripts/detection/run_detection_tracking.py --config configs/detection/confined_droplets_2.yml --no-live-preview
python scripts/detection/qc_tracks.py outputs/processed/2/tracked_features.csv --reference data/processed/2/tracked_features.csv
```

The second command writes `qc_report.json`: track continuity and size statistics, plus a
frame-by-frame comparison against a reference run. The `droplet-tracking` agent definition in
`docs/agents/` (copy it to `.claude/agents/` to enable it) runs both steps for every video in a folder
and reports the checks.

Not ported yet: the earlier project at `C:\Droplet_prodect_transformers` also holds
`utils/channel_mask.py` (builds the channel mask) and `utils/export_frame_preprocessing.py`
(exports the per-frame preprocessing stages). Bring them over if a new device or folder needs them.
