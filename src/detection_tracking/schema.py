FRAME = "frame"
LABEL = "label"
CENTROID_X = "centroid_x"
CENTROID_Y = "centroid_y"
AREA = "area"
BBOX_X = "bbox_x"
BBOX_Y = "bbox_y"
BBOX_W = "bbox_w"
BBOX_H = "bbox_h"
EQUIVALENT_RADIUS = "equivalent_radius"
PERIMETER = "perimeter"
CIRCULARITY = "circularity"
ASPECT_RATIO = "aspect_ratio"
SOLIDITY = "solidity"
TRACK_ID = "track_id"

# Elliptic Fourier descriptors (order=3) fit on the morphologically smoothed
# (7x7 open+close) droplet boundary. See EFD_ORDER in detection/pipeline.py.
EFD_A1 = "efd_a1"
EFD_B1 = "efd_b1"
EFD_C1 = "efd_c1"
EFD_D1 = "efd_d1"
EFD_A2 = "efd_a2"
EFD_B2 = "efd_b2"
EFD_C2 = "efd_c2"
EFD_D2 = "efd_d2"
EFD_A3 = "efd_a3"
EFD_B3 = "efd_b3"
EFD_C3 = "efd_c3"
EFD_D3 = "efd_d3"
EFD_LOCUS_X = "efd_locus_x"
EFD_LOCUS_Y = "efd_locus_y"

EFD_COLUMNS = (
    EFD_A1, EFD_B1, EFD_C1, EFD_D1,
    EFD_A2, EFD_B2, EFD_C2, EFD_D2,
    EFD_A3, EFD_B3, EFD_C3, EFD_D3,
    EFD_LOCUS_X, EFD_LOCUS_Y,
)

LEGACY_CENTROID_X = "centroid-1"
LEGACY_CENTROID_Y = "centroid-0"

ALL_FRAME_FEATURES_CSV = "all_frame_features.csv"
TRACKED_FEATURES_CSV = "tracked_features.csv"
