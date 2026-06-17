"""Shared constants for data processing and features."""

FEATURES = [
    "sex", "handId", "strengthId", "spinId",
    "pointId", "actionId", "positionId",
    "strikeId", "scoreSelf", "scoreOther", "strikeNumber",
    "player_side",  # Phase 2: 0=server-side strikes, 1=receiver-side
]

PLAYER_ID_FEATURES = ["gamePlayerId", "gamePlayerOtherId"]

# Index of handId in FEATURES (used for explicit routing to point_head)
HANDID_FEAT_IDX = 1

STRIKE_NUMBER_MAX = 40
PAD_TOKEN = 0
IGNORE_INDEX = -1

# POINT official spatial decomposition for auxiliary supervision.
# pointId=0 means no landing point; depth/side are ignored for that class.
POINT_SPATIAL_NONE_TARGETS = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
POINT_SPATIAL_DEPTH_TARGETS = [IGNORE_INDEX, 0, 0, 0, 1, 1, 1, 2, 2, 2]
POINT_SPATIAL_SIDE_TARGETS = [IGNORE_INDEX, 0, 1, 2, 0, 1, 2, 0, 1, 2]

# Observed unique values per categorical feature (from full train.csv).
CAT_VALUES = {
    "sex": [1, 2],
    "handId": [0, 1, 2],
    "strengthId": [0, 1, 2, 3],
    "spinId": [0, 1, 2, 3, 4, 5],
    "pointId": list(range(10)),
    "actionId": list(range(19)),
    "positionId": [0, 1, 2, 3],
    "strikeId": [1, 2, 4],
}

# Aggregate over all context strikes: count histograms
HIST_COLS = ["actionId", "pointId", "strikeId", "handId", "spinId",
             "strengthId", "positionId"]
