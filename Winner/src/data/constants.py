"""Shared constants for data processing and features."""

FEATURES = [
    "sex", "handId", "strengthId", "spinId",
    "pointId", "actionId", "positionId",
    "strikeId", "scoreSelf", "scoreOther", "strikeNumber",
    "player_side",
    "pointId_rel",
    "positionId_rel",
    "depth_zone", # 0=net, 1=mid, 2=deep
    "width_zone_rel", # 0=backhand, 1=center, 2=forehand (hand-relative)
    "disp_x", "disp_y", "manhattan_dist", # Sequential displacement
]

HANDID_FEAT_IDX = 1

STRIKE_NUMBER_MAX = 40
PAD_TOKEN = 0
IGNORE_INDEX = -1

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
