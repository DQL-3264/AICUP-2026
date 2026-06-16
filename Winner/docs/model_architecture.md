# Full Winner Hybrid Architecture

本資料夾整理完整 `serverGetPoint` winner head。模型依 `prefix_len` 分成三段 route，輸出 `P(serverGetPoint=1)`。

| 情境 | 拍數條件 | 使用模型 | 主要 input shape | 輸出 |
|---|---|---|---|---|
| 第一拍 | `prefix_len=1` | LightGBM + GNN | LightGBM: `(N1, 168)`；GNN: `(N1, 2, 13)` | `0.6 * P_LGBM + 0.4 * P_GNN` |
| 第二拍 | `prefix_len=2` | LightGBM + GNN + aggression prior | LightGBM: `(N2, 168)`；GNN: `(N2, 2, 13)`；prior: `(N2, 10)` | 先融合 LightGBM/GNN，再用攻守傾向先驗修正 |
| 三拍以上 | `prefix_len>=3` | TCN-LSTM + Temporal GNN + HMM prior + player/matchup prior | sequence: `(N3, 7, 7)` + `(N3, 7, 1)`；context: `(N3, 31)` 或 `(N3, 46)`；prior: `(N3, 3)` | 四個機率以 logit-space 加權融合 |

## Route Formulas

`prefix_len=1`：

```text
P_final = 0.6 * P_LGBM + 0.4 * P_GNN
```

`prefix_len=2`：

```text
P_base  = 0.6 * P_LGBM + 0.4 * P_GNN
P_final = sigmoid(logit(P_base) + 0.28 * (logit(P_aggression) - logit(0.5)))
```

`prefix_len>=3`：

```text
P_final = sigmoid(
    0.30 * logit(P_sequence)
  + 0.14 * logit(P_graph)
  + 0.12 * logit(P_hmm)
  + 0.44 * logit(P_player)
)
```

## Artifacts

| 元件 | 位置 |
|---|---|
| short LightGBM boosters | `artifacts/models/lgbm/k{1,2}_fold{0..4}.txt` |
| short GNN checkpoints | `artifacts/models/gnn/fold{0..4}.pt` |
| TCN-LSTM checkpoints | `artifacts/models/sequence_d/d_tcn_lstm_ctx_fold{0..4}.pt` |
| long Temporal GNN checkpoints | `artifacts/models/long_gnn/long_feature_gnn_fold{0..4}.pt` |
| short OOF report | `artifacts/reports/blend_recomputed/summary.json` |
| long OOF report | `artifacts/reports/long_blend/summary.json` |
| full OOF validation | `artifacts/reports/full_hybrid_validation/summary.json` |
| test.csv prediction | `output/server_get_point_test.csv` |

## Reproduced Validation

由 `scripts/validate_full_hybrid.sh` 重跑：

| route | rows | AUC |
|---|---:|---:|
| short k1 | 13,084 | 0.536961 |
| short k2 | 10,445 | 0.549790 |
| long prefix>=3 | 40,612 | 0.606089 |
| full routed hybrid | 64,141 | 0.595134 |

## Data

`data/raw/test.csv` 是完整推論入口使用的 test dataset；`scripts/predict_full_hybrid.sh` 會讀這份檔案並輸出：

- `output/server_get_point_test.csv`
- `output/server_get_point_test_details.csv`

## Leakage Policy

- `serverGetPoint`、`target_*`、`fold`、`rally_uid` 只做 label、切 fold 或對齊，不進入模型輸入。
- validation 的 HMM/aggression/player priors 使用 fold-local 建表。
- `test.csv` 推論使用完整 train rows 重建統計先驗。
- GNN 推論時超出 checkpoint vocabulary 的 categorical token 映射為 `0`，和產生 reference submission 的 unknown handling 對齊。
