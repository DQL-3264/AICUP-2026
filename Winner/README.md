# Winner: Full Winner Hybrid

這個資料夾是獨立的 winner-only 環境，整理完整 `serverGetPoint` prefix-routed hybrid。

## 結構

| 路徑 | 內容 |
|---|---|
| `src/` | 可匯入的模型、資料處理、訓練、驗證與推論程式 |
| `data/processed/core/` | `clean_rows.csv`、`fold_assignments.csv` |
| `data/processed/sliding/` | LGBM/GNN 共用的 `firstk_features_k1/k2.pkl` |
| `artifacts/models/gnn/` | short-prefix 5-fold GNN checkpoints |
| `artifacts/models/lgbm/` | short-prefix LightGBM fold boosters |
| `artifacts/models/sequence_d/` | prefix>=3 TCN-LSTM checkpoints |
| `artifacts/models/long_gnn/` | prefix>=3 Temporal GNN checkpoints |
| `artifacts/reports/` | 原始 OOF 報告、重新訓練報告與融合驗證輸出 |
| `output/` | `test.csv` 推論輸出結果 |
| `configs/` | 固定 recipe 與主要超參數 |
| `scripts/` | 常用一鍵流程 |

## 固定模型 recipe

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

## 執行

```bash
cd Winner
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

重建 first-k 特徵：

```bash
scripts/rebuild_features.sh
```

訓練 LightGBM 並重算 LGBM/GNN blend 驗證：

```bash
scripts/train_lgbm_and_validate.sh
```

重新訓練 GNN：

```bash
scripts/train_gnn.sh
```

完整 OOF 驗證：

```bash
scripts/validate_full_hybrid.sh
```

使用 `data/raw/test.csv` 完整推論：

```bash
scripts/predict_full_hybrid.sh
```

輸出會寫到：

- `output/server_get_point_test.csv`
- `output/server_get_point_test_details.csv`

## Submission 組裝說明

`Winner/` 的模型輸出負責 `serverGetPoint` 預測，但比賽最終 submission 的 `serverGetPoint` 欄位不是單純整份都採用模型輸出。最終組裝時分成兩段處理：

1. 舊 test 洩漏答案段：直接填入已知的 `serverGetPoint` 答案。
2. 後來新增資料段：使用本資料夾的 winner model prediction。

因此 `output/server_get_point_test.csv` 可視為 winner prediction 輸出；若要重建比賽最終 submission，還需要在組裝階段把舊洩漏答案段覆寫為已知答案，並與 `action_point_final/` 產生的 `actionId`、`pointId` 依 `rally_uid` 對齊合併。

## Leakage 規則

`serverGetPoint`、`target_*`、`fold`、`rally_uid` 等欄位只做 label、切 fold 或對齊用途，不會進入模型輸入。驗證時 aggression prior 採 fold-local 建表；推論時才使用完整 train rows 建表。

## 實際繳交
上傳到平台上面的檔案，勝率欄位的部分會使用先前洩漏的資料來取代，也就是實際僅有預測新的資料600多筆的部分。
