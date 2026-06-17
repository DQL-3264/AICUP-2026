# Action Point Final Project

Action Point Final 是 AI CUP 2026 桌球資料的 action/point 預測專案。專案從 `data/train.csv` 與 `data/test_new.csv` 建立時序特徵、訓練 ACTION 與 POINT 模型、套用固定 blending 與 class3 gate，最後輸出符合官方格式的 submission CSV。

## 快速開始

目錄建議如下：

```text
project-root/
├── action_point_final/
├── data/train.csv
└── data/test_new.csv
```

先檢查完整流程，不實際訓練：

```bash
bash action_point_final/scripts/run_full.sh --dry-run
```

執行短版 smoke run：

```bash
bash action_point_final/scripts/run_smoke.sh
```

執行正式 rebuild：

```bash
bash action_point_final/scripts/run_full.sh
```

驗證輸出：

```bash
bash action_point_final/scripts/verify.sh
```

也可以直接使用 Python module：

```bash
python3 -m action_point_final.runner --dry-run
python3 -m action_point_final.weights_runner --dry-run
```

## 輸入資料

| 路徑 | 說明 |
| --- | --- |
| `data/train.csv` | 訓練資料，提供 `actionId` 與 `pointId` labels。 |
| `data/test_new.csv` | 預測資料，提供要輸出的 `rally_uid` 順序與時序特徵。 |

## 輸出資料

| 類型 | 預設位置 |
| --- | --- |
| Processed artifacts | `data/processed/action_point_final/action_transductive/` |
| 訓練資料中間檔 | `outputs/action_point_final/data/train_final_fixed.csv` |
| Checkpoints | `outputs/action_point_final/checkpoints/` |
| Reports | `outputs/action_point_final/reports/` |
| Submissions | `outputs/action_point_final/submissions/` |
| Weights manifest | `outputs/action_point_final/checkpoints/final_weights_manifest.json` |
| Smoke run | `outputs/action_point_final/smoke3/` |

最終 submission 欄位：

```text
rally_uid, actionId, pointId, serverGetPoint
```

`serverGetPoint` 固定填入 `0.5`。

## 完整流程

`run_full.sh` 會依序執行下列 stages：

```bash
python3 -m action_point_final.prepare_training_data --train-csv data/train.csv --output-csv outputs/action_point_final/data/train_final_fixed.csv
python3 -m action_point_final.build_artifacts --train-csv data/train.csv --test-csv data/test_new.csv --processed-dir data/processed/action_point_final/action_transductive --generated-root outputs/action_point_final
python3 -m action_point_final.seed_frozen_base
python3 -m action_point_final.train_action
python3 -m action_point_final.export_action_hidden
python3 -m action_point_final.train_point_vote
python3 -m action_point_final.predict_point_vote
python3 -m action_point_final.train_class3_gate
python3 -m action_point_final.predict_class3_gate
python3 -m action_point_final.train_action_pointback
python3 -m action_point_final.predict_action_pointback
python3 -m action_point_final.predict_final
python3 -m action_point_final.verify
```

## 使用既有 weights

若專案內已附 `action_point_final/weights/checkpoints/`，可直接執行 weights-only prediction。此流程會用附帶的 45 個 checkpoints 重新產生 `actionId` 與 `pointId`；`rally_uid`、`actionId`、`pointId` 可與本專案保存的 final action/point 結果一致。`serverGetPoint` 依本專案輸出規格固定填入 `0.5`。

```bash
python3 -m action_point_final.weights_runner --weights-root action_point_final/weights --generated-root action_point_final/outputs/weights_run --processed-dir action_point_final/outputs/weights_run/data/processed/action_transductive
```

若要從既有 checkpoints 重新整理一份可搬移的 weights bundle：

```bash
python3 -m action_point_final.prepare_weights_bundle --source-root outputs/checkpoints --generated-root action_point_final/weights --mode copy
```

## 固定參數

| 項目 | 設定 |
| --- | --- |
| POINT vote | baseline `0.35`、HGT-lite `0.20`、interaction-FM `0.45` |
| Class-3 gate | threshold `0.944`，套用於 base prediction classes `2,5,9` |
| ACTION point-back vote | baseline25 `0.20`、point OOF stack `0.25`、HGT-lite `0.15`、FT-token `0.20`、FT-token focal100 `0.20` |

## 頂層程式說明

| 檔案 | 用途 |
| --- | --- |
| `__init__.py` | 初始化 `action_point_final` project module。 |
| `bootstrap.py` | 啟動時設定 Python 模組路徑。 |
| `config.py` | 管理輸入輸出路徑、固定權重、gate threshold 與訓練資料處理設定。 |
| `stage_utils.py` | 組裝 stage commands、dry-run reports 與共用路徑工具。 |
| `runner.py` | 串接完整 rebuild 流程。 |
| `weights_runner.py` | 串接使用既有 checkpoints 的 prediction 流程。 |
| `prepare_training_data.py` | 建立訓練資料中間檔，套用專案固定的資料處理規則。 |
| `build_artifacts.py` | 從 raw train/test CSV 建立模型需要的 artifacts。 |
| `seed_frozen_base.py` | 建立 submission base CSV，初始化 `actionId`、`pointId` 與 `serverGetPoint`。 |
| `train_action.py` | 訓練 ACTION baseline folds。 |
| `export_action_hidden.py` | 匯出 ACTION hidden/player-style features。 |
| `train_point_vote.py` | 訓練 POINT vote family，或在 weights-only 流程中重建 OOF/style cache。 |
| `predict_point_vote.py` | 依 POINT blend weights 產生 POINT candidate。 |
| `train_class3_gate.py` | 訓練 class3 gate。 |
| `predict_class3_gate.py` | 套用 class3 gate 並輸出更新後的 POINT candidate。 |
| `train_action_pointback.py` | 訓練 ACTION point-back family。 |
| `predict_action_pointback.py` | 依 ACTION point-back blend 產生最終 action/point candidate。 |
| `predict_final.py` | 整理最終 submission CSV。 |
| `verify.py` | 驗證 submission 欄位、列數、範圍與固定欄位值。 |
| `weights_manifest.py` | 定義 checkpoint 來源與目標 layout。 |
| `prepare_weights_bundle.py` | 依 weights manifest 建立 symlink 或 copy。 |

## 模型與資料模組

| 檔案 | 用途 |
| --- | --- |
| `workbase/data/constants.py` | 類別值、feature 欄位、padding/ignore index 與 point spatial targets。 |
| `workbase/data/dataset_builder.py` | 建立 clean rows、folds、prefix samples 與 artifact metadata。 |
| `workbase/data/loader.py` | 將 artifacts 轉為 PyTorch DataLoader。 |
| `workbase/evaluation/export_gnn_action_features.py` | 從 ACTION GNN 匯出 hidden/player-style features。 |
| `workbase/evaluation/metrics.py` | Macro-F1、AUC 與 scoring helpers。 |
| `workbase/evaluation/point_structured_decode.py` | POINT structured decode 工具。 |
| `workbase/evaluation/prediction_cache.py` | Prediction cache 路徑與 metadata 工具。 |
| `workbase/inference/export_weighted_cache_submission.py` | 依 prediction caches 和固定權重匯出 submission。 |
| `workbase/inference/model_loader.py` | 載入本專案使用的 single-head temporal GNN checkpoints。 |
| `workbase/inference/submission_sanity.py` | Submission schema 與內容檢查。 |
| `workbase/models/temporal_gnn.py` | Single-head temporal GNN model。 |
| `workbase/training/train_temporal_gnn.py` | Temporal GNN trainer。 |
| `workbase/utils/ensemble.py` | 機率對齊與 ensemble helpers。 |

