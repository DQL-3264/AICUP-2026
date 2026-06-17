# Action Point Final Artifact Layout

本文件說明 Action Point Final 的預設產出位置。所有中間檔與模型輸出都集中在 `data/processed/action_point_final` 與 `outputs/action_point_final`，方便重跑、比對與清理。

## 主要產出

| 類型 | 路徑 |
| --- | --- |
| Processed artifacts | `data/processed/action_point_final/action_transductive/` |
| Training intermediate CSV | `outputs/action_point_final/data/train_final_fixed.csv` |
| Checkpoints | `outputs/action_point_final/checkpoints/` |
| Reports | `outputs/action_point_final/reports/` |
| Submissions | `outputs/action_point_final/submissions/` |
| Weights manifest | `outputs/action_point_final/checkpoints/final_weights_manifest.json` |

## Weights Layout

`prepare_weights_bundle.py` 會把 checkpoints 整理成下列 layout：

```text
outputs/action_point_final/checkpoints/
├── action_baseline/fold{fold}.pt
├── point_actionhidden_vote15/{baseline,hgt_lite,interaction_fm}/fold{fold}.pt
├── class3_gate/fold{fold}.pt
└── action_pointback/{point_oof_stack,hgtlite,fttoken,fttoken_focal100}/fold{fold}.pt
```

建立 symlink 版本：

```bash
python3 -m action_point_final.prepare_weights_bundle --mode symlink
```

建立 copy 版本：

```bash
python3 -m action_point_final.prepare_weights_bundle --mode copy
```

## Smoke Run

`run_smoke.sh` 預設輸出到：

```text
outputs/action_point_final/smoke3/
├── data/processed/action_transductive/
├── checkpoints/
├── reports/
└── submissions/
```
