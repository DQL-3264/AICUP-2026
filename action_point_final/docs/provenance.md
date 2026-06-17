# Action Point Final Project Summary

Action Point Final 重建 AI CUP 2026 桌球 action/point pipeline。流程包含訓練資料處理、artifact 建置、ACTION 預測、POINT vote、class3 gate、ACTION point-back blend，以及 submission 驗證。

## Submission

| 項目 | 內容 |
| --- | --- |
| CSV | `sub_20260602_action_pointback_fttoken_focalmix_point_oofvote15_class3gate_candidate.csv` |
| Rows | `1845`（對應 `data/test_new.csv`） |
| Columns | `rally_uid, actionId, pointId, serverGetPoint` |
| `serverGetPoint` | 固定 `0.5` |

## Recipe

| 階段 | 設定 |
| --- | --- |
| POINT vote | baseline `0.35`、HGT-lite `0.20`、interaction-FM `0.45` |
| Class-3 gate | threshold `0.944`，套用於 base predicted classes `2,5,9` |
| ACTION point-back | baseline25 `0.20`、point OOF stack `0.25`、HGT-lite `0.15`、FT-token `0.20`、FT-token focal100 `0.20` |

## Rebuild Entry Points

```bash
bash action_point_final/scripts/run_full.sh
bash action_point_final/scripts/run_smoke.sh
bash action_point_final/scripts/verify.sh
```
