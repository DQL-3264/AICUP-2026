# Action Point Final Data Guide

Action Point Final 使用兩個 CSV 作為輸入：

| 路徑 | 說明 |
| --- | --- |
| `data/train.csv` | 訓練資料，包含建立 action/point 模型所需的 labels 與時序欄位。 |
| `data/test_new.csv` | 預測資料，提供輸出 submission 的 `rally_uid` 順序與時序欄位。 |

## 輸出欄位

最終 submission 使用下列欄位：

```text
rally_uid, actionId, pointId, serverGetPoint
```

`actionId` 與 `pointId` 由本專案流程產生。`serverGetPoint` 固定填入 `0.5`。

## Base CSV

`seed_frozen_base.py` 會依 `data/test_new.csv` 中 unique `rally_uid` 的出現順序建立 base CSV：

- `actionId=0`
- `pointId=0`
- `serverGetPoint=0.5`

後續 prediction stages 會更新 `actionId` 與 `pointId`。
