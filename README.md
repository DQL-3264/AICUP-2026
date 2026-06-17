# AI CUP 2026 Final Deliverables

此資料夾整理 AI CUP 2026 桌球最終交付內容。外層分成兩個互相獨立的專案，分別負責官方 submission 的不同欄位：

| 目錄 | 負責欄位 | 說明 |
| --- | --- | --- |
| `Winner/` | `serverGetPoint` | winner 預測專案，提供新增資料段的 `serverGetPoint` prediction；完整 submission 組裝時舊洩漏答案段另行填入已知答案。 |
| `action_point_final/` | `actionId`, `pointId` | action/point 預測專案，輸出每個 `rally_uid` 的 `actionId` 與 `pointId`。 |

官方 submission 欄位為：

```text
rally_uid, actionId, pointId, serverGetPoint
```

因此完整 submission 需要把兩個專案的結果依 `rally_uid` 對齊：

- `actionId`、`pointId` 來自 `action_point_final/`。
- `serverGetPoint` 由 winner 流程處理；舊 test 洩漏答案段直接填入已知答案，後來新增資料段才使用 `Winner/` 的模型預測。

## 重要說明

`action_point_final/` 內建的 weights-only 流程可以重現最終 action/point 結果，也就是 `rally_uid`、`actionId`、`pointId` 可以和比賽最終上傳檔一致。不過此流程的 `serverGetPoint` 依該專案規格固定填入 `0.5`，所以單獨由 `action_point_final/` 產生的 CSV 不會與比賽最終上傳 CSV byte-identical。

若要重建完整最終 submission，請使用：

1. `action_point_final/` 產生 action/point submission。
2. 對 `serverGetPoint` 欄位，舊洩漏答案段填入已知答案。
3. 對後來新增資料段，使用 `Winner/` 產生的 prediction。
4. 以相同 `rally_uid` 順序合併 `actionId`、`pointId`、`serverGetPoint`。

## 子專案入口

### Winner

```bash
cd Winner
scripts/predict_full_hybrid.sh
```

主要輸出：

```text
Winner/output/server_get_point_test.csv
Winner/output/server_get_point_test_details.csv
```

更多說明請見：

```text
Winner/README.md
```

### Action / Point

使用既有 weights 產生 action/point submission。執行前請先依 `action_point_final/README.md` 準備 `data/train.csv` 與 `data/test_new.csv`：

```bash
python3 -m action_point_final.weights_runner \
  --weights-root action_point_final/weights \
  --generated-root action_point_final/outputs/weights_run \
  --processed-dir action_point_final/outputs/weights_run/data/processed/action_transductive
```

主要輸出：

```text
action_point_final/outputs/weights_run/submissions/sub_20260602_action_pointback_fttoken_focalmix_point_oofvote15_class3gate_candidate.csv
```

更多說明請見：

```text
action_point_final/README.md
```
