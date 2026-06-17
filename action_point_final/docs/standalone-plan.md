# Action Point Final Standalone Usage

Action Point Final 可以作為獨立專案放在資料根目錄下執行。建議目錄如下：

```text
project-root/
├── action_point_final/
├── data/train.csv
└── data/test_new.csv
```

## Dry Run

```bash
bash action_point_final/scripts/run_full.sh --dry-run
bash action_point_final/scripts/run_smoke.sh --dry-run
bash action_point_final/scripts/verify.sh --dry-run
python3 -m action_point_final.weights_runner --dry-run
```

## Full Rebuild

```bash
bash action_point_final/scripts/run_full.sh
```

## Smoke Rebuild

```bash
bash action_point_final/scripts/run_smoke.sh
```

## Verify

```bash
bash action_point_final/scripts/verify.sh
```

## Expected Outputs

- `outputs/action_point_final/data/train_final_fixed.csv`
- `data/processed/action_point_final/action_transductive/`
- `outputs/action_point_final/checkpoints/`
- `outputs/action_point_final/reports/`
- `outputs/action_point_final/submissions/`
