# Data

The data was provided to participants of the CU Liver Fibrosis Severity Prediction competition
(Super AI Engineer Season 5, hosted on Kaggle by Chulalongkorn University and AIAT). It is
medical data and is not redistributable. Nothing from it (images, rows, IDs) is in this repo.

## Expected layout

```
data/
  train.csv
  test_submission.csv
  images/            # one file per image_name, <image_name>.png or <image_name>.jpg
```

Paths are set in `configs/*.yaml` (`data.train_csv`, `data.test_csv`, `data.image_dir`).

## Schema

`train.csv` (1,772 rows):

| column | type | meaning |
|---|---|---|
| `subject` | string | subject ID; used to keep a subject's images in one split |
| `image_name` | string | image file name without extension |
| `view` | string | probe view: `Intercostal`, `Subcostal_hepatic_vein` or `Liver/RK` |
| `SWE fibrosis stage` | string | fibrosis stage from shear-wave elastography: `F0-1`, `F2`, `F3`, `F4`, or `-` (missing) |
| `TE(kPa)` | float | transient elastography liver stiffness in kPa (regression target) |
| `TE result` | string | fibrosis stage derived from TE (not used as an input) |

`test_submission.csv` (433 rows) gives `image_name`, `view` and `SWE fibrosis stage`; `TE(kPa)` is
the column a submission fills in.

The CNN configs drop rows whose stage is `-`; the MedGemma config keeps them and passes `-` in
the prompt.
