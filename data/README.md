# Dataset — NSL-KDD

This project uses the **NSL-KDD** benchmark dataset for network intrusion
detection. The dataset files are **not committed** to the repository (see
`.gitignore`). Download them and place them in this `data/` folder before
running any code.

## Download

Official source (University of New Brunswick, CIC):
https://www.unb.ca/cic/datasets/nsl.html

Alternative (Kaggle mirror):
Search "NSL-KDD" on https://www.kaggle.com/datasets

## Expected Files

Place the following files in this directory:

```
data/
├── KDDTrain+.txt    (or KDDTrain+.csv)
├── KDDTest+.txt     (or KDDTest+.csv)
└── (optional) KDDTrain+_20Percent.txt   # smaller subset for fast testing
```

## Notes

- The dataset has 41 features plus a label column.
- Attack types map into 5 categories: Normal, DoS, Probe, R2L, U2R.
- `src/preprocessing.py` handles encoding of categorical features
  (protocol_type, service, flag) and normalisation.

## If your lecturer wants the repo self-contained

If the marker should be able to run everything without downloading anything,
comment out the data exclusion lines in `.gitignore` and commit the files
(they total well under 25 MB, which is within GitHub's comfortable limit).
