# Local competition data

Download the competition files from Kaggle and place them here before training or prediction:

```text
public/
├── train.csv
├── sample_submission.csv
├── train/
│   └── <image_id>.jpg
└── test/
    └── <image_id>.jpg
```

The training script expects `train.csv`, `train/`, and `test/`; prediction also requires `sample_submission.csv`. Raw images and annotations are excluded from Git by the repository's `.gitignore`. Follow the competition's access and data-use terms.
