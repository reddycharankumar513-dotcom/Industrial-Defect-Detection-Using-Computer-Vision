Arrange your labelled images in this directory:

```text
data/images/
├── train/
│   ├── defect/  # labelled defective images
│   └── good/    # labelled non-defective images
└── val/
    ├── defect/
    └── good/
```

Use images you have permission to use. Keep train/validation images separated by source item or production batch where possible; near-duplicate images across splits inflate evaluation results. MVTec AD is an anomaly-detection dataset and may require a different pipeline than this simple binary classifier. Do not treat this prototype as an aircraft-certified inspection tool.
