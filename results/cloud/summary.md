# Cloud training results

Mean ± sample SD over training seeds. All rows use the same HAM10000 test images as the deployed model.

## HAM10000 test

| Model | Seeds | Accuracy | Balanced acc | Macro AUROC | Mel AUROC | Mel recall | Mel sens @90% spec |
|---|---|---|---|---|---|---|---|
| Deployed EfficientNet-B0 | 1 | 0.826 | 0.710 | 0.961 | 0.912 | 0.533 | 0.701 |
| ConvNeXt, HAM10000 only | 3 | 0.757 ± 0.055 | 0.787 ± 0.010 | 0.974 ± 0.001 | 0.935 ± 0.002 | 0.739 ± 0.019 | 0.778 ± 0.012 |
| ConvNeXt, HAM10000 only, 3-seed ensemble | | 0.722 | 0.808 | 0.977 | 0.940 | 0.737 | 0.802 |
| ConvNeXt, HAM10000 + BCN20000 | 3 | 0.800 ± 0.030 | 0.806 ± 0.037 | 0.975 ± 0.004 | 0.932 ± 0.012 | 0.691 ± 0.080 | 0.770 ± 0.036 |
| ConvNeXt, HAM10000 + BCN20000, 3-seed ensemble | | 0.815 | 0.831 | 0.979 | 0.941 | 0.731 | 0.790 |

## BCN20000 test (Barcelona)

| Model | Seeds | Accuracy | Balanced acc | Macro AUROC | Mel AUROC | Mel recall | Mel sens @90% spec |
|---|---|---|---|---|---|---|---|
| ConvNeXt, HAM10000 only (never saw this hospital) | 3 | 0.472 ± 0.037 | 0.510 ± 0.041 | 0.849 ± 0.002 | 0.792 ± 0.010 | 0.510 ± 0.035 | 0.451 ± 0.008 |
| ConvNeXt, HAM10000 only, 3-seed ensemble | | 0.506 | 0.537 | 0.858 | 0.803 | 0.531 | 0.462 |
| ConvNeXt, HAM10000 + BCN20000 | 3 | 0.612 ± 0.039 | 0.627 ± 0.018 | 0.918 ± 0.005 | 0.867 ± 0.008 | 0.528 ± 0.039 | 0.593 ± 0.023 |
| ConvNeXt, HAM10000 + BCN20000, 3-seed ensemble | | 0.636 | 0.653 | 0.929 | 0.876 | 0.538 | 0.617 |

## Outside test: 2,903 ISIC archive images no model trained on

| Model | Seeds | Mel AUROC | Mel sens @90% spec | Mel caught at the HAM 95% threshold | Others cleared at that threshold |
|---|---|---|---|---|---|
| ConvNeXt, HAM10000 only | 3 | 0.804 ± 0.021 | 0.482 ± 0.046 | 0.847 ± 0.039 | 0.557 ± 0.091 |
| ConvNeXt, HAM10000 + BCN20000 | 3 | 0.844 ± 0.013 | 0.569 ± 0.018 | 0.888 ± 0.013 | 0.571 ± 0.053 |

## HAM10000 test recall by class (mean)

| Model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| Deployed | 0.83 | 0.75 | 0.51 | 0.60 | 0.53 | 0.94 | 0.81 |
| ConvNeXt, HAM10000 only | 0.74 | 0.83 | 0.71 | 0.83 | 0.74 | 0.76 | 0.90 |
| ConvNeXt, HAM10000 + BCN20000 | 0.76 | 0.85 | 0.67 | 0.93 | 0.69 | 0.83 | 0.90 |

**Chosen on validation:** ConvNeXt, HAM10000 + BCN20000 (ConvNeXt, HAM10000 only: 1.7764, ConvNeXt, HAM10000 + BCN20000: 1.7813)
