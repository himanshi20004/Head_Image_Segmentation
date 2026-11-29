| Model | DSC ↑ | IoU ↑ | HD95 (mm) ↓ | Mean HC error (mm) ↓ | HC error (%) ↓ | BPD error (mm) ↓ |
|---|---|---|---|---|---|---|
| ResNet34 Attn U-Net | 0.9470 ± 0.0945 | 0.9084 ± 0.1052 | 3.86 ± 5.15 | **6.49 ± 7.25** | 3.98 ± 6.60 | 1.10 ± 1.94 |
| ResNet34 Attn U-Net + Transformer | **0.9556 ± 0.0353** | **0.9168 ± 0.0562** | **3.45 ± 2.48** | 6.77 ± 5.59 | **3.85 ± 3.98** | **0.81 ± 0.86** |

*Mean ± SD over test images (original resolution); best value in bold.*

Paired Wilcoxon signed-rank p-values (resnet_attunet vs trans_resnet_attunet): DSC p=0.0821, HD95 p=0.0693, HC error p=0.0152.
