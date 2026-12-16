# UIADet

UIADet adapts [DEIM](https://github.com/Intellindust-AI-Lab/DEIM) for underwater object detection with a ResNet-50 backbone and an RT-DETRv2 decoder. This repository contains the implementation and three configuration files. Supply your own COCO-format images and annotations. No datasets, model weights or experiment outputs are distributed here.

## Model

- **Underwater Feature Adaptive Module (UFAM)** — `engine/deim/underwater_encoder.py` implements contrast adjustment and residual edge enhancement. `HybridEncoder` in `engine/deim/hybrid_encoder.py` applies UFAM to the projected S3 and S4 maps before cross-scale fusion. The corresponding indices are 0 and 1.
- **Illumination Attention Mechanism (IAM)** — the implementation uses the flag `HybridEncoder.use_iaa` and the class `IlluminationAwareAttention`. At S5, global average pooling and two pointwise projections (256 → 64 → 8) give one logit per head. Head h scales its post-softmax attention by `a[h] * (0.5 + sigmoid(logit[h]))`, shared over token pairs.
- **Underwater Aware Loss (UAL)** — see `engine/deim/underwater_criterion.py` and `engine/deim/deim_criterion.py`. The final decoder matches receive SAFL, ORL and BCL. Their internal weights (1.0, 0.5, 0.3) multiply the configuration weights (0.5, 0.3, 0.2), giving effective coefficients of 0.50, 0.15 and 0.06. The decoder supplies no BCL feature tensor, so BCL uses its coordinate penalty. The loss expects a nonempty local set of matched targets.

## Run

Start at the repository root with a compatible installation of PyTorch and torchvision. The model was checked with PyTorch 2.7.0 and torchvision 0.22.0. Install the remaining dependencies with `python -m pip install -r requirements.txt`.

Edit the image and annotation paths under `train_dataloader.dataset` and `val_dataloader.dataset` in the selected YAML file. The supplied configurations use category IDs directly. Set `num_classes` greater than the largest category ID in your annotations. The ResNet-50 loader looks for pretrained backbone weights in `./weights/` and can download them on first use. For random initialization pass `PResNet.pretrained=False` after `-u`.

| Configuration | Data root | Class slots | Default epochs |
| --- | --- | ---: | ---: |
| `configs/uiadet_ruod.yml` | `data/RUOD/` | 11 | 60 |
| `configs/uiadet_utdac2020.yml` | `data/UTDAC2020/` | 6 | 100 |
| `configs/uiadet_duo.yml` | `data/DUO/` | 5 | 60 |

For a single GPU, the commands below override both default batch sizes (16) to 4. Replace the configuration and checkpoint path as needed.

```bash
python train.py -c configs/uiadet_utdac2020.yml --use-amp --seed 0 -u train_dataloader.total_batch_size=4 val_dataloader.total_batch_size=4
python train.py -c configs/uiadet_utdac2020.yml --test-only -r outputs/uiadet_utdac2020/best_stg2.pth -u PResNet.pretrained=False val_dataloader.total_batch_size=4
```

The configurations enable all three components. They describe the current implementation. For an older checkpoint that bypassed UFAM during training, use `HybridEncoder.ufam_idx=[]` as an evaluation override. This bypass was used for the archived RUOD feature analysis. Verify checkpoint compatibility before comparing results across versions.

## Attribution

This distribution adapts DEIM and retains the source notices for RT-DETR, D-FINE and other incorporated components. Changes include the underwater encoder and losses, their integration, and dataset-specific configurations. See [LICENSE](LICENSE).

