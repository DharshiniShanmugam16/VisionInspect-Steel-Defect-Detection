# Saved Models (`models/saved/`)

Trained Keras `.keras` model checkpoints are stored in `models/saved/`:

- `custom_cnn.keras` — Custom 4-block CNN trained from scratch
- `resnet50_transfer.keras` — ResNet50 ImageNet backbone (frozen) + custom classification head
- `resnet50_finetuned.keras` — ResNet50 after optional top-layer fine-tuning

Model weights are excluded from Git via `.gitignore`. Run the training scripts from the repository root to generate them:

```powershell
python scripts/train_cnn.py
python scripts/train_resnet.py
```
