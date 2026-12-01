# Dataset Setup Guide (`data/`)

VisionInspect is designed for the **NEU Surface Defect Database (NEU-DET / NEU-CLS)** covering six hot-rolled steel strip surface defect classes:

1. `Crazing` (`Cr`)
2. `Inclusion` (`In`)
3. `Patches` (`Pa`)
4. `Pitted Surface` (`PS`)
5. `Rolled-in Scale` (`RS`)
6. `Scratches` (`Sc`)

## Where to Obtain the Dataset

The NEU Surface Defect Database was created by Northeastern University (K. Song and Y. Yan, *Applied Surface Science*, 2013). Because Kaggle and academic mirrors require manual download or authentication, the dataset is **not bundled** in this repository.

You can obtain it from:
- **Kaggle (NEU Metal Surface Defects Data / NEU Surface Defect Database)**: Search for `NEU Surface Defect Database` on [https://www.kaggle.com](https://www.kaggle.com).
- **Northeastern University Faculty Page / Official Academic Release**: Referenced in Song & Yan (2013), *"A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects"*.

## Supported Directory Layouts

Extract the downloaded dataset into `data/dataset/`. VisionInspect's loader automatically detects any of the following layouts:

### Option A: Class Subfolders (Recommended)
```text
data/dataset/
├── Crazing/           (or crazing/, Cr/)
├── Inclusion/         (or inclusion/, In/)
├── Patches/           (or patches/, Pa/)
├── Pitted Surface/    (or pitted_surface/, PS/)
├── Rolled-in Scale/   (or rolled-in_scale/, RS/)
└── Scratches/         (or scratches/, Sc/)
```

### Option B: Nested `train/` and `validation/` Folders (Kaggle `NEU-DET` layout)
```text
data/dataset/
├── train/
│   └── images/
│       ├── crazing/
│       └── ...
└── validation/
    └── images/
        ├── crazing/
        └── ...
```

### Option C: Flat Folder with NEU Filename Prefixes
```text
data/dataset/
├── Cr_1.bmp
├── In_1.bmp
├── Pa_1.bmp
├── PS_1.bmp
├── RS_1.bmp
└── Sc_1.bmp
```

### Option D: `labels.csv` Manifest
Place a `labels.csv` inside `data/dataset/` with columns `filename` (or `filepath`) and `label` (or `class`).

## Next Steps

After placing the images in `data/dataset/`, run:

```powershell
python scripts/prepare_dataset.py
python scripts/analyze_dataset.py
```

This validates image readability, checks for exact duplicate files using SHA-256 hashes, and creates a deterministic stratified split manifest at `data/splits.csv`.
