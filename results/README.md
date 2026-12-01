# Evaluation & Analysis Outputs (`results/`)

This directory stores generated training histories, dataset statistics, evaluation metrics, confusion matrices, and comparison charts:

- `dataset_analysis.json` & `dataset_class_distribution.png` & `dataset_samples.png`
- `cnn_history.json` & `cnn_training_curves.png`
- `resnet50_history.json` & `resnet50_training_curves.png`
- `resnet50_finetuned_history.json` & `resnet50_finetuned_training_curves.png`
- `evaluation_summary.json`
- `confusion_matrix_cnn.png`, `confusion_matrix_resnet50.png`
- `model_comparison.png`, `training_comparison.png`

All generated `.json`, `.csv`, and `.png` files are ignored by Git (see `.gitignore`) so only genuine local outputs appear in the app.
