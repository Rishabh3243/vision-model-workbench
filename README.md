# YOLO Vision Model Workbench

This workspace provides a structured framework for managing YOLO datasets, training models, running inference, and exporting models while strictly adhering to a standardized project versioning and naming convention.

---

## 🗂️ Project Structure

The project is organized into modular folders, each containing its respective scripts:

```text
vision-model-workbench/
├── dataset/                     # Dataset management
│   ├── README.md                # Documentation on YOLO dataset formats and the pipeline
│   ├── config.json              # Dataset & pipeline configuration settings (JSON format)
│   ├── prepare_data.py          # Pre-annotation script to download and extract frames
│   ├── package_data.py          # Post-annotation script to split and package YOLO dataset
│   ├── video_downloader.py      # Video download and gathering utility
│   ├── frame_extractor.py       # Frame extraction utility
│   └── manage_dataset.py        # CLI helper for dataset init/import/export/validation
│
├── train/                       # Model training
│   └── train.py                 # Script to train YOLO models and save output weights
│
├── predict/                     # Inference & testing
│   └── predict.py               # Script to run predictions and name output runs consistently
│
├── export/                      # Model format conversions
│   └── export.py                # Script to convert models (ONNX, TensorRT, etc.)
│
└── utils/                       # Shared utilities
    ├── config_manager.py        # Dotted-key configuration parser for config.json
    └── naming_utils.py          # Naming convention formatting and parsing functions
```

---

## 🏷️ Naming Convention

All datasets and exported model outputs follow this strict naming format:
```text
__<project_name>__version(<version>)__<task_type>___<date>__
```
* **`<project_name>`**: Name of the target project (e.g., `traffic_detector`).
* **`<version>`**: Version tag (e.g., `v1`, `v2.1`).
* **`<task_type>`**: Type of task:
  * `hbb`: Horizontal Bounding Box (Object Detection)
  * `obb`: Oriented Bounding Box (Rotated Detection)
  * `segmentation`: Instance Segmentation
* **`<date>`**: Creation date formatted as `YYYYMMDD` (e.g., `20260705`).

*Examples:*
* **Dataset directory**: `__traffic_detector__version(v1)__hbb___20260705__/`
* **Model weights**: `__traffic_detector__version(v1)__hbb___20260705__.pt`
* **Exported ONNX model**: `__traffic_detector__version(v1)__hbb___20260705__.onnx`

---

## 🚀 How to Use

### 📦 1. Dataset Management (`dataset/manage_dataset.py`)

#### Initialize a Template Dataset:
Creates a boilerplate YOLO folder structure and a template `dataset.yaml`:
```bash
python dataset/manage_dataset.py init -p traffic_detector -v v1 -t hbb
```

#### Validate a Dataset:
Inspects the directory, ensuring that `images` and `labels` subdirectories are properly matching and complete:
```bash
python dataset/manage_dataset.py validate -p "__traffic_detector__version(v1)__hbb___20260705__"
```

#### Export a Dataset:
Validates and packages the dataset folder into a `.zip` archive matching the naming convention:
```bash
python dataset/manage_dataset.py export -p "__traffic_detector__version(v1)__hbb___20260705__"
```

#### Import a Dataset:
Unpacks a dataset `.zip` archive and dynamically updates paths inside the `dataset.yaml` file:
```bash
python dataset/manage_dataset.py import -z "__traffic_detector__version(v1)__hbb___20260705__.zip" -o ./extracted_datasets
```

---

### 🔄 2. Two-Stage Dataset Pipeline

This pipeline processes raw videos into a structured, split, and validated YOLO dataset using temporary folders.

#### Stage 1: Pre-Annotation Preparation (`prepare_data.py`)
Downloads videos (S3 or local relative path) to `./tmp/raw_videos` and extracts frames based on specified intervals to `./tmp/extracted_frames` for annotation:
```bash
python dataset/prepare_data.py
```

*Note: After running Stage 1, you manually annotate the frames in `./tmp/extracted_frames` and place the `.txt` label files in the same directory.*

#### Stage 2: Post-Annotation Splitting & Packaging (`package_data.py`)
Splits annotated data randomly into train/val folders, generates a `dataset.yaml` with configured classes, names the output folder according to the naming convention, and runs validation checks:
```bash
python dataset/package_data.py
```

---

### 🏋️ 3. Training Models (`train/train.py`)

Train a model on your custom dataset. The training run outputs and the final best weights will automatically be named after the naming convention:
```bash
python train/train.py -p traffic_detector -v v1 -t hbb -d "__traffic_detector__version(v1)__hbb___20260705__" --epochs 100 --batch 16 --model yolov8n.pt
```
*Outputs:*
* Run logs and intermediate results saved to: `runs/__traffic_detector__version(v1)__hbb___20260705__/`
* Best weights renamed and copied to: `weights/__traffic_detector__version(v1)__hbb___20260705__.pt`

---

### 🎯 4. Running Predictions (`predict/predict.py`)

Run inference on images, video, or directories. The results will be saved under a folder named after your model's version name to maintain consistency:
```bash
python predict/predict.py -m "weights/__traffic_detector__version(v1)__hbb___20260705__.pt" -s "path/to/test/images"
```
*Outputs saved to:* `runs/predict/__traffic_detector__version(v1)__hbb___20260705__/`

---

### 🔄 5. Exporting Models (`export/export.py`)

Convert PyTorch model weights (`.pt`) to optimized runtime formats like ONNX, TensorRT, OpenVINO, or TFLite. The output file inherits the model's exact naming convention:
```bash
python export/export.py -m "weights/__traffic_detector__version(v1)__hbb___20260705__.pt" -f onnx --simplify
```
*Outputs saved to:* `weights/__traffic_detector__version(v1)__hbb___20260705__.onnx`

---

## 🛠️ Installation & Setup

1. Clone this repository.
2. Install Python dependencies:
   ```bash
   pip install ultralytics pyyaml
   ```