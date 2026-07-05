# YOLO Dataset Format Documentation

This folder contains scripts and documentation for handling YOLO datasets. We support three primary computer vision tasks:
1. **Horizontal Bounding Box (HBB)** - Standard Object Detection.
2. **Oriented Bounding Box (OBB)** - Rotated Object Detection.
3. **Instance Segmentation** - Pixel-level boundary masking.

---

## 📂 Standard Directory Structure

To train a YOLO model, the dataset must follow this directory structure. The scripts in this repository help import, validate, export, and zip folders following this structure.

```text
__<project_name>__version(<version>)__<task_type>___<date>__/
│
├── dataset.yaml                 # Configuration file detailing class names and dataset paths
│
├── images/                      # Image files
│   ├── train/                   # Images used for training
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── val/                     # Images used for validation
│       ├── image3.jpg
│       └── image4.jpg
│
└── labels/                      # Ground truth label files
    ├── train/                   # Labels corresponding to train images (same names, .txt extension)
    │   ├── image1.txt
    │   └── image2.txt
    └── val/                     # Labels corresponding to val images
        ├── image3.txt
        └── image4.txt
```

> [!IMPORTANT]
> The names of the image file and its corresponding label file must be identical (except for the extension). For example: `image1.jpg` must have a corresponding label file `image1.txt`.

---

## 📝 Label File Specifications

All coordinates in the label `.txt` files must be **normalized** relative to the image width and height (values between `0.0` and `1.0`).

### 1. Horizontal Bounding Box (HBB)
For standard object detection, each label file contains one line per object using the following format:
```text
<class_id> <x_center> <y_center> <width> <height>
```
* **`<class_id>`**: Integer representing the object class (0-indexed).
* **`<x_center>`**, **`<y_center>`**: Center coordinates of the bounding box (normalized, 0 to 1).
* **`<width>`**, **`<height>`**: Width and height of the bounding box (normalized, 0 to 1).

Example:
```text
0 0.301250 0.402500 0.152500 0.255000
1 0.704500 0.512200 0.085000 0.112000
```

---

### 2. Oriented Bounding Box (OBB)
For oriented/rotated object detection, each object is represented by 4 corner points (8 coordinates total) ordered clockwise starting from the top-left-ish corner:
```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
```
* Coordinates must be normalized (0 to 1).

Example:
```text
0 0.25 0.20 0.45 0.20 0.45 0.50 0.25 0.50
```

---

### 3. Instance Segmentation
For segmentation tasks, each object is represented by a polygon outline containing any number of coordinates (`N` vertices):
```text
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ... <xn> <yn>
```
* Coordinates must be normalized (0 to 1).

Example:
```text
0 0.38 0.40 0.42 0.38 0.48 0.41 0.46 0.52 0.35 0.49
```

---

## ⚙️ Dataset YAML Configuration (`dataset.yaml`)

This configuration file tells the YOLO framework where to find the data and how classes are mapped.

```yaml
path: ./__my_project__version(v1)__hbb___20260705__  # Path relative to working directory or absolute
train: images/train                                  # Train images (relative to 'path')
val: images/val                                      # Val images (relative to 'path')
test:                                                # Test images (optional)

# Dictionary of class names
names:
  0: person
  1: bicycle
  2: car
```

---

## 🏷️ Folder Naming Convention

When importing or exporting datasets, directories should be named using the following format:
```text
__<project_name>__version(<version>)__<task_type>___<date>__
```
* **`<project_name>`**: Unique name of the dataset/project.
* **`<version>`**: Version string, e.g., `v1`, `v1.2`, `v2`.
* **`<task_type>`**: The task type, which must be either `hbb`, `obb`, or `segmentation`.
* **`<date>`**: The creation or version date, formatted as `YYYYMMDD`.

Example:
```text
__my_detector__version(v1)__hbb___20260705__
```

---

## 🚀 Two-Stage Dataset Pipeline

To simplify the workflow, the pipeline is divided into two distinct, dedicated execution scripts: Pre-Annotation (`prepare_data.py`) and Post-Annotation (`package_data.py`). It handles caching, downloading, frame extraction, splitting, and packaging under a `./tmp/` directory structure.

### 🔄 The Full Lifecycle Workflow

```mermaid
graph TD
    A[S3 or Local Nested Videos] -->|prepare_data.py| B[./tmp/raw_videos]
    B -->|prepare_data.py| C[./tmp/extracted_frames]
    C -->|Manual Annotation| D[Annotated Frames + TXT Labels]
    D -->|package_data.py| E[__project__version(v1)__hbb___date__]
    E -->|Train/Val Split & YAML| F[Final YOLO Dataset]
```

---

### 📥 Stage 1: Pre-Annotation Preparation (`prepare_data.py`)

Downloads/gathers video files from an S3 bucket or local path, flattens them into `tmp/raw_videos/`, and extracts frames based on frame or time intervals into `tmp/extracted_frames/`.

**How to run:**
1. Configure `downloader` (type, local_path or s3_path) and `extractor` sections in `dataset/config.json`.
2. Run the preparation stage:
   ```bash
   python dataset/prepare_data.py
   ```

*Results:*
* Raw videos downloaded to: `./tmp/raw_videos/`
* Extracted frames saved to: `./tmp/extracted_frames/`

---

### 🎨 Manual Annotation Stage (User Action)

1. Open your annotation tool of choice (e.g. CVAT, LabelImg, Roboflow).
2. Point the image directory to `./tmp/extracted_frames/`.
3. Annotate the objects and export the annotations in **YOLO format** (giving you `.txt` files).
4. Save the `.txt` label files directly into the same `./tmp/extracted_frames/` directory (or configure a separate labels path in the config).

---

### 📦 Stage 2: Post-Annotation Packaging (`package_data.py`)

Reads the annotated images and label files, splits them randomly based on your custom split ratio (e.g., 80% train, 20% validation), creates the named directory according to the naming convention, and packages everything with `dataset.yaml`.

**How to run:**
1. Configure the `dataset_info`, `packaging` (split ratio, classes) in `dataset/config.json`.
2. Run the packaging stage:
   ```bash
   python dataset/package_data.py
   ```

*Results:*
* Final structured dataset: `./__traffic_analysis__version(v1)__hbb___20260705__/`
* Automatic validation report checking that images, labels, splits, and YAML configurations are complete and format-compliant.

