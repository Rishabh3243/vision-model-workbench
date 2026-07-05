import os
import sys
import argparse
import configparser
import datetime
import random
import shutil
import yaml  # Still used to save output dataset.yaml
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.naming_utils import generate_name
from dataset.video_downloader import run_downloader
from dataset.frame_extractor import run_frame_extractor
from dataset.manage_dataset import init_dataset, validate_dataset

def load_pipeline_config(config_path: str) -> configparser.ConfigParser:
    """Loads the INI-style .config file."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file '{path}' not found.")
        
    config = configparser.ConfigParser()
    try:
        config.read(path)
        return config
    except Exception as e:
        raise ValueError(f"Failed to parse configuration file: {e}")

def run_prepare_stage(config: configparser.ConfigParser):
    """Stage 1: Downloads videos and extracts frames to a temporary directory."""
    raw_videos_dir = Path(config.get("temp_paths", "raw_videos_dir", fallback="./tmp/raw_videos")).resolve()
    extracted_frames_dir = Path(config.get("temp_paths", "extracted_frames_dir", fallback="./tmp/extracted_frames")).resolve()
    
    # 1. Create temp directories
    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    extracted_frames_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Downloader settings
    source_type = config.get("downloader", "source_type", fallback="local")
    source_path = config.get("downloader", "source_path", fallback="")
    extensions_str = config.get("downloader", "extensions", fallback=".mp4, .avi, .mkv, .mov")
    video_extensions = [e.strip() for e in extensions_str.split(",") if e.strip()]
    
    aws_creds = None
    if source_type.lower() == "s3":
        aws_access_key = config.get("s3_config", "aws_access_key_id", fallback="")
        aws_secret_key = config.get("s3_config", "aws_secret_access_key", fallback="")
        aws_region = config.get("s3_config", "region_name", fallback="us-east-1")
        if aws_access_key and aws_secret_key:
            aws_creds = {
                "aws_access_key_id": aws_access_key,
                "aws_secret_access_key": aws_secret_key,
                "region_name": aws_region
            }
            
    print("\n" + "="*60)
    print(" STAGE 1: PRE-ANNOTATION PREPARATION")
    print("="*60)
    print(f"[INFO] 1. Downloading/Gathering videos to: {raw_videos_dir}")
    
    try:
        downloaded = run_downloader(
            source_type=source_type,
            source_path=source_path,
            dest_dir=str(raw_videos_dir),
            extensions=video_extensions,
            aws_creds=aws_creds
        )
        print(f"[SUCCESS] Download completed. Gathered {len(downloaded)} videos.")
    except Exception as e:
        print(f"[ERROR] Downloader failed: {e}")
        sys.exit(1)
        
    if not downloaded:
        print("[WARNING] No videos downloaded. Check source path or extensions. Exiting stage.")
        return

    # 3. Frame Extraction
    interval_type = config.get("extractor", "interval_type", fallback="frame")
    interval_value = config.getfloat("extractor", "interval_value", fallback=30.0)
    output_format = config.get("extractor", "output_format", fallback=".jpg")
    
    print(f"\n[INFO] 2. Extracting frames to temporary folder: {extracted_frames_dir}")
    try:
        extracted_count = run_frame_extractor(
            video_dir=str(raw_videos_dir),
            output_dir=str(extracted_frames_dir),
            interval_type=interval_type,
            interval_value=interval_value,
            output_format=output_format
        )
        print("\n" + "="*60)
        print("[SUCCESS] Stage 1 (Prepare) Completed Successfully!")
        print(f"Extracted {extracted_count} frames into: {extracted_frames_dir}")
        print("ACTION REQUIRED: Manually annotate the frames inside this folder before running Stage 2 (Package).")
        print("="*60 + "\n")
    except Exception as e:
        print(f"[ERROR] Frame extractor failed: {e}")
        sys.exit(1)

def run_package_stage(config: configparser.ConfigParser):
    """Stage 2: Takes annotated images and labels, splits them, and packages into final YOLO dataset folder."""
    project_name = config.get("dataset_info", "project_name", fallback="my_project")
    version = config.get("dataset_info", "version", fallback="v1")
    task_type = config.get("dataset_info", "task_type", fallback="hbb")
    
    annotated_images_dir = Path(config.get("packaging", "annotated_images_dir", fallback="./tmp/extracted_frames")).resolve()
    annotated_labels_dir = Path(config.get("packaging", "annotated_labels_dir", fallback="./tmp/extracted_frames")).resolve()
    train_ratio = config.getfloat("packaging", "train_ratio", fallback=0.8)
    
    # Load classes
    classes = {}
    if config.has_section("classes"):
        for k, v in config.items("classes"):
            try:
                classes[int(k)] = v
            except ValueError:
                pass
    if not classes:
        classes = {0: "class_0"}
        
    base_dir = Path(config.get("paths", "dataset_base_dir", fallback=".")).resolve()
    
    print("\n" + "="*60)
    print(" STAGE 2: POST-ANNOTATION SPLITTING & PACKAGING")
    print("="*60)
    
    if not annotated_images_dir.exists():
        print(f"[ERROR] Annotated images directory '{annotated_images_dir}' does not exist.")
        sys.exit(1)
        
    # 1. Scan and match images with labels
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_files = list(annotated_images_dir.iterdir())
    
    images = [f for f in all_files if f.is_file() and f.suffix.lower() in img_exts]
    
    if not images:
        print(f"[ERROR] No images found in '{annotated_images_dir}'. Did you run Stage 1 or place frames there?")
        sys.exit(1)
        
    print(f"[INFO] Found {len(images)} images in input folder.")
    
    pairs: List[Tuple[Path, Path]] = []
    missing_labels_count = 0
    
    for img in images:
        lbl = annotated_labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            # Include as background image (create empty label)
            pairs.append((img, None))
            missing_labels_count += 1
            
    if missing_labels_count > 0:
        print(f"[WARNING] Found {missing_labels_count} images without corresponding label .txt files.")
        print(f"[INFO] Missing label files will be created as empty labels (treated as background images).")
        
    # 2. Shuffle and split
    random.seed(42) # Seed for reproducible splitting
    random.shuffle(pairs)
    
    split_idx = int(len(pairs) * train_ratio)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    
    print(f"[INFO] Split details:")
    print(f"  Total samples: {len(pairs)}")
    print(f"  Train split:   {len(train_pairs)} samples ({train_ratio*100:.1f}%)")
    print(f"  Val split:     {len(val_pairs)} samples ({(1-train_ratio)*100:.1f}%)")
    
    # 3. Generate folder structure matching naming convention
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    folder_name = generate_name(project_name, version, task_type, date_str)
    dataset_path = base_dir / folder_name
    
    print(f"[INFO] Creating YOLO dataset folder at: {dataset_path}")
    
    # Initialize directory structure
    for split_name in ["train", "val"]:
        (dataset_path / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dataset_path / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        
    # 4. Copy split files
    def copy_pairs(pairs_list: List[Tuple[Path, Path]], split_name: str):
        img_dest_dir = dataset_path / "images" / split_name
        lbl_dest_dir = dataset_path / "labels" / split_name
        
        for img, lbl in pairs_list:
            # Copy image
            shutil.copy2(img, img_dest_dir / img.name)
            
            # Copy or create empty label
            lbl_dest = lbl_dest_dir / f"{img.stem}.txt"
            if lbl and lbl.exists():
                shutil.copy2(lbl, lbl_dest)
            else:
                lbl_dest.touch() # Create empty file for background images
                
    print("[INFO] Distributing images and label files to splits...")
    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")
    
    # 5. Generate final dataset.yaml (for YOLO training)
    yaml_content = {
        "path": str(dataset_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {int(k): str(v) for k, v in classes.items()}
    }
    
    yaml_file = dataset_path / "dataset.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
        
    print(f"[INFO] Generated dataset.yaml config.")
    
    # 6. Validate the final packaged dataset
    print("\n[INFO] Running YOLO dataset validation checks...")
    validation_ok = validate_dataset(str(dataset_path))
    
    if validation_ok:
        print("\n" + "="*60)
        print("[SUCCESS] YOLO Dataset Package Formatted Successfully!")
        print(f"Packaged dataset: {dataset_path}")
        print("="*60 + "\n")
    else:
        print("\n" + "="*60)
        print("[WARNING] Packaging completed, but validation failed.")
        print("Please check the errors above.")
        print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split and Package Annotated Frames into YOLO Datasets")
    parser.add_argument("--stage", "-s", choices=["prepare", "package"], required=True,
                        help="Pipeline stage to run. 'prepare' (pre-annotation) or 'package' (post-annotation)")
    parser.add_argument("--config", "-c", default="dataset/pipeline.config",
                        help="Path to pipeline config (.config) file (default: dataset/pipeline.config)")
    
    args = parser.parse_args()
    
    try:
        config = load_pipeline_config(args.config)
        if args.stage == "prepare":
            run_prepare_stage(config)
        elif args.stage == "package":
            run_package_stage(config)
    except Exception as e:
        print(f"[ERROR] Pipeline execution failed: {e}")
        sys.exit(1)
