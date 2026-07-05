import os
import sys
import argparse
import yaml
import datetime
import random
import shutil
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

def load_pipeline_config(config_path: str) -> Dict[str, Any]:
    """Loads the YAML configuration file."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file '{path}' not found.")
        
    with open(path, "r") as f:
        try:
            return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse YAML configuration: {e}")

def run_prepare_stage(config: Dict[str, Any]):
    """Stage 1: Downloads videos and extracts frames to a temporary directory."""
    temp_paths = config.get("temp_paths", {})
    downloader_cfg = config.get("downloader", {})
    extractor_cfg = config.get("extractor", {})
    
    raw_videos_dir = Path(temp_paths.get("raw_videos_dir", "./tmp/raw_videos")).resolve()
    extracted_frames_dir = Path(temp_paths.get("extracted_frames_dir", "./tmp/extracted_frames")).resolve()
    
    # 1. Create temp directories
    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    extracted_frames_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Downloader settings
    source_type = downloader_cfg.get("source_type", "local")
    source_path = downloader_cfg.get("source_path")
    video_extensions = downloader_cfg.get("extensions", [])
    
    aws_creds = None
    if source_type.lower() == "s3":
        s3_cfg = downloader_cfg.get("s3_config", {})
        if s3_cfg.get("aws_access_key_id") and s3_cfg.get("aws_secret_access_key"):
            aws_creds = {
                "aws_access_key_id": s3_cfg.get("aws_access_key_id"),
                "aws_secret_access_key": s3_cfg.get("aws_secret_access_key"),
                "region_name": s3_cfg.get("region_name", "us-east-1")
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
    interval_type = extractor_cfg.get("interval_type", "frame")
    interval_value = extractor_cfg.get("interval_value", 30)
    output_format = extractor_cfg.get("output_format", ".jpg")
    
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

def run_package_stage(config: Dict[str, Any]):
    """Stage 2: Takes annotated images and labels, splits them, and packages into final YOLO dataset folder."""
    ds_info = config.get("dataset_info", {})
    packaging_cfg = config.get("packaging", {})
    paths_cfg = config.get("paths", {})
    
    project_name = ds_info.get("project_name", "my_project")
    version = ds_info.get("version", "v1")
    task_type = ds_info.get("task_type", "hbb")
    
    annotated_images_dir = Path(packaging_cfg.get("annotated_images_dir", "./tmp/extracted_frames")).resolve()
    annotated_labels_dir = Path(packaging_cfg.get("annotated_labels_dir", "./tmp/extracted_frames")).resolve()
    train_ratio = packaging_cfg.get("train_ratio", 0.8)
    classes = packaging_cfg.get("classes", {})
    
    base_dir = Path(paths_cfg.get("dataset_base_dir", ".")).resolve()
    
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
    
    # 5. Generate final dataset.yaml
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
    parser.add_argument("--config", "-c", default="dataset/pipeline_config.yaml",
                        help="Path to pipeline config YAML (default: dataset/pipeline_config.yaml)")
    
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
