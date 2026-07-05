import os
import sys
import argparse
import datetime
import random
import shutil
import yaml
from pathlib import Path
from typing import List, Tuple

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.config_manager import ConfigManager
from utils.naming_utils import generate_name
from dataset.video_downloader import run_downloader
from dataset.frame_extractor import run_frame_extractor
from dataset.manage_dataset import init_dataset, validate_dataset, export_dataset, import_dataset

def run_prepare_stage(config: ConfigManager):
    """Stage 1: Downloads raw videos and extracts frames to a temporary directory."""
    raw_videos_dir = Path(config.get("temp_paths.raw_videos_dir", "./tmp/raw_videos")).resolve()
    extracted_frames_dir = Path(config.get("temp_paths.extracted_frames_dir", "./tmp/extracted_frames")).resolve()
    
    # 1. Create temporary folders
    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    extracted_frames_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Extract downloader settings
    source_type = config.get("downloader.source_type", "local")
    source_path = config.get("downloader.source_path", "")
    video_extensions = config.get("downloader.extensions", [".mp4", ".avi", ".mkv", ".mov"])
    
    aws_creds = None
    if source_type.lower() == "s3":
        s3_cfg = config.get("downloader.s3_config", {})
        if s3_cfg.get("aws_access_key_id") and s3_cfg.get("aws_secret_access_key"):
            aws_creds = {
                "aws_access_key_id": s3_cfg.get("aws_access_key_id"),
                "aws_secret_access_key": s3_cfg.get("aws_secret_access_key"),
                "region_name": s3_cfg.get("region_name", "us-east-1")
            }
            
    print("\n" + "="*60)
    print(" STAGE 1: PRE-ANNOTATION PREPARATION")
    print("="*60)
    print(f"[INFO] 1. Gathering videos into: {raw_videos_dir}")
    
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
        print("[WARNING] No videos downloaded. Check configuration settings. Exiting stage.")
        return

    # 3. Frame Extraction settings
    interval_type = config.get("extractor.interval_type", "frame")
    interval_value = float(config.get("extractor.interval_value", 30.0))
    output_format = config.get("extractor.output_format", ".jpg")
    
    print(f"\n[INFO] 2. Extracting frames to: {extracted_frames_dir}")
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
        print("ACTION REQUIRED: Manually annotate the frames inside this folder before running 'package' stage.")
        print("="*60 + "\n")
    except Exception as e:
        print(f"[ERROR] Frame extractor failed: {e}")
        sys.exit(1)

def run_package_stage(config: ConfigManager):
    """Stage 2: Splits and packages annotated images/labels into a YOLO dataset."""
    project_name = config.get("dataset_info.project_name", "my_project")
    version = config.get("dataset_info.version", "v1")
    task_type = config.get("dataset_info.task_type", "hbb")
    
    annotated_images_dir = Path(config.get("packaging.annotated_images_dir", "./tmp/extracted_frames")).resolve()
    annotated_labels_dir = Path(config.get("packaging.annotated_labels_dir", "./tmp/extracted_frames")).resolve()
    train_ratio = float(config.get("packaging.train_ratio", 0.8))
    
    # Load class mapping (convert keys from JSON string to integers)
    classes_raw = config.get("packaging.classes", {})
    classes = {}
    for k, v in classes_raw.items():
        try:
            classes[int(k)] = v
        except ValueError:
            pass
    if not classes:
        classes = {0: "class_0"}
        
    base_dir = Path(config.get("paths.dataset_base_dir", ".")).resolve()
    
    print("\n" + "="*60)
    print(" STAGE 2: POST-ANNOTATION SPLITTING & PACKAGING")
    print("="*60)
    
    if not annotated_images_dir.exists():
        print(f"[ERROR] Annotated images directory '{annotated_images_dir}' does not exist.")
        sys.exit(1)
        
    # 1. Scan and pair images with labels
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in annotated_images_dir.iterdir() if f.is_file() and f.suffix.lower() in img_exts]
    
    if not images:
        print(f"[ERROR] No images found in '{annotated_images_dir}'. Please verify your files.")
        sys.exit(1)
        
    print(f"[INFO] Found {len(images)} images in input directory.")
    
    pairs: List[Tuple[Path, Path]] = []
    missing_labels_count = 0
    
    for img in images:
        lbl = annotated_labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            pairs.append((img, None))
            missing_labels_count += 1
            
    if missing_labels_count > 0:
        print(f"[WARNING] Found {missing_labels_count} images without corresponding label .txt files.")
        print(f"[INFO] Missing label files will be initialized as empty files (background images).")
        
    # 2. Shuffle and split data
    random.seed(42)
    random.shuffle(pairs)
    
    split_idx = int(len(pairs) * train_ratio)
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    
    print(f"[INFO] Split details:")
    print(f"  Total samples: {len(pairs)}")
    print(f"  Train split:   {len(train_pairs)} samples ({train_ratio*100:.1f}%)")
    print(f"  Val split:     {len(val_pairs)} samples ({(1-train_ratio)*100:.1f}%)")
    
    # 3. Create target naming convention directory
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    folder_name = generate_name(project_name, version, task_type, date_str)
    dataset_path = base_dir / folder_name
    
    print(f"[INFO] Creating YOLO dataset folder: {dataset_path}")
    
    for split_name in ["train", "val"]:
        (dataset_path / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dataset_path / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        
    # 4. Copy split files
    def copy_pairs(pairs_list: List[Tuple[Path, Path]], split_name: str):
        img_dest_dir = dataset_path / "images" / split_name
        lbl_dest_dir = dataset_path / "labels" / split_name
        
        for img, lbl in pairs_list:
            shutil.copy2(img, img_dest_dir / img.name)
            
            lbl_dest = lbl_dest_dir / f"{img.stem}.txt"
            if lbl and lbl.exists():
                shutil.copy2(lbl, lbl_dest)
            else:
                lbl_dest.touch()
                
    print("[INFO] Distributing images and label files to splits...")
    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")
    
    # 5. Generate final dataset.yaml configuration file
    yaml_content = {
        "path": str(dataset_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {int(k): str(v) for k, v in classes.items()}
    }
    
    yaml_file = dataset_path / "dataset.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
        
    print(f"[INFO] Generated dataset.yaml configuration file.")
    
    # 6. Validate the final packaged dataset
    print("\n[INFO] Running YOLO dataset validation checks...")
    validation_ok = validate_dataset(str(dataset_path))
    
    if validation_ok:
        print("\n" + "="*60)
        print("[SUCCESS] YOLO Dataset Packaged Successfully!")
        print(f"Target folder: {dataset_path}")
        print("="*60 + "\n")
    else:
        print("\n" + "="*60)
        print("[WARNING] Packaging complete, but validation failed.")
        print("Please check validation output above.")
        print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified YOLO Dataset Workbench CLI")
    parser.add_argument("--config", "-c", default=None, help="Path to config.json file (default: dataset/config.json)")
    
    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommand to run")
    
    # Subcommand: prepare (Stage 1)
    parser_prep = subparsers.add_parser("prepare", help="Download videos and extract raw frames (Stage 1)")
    
    # Subcommand: package (Stage 2)
    parser_pkg = subparsers.add_parser("package", help="Split and package annotated data into a YOLO dataset (Stage 2)")
    
    # Subcommand: init
    parser_init = subparsers.add_parser("init", help="Initialize an empty dataset directory structure")
    parser_init.add_argument("--project", "-p", required=True, help="Project name")
    parser_init.add_argument("--version", "-v", required=True, help="Version (e.g., v1)")
    parser_init.add_argument("--task", "-t", choices=["hbb", "obb", "segmentation"], required=True, help="YOLO task type")
    parser_init.add_argument("--outdir", "-o", default=".", help="Directory to create folder structure in")
    
    # Subcommand: validate
    parser_val = subparsers.add_parser("validate", help="Validate a dataset structure")
    parser_val.add_argument("--path", "-p", required=True, help="Path to the dataset directory")
    
    # Subcommand: export
    parser_exp = subparsers.add_parser("export", help="Archive dataset directory to ZIP file")
    parser_exp.add_argument("--path", "-p", required=True, help="Path to dataset directory")
    parser_exp.add_argument("--outdir", "-o", default=".", help="Directory to save the ZIP archive")
    
    # Subcommand: import
    parser_imp = subparsers.add_parser("import", help="Import and extract a dataset ZIP file")
    parser_imp.add_argument("--zip", "-z", required=True, help="Path to dataset ZIP file")
    parser_imp.add_argument("--outdir", "-o", default=".", help="Directory to extract files to")
    
    args = parser.parse_args()
    
    # Initialize configuration manager
    config = ConfigManager(args.config)
    
    if args.command == "prepare":
        run_prepare_stage(config)
    elif args.command == "package":
        run_package_stage(config)
    elif args.command == "init":
        init_dataset(args.project, args.version, args.task, args.outdir)
    elif args.command == "validate":
        validate_dataset(args.path)
    elif args.command == "export":
        export_dataset(args.path, args.outdir)
    elif args.command == "import":
        import_dataset(args.zip, args.outdir)
