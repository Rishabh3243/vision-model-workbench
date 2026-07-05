import os
import sys
import argparse
import random
import shutil
import datetime
import yaml
from pathlib import Path
from typing import List, Tuple

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.config_manager import ConfigManager
from utils.naming_utils import generate_name
from dataset.manage_dataset import validate_dataset

def main():
    parser = argparse.ArgumentParser(description="Stage 2: Post-Annotation Split & Package (YOLO format)")
    parser.add_argument("--config", "-c", default=None, help="Path to config.json file (default: dataset/config.json)")
    args = parser.parse_args()
    
    # Load settings
    config = ConfigManager(args.config)
    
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
    print(" STAGE 2: POST-ANNOTATION PACKAGING (PACKAGE DATA)")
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
    main()
