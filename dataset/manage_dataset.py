import os
import sys
import shutil
import argparse
import yaml
from pathlib import Path
import datetime
from typing import List, Set, Optional

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.naming_utils import generate_name, parse_name

def init_dataset(project_name: str, version: str, task_type: str, output_dir: str) -> Path:
    """
    Creates a template folder structure for the specified YOLO task.
    """
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    folder_name = generate_name(project_name, version, task_type, date_str)
    base_path = Path(output_dir) / folder_name
    
    # Define YOLO folder structure
    subdirs = [
        base_path / "images" / "train",
        base_path / "images" / "val",
        base_path / "labels" / "train",
        base_path / "labels" / "val"
    ]
    
    for subdir in subdirs:
        subdir.mkdir(parents=True, exist_ok=True)
        # Create a placeholder dummy file in each subdirectory
        (subdir / ".gitkeep").touch()
        
    # Generate template dataset.yaml
    yaml_content = {
        "path": str(base_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "class_0",
            1: "class_1"
        }
    }
    
    yaml_file = base_path / "dataset.yaml"
    with open(yaml_file, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
        
    print(f"[SUCCESS] Initialized template YOLO dataset at: {base_path}")
    print(f"Standard structure created. Edit '{yaml_file.name}' to define your classes.")
    return base_path

def validate_dataset(dataset_path: str) -> bool:
    """
    Validates a dataset folder to ensure correct structure, YAML format, and matching images/labels.
    """
    base_path = Path(dataset_path)
    if not base_path.exists():
        print(f"[ERROR] Dataset path '{base_path}' does not exist.")
        return False
        
    # 1. Parse name format to check if folder follows conventions
    parsed = parse_name(base_path.name)
    if parsed:
        print(f"[INFO] Folder matches convention:")
        print(f"  Project: {parsed['project_name']}")
        print(f"  Version: {parsed['version']}")
        print(f"  Task Type: {parsed['task_type']}")
        print(f"  Date: {parsed['date']}")
    else:
        print(f"[WARNING] Folder name '{base_path.name}' does not match standard naming convention: __<project_name>__version(<version>)__<task_type>___<date>__")
        
    # 2. Check for dataset.yaml
    yaml_file = base_path / "dataset.yaml"
    if not yaml_file.exists():
        print(f"[ERROR] Missing 'dataset.yaml' in root of dataset.")
        return False
        
    try:
        with open(yaml_file, "r") as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"[ERROR] Failed to parse 'dataset.yaml': {e}")
        return False
        
    # 3. Check for subdirectories
    required_dirs = [
        base_path / "images" / "train",
        base_path / "images" / "val",
        base_path / "labels" / "train",
        base_path / "labels" / "val"
    ]
    
    missing_dirs = []
    for d in required_dirs:
        if not d.is_dir():
            missing_dirs.append(d)
            
    if missing_dirs:
        print(f"[ERROR] Missing required directories:")
        for md in missing_dirs:
            print(f"  - {md.relative_to(base_path)}")
        return False
        
    # Helper to check matching image/label pairs
    def check_splits(split: str) -> bool:
        img_dir = base_path / "images" / split
        lbl_dir = base_path / "labels" / split
        
        # Extensions for images/labels
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        
        images = {f.stem for f in img_dir.iterdir() if f.suffix.lower() in img_exts}
        labels = {f.stem for f in lbl_dir.iterdir() if f.suffix.lower() == ".txt"}
        
        # Filter placeholders
        images.discard(".gitkeep")
        labels.discard(".gitkeep")
        
        valid = True
        # Images without labels (optional warnings depending on standard, but usually bad in YOLO training)
        img_no_lbl = images - labels
        if img_no_lbl:
            print(f"[WARNING] Split '{split}': Found {len(img_no_lbl)} images with no corresponding label .txt file.")
            if len(img_no_lbl) <= 5:
                print(f"  Missing labels for: {list(img_no_lbl)}")
                
        # Labels without images (definitely an error in training)
        lbl_no_img = labels - images
        if lbl_no_img:
            print(f"[ERROR] Split '{split}': Found {len(lbl_no_img)} label files with no corresponding image.")
            if len(lbl_no_img) <= 5:
                print(f"  Missing images for: {list(lbl_no_img)}")
            valid = False
            
        print(f"[INFO] Split '{split}': Found {len(images)} images and {len(labels)} label files.")
        return valid

    valid_train = check_splits("train")
    valid_val = check_splits("val")
    
    if valid_train and valid_val:
        print(f"[SUCCESS] Dataset '{base_path.name}' is valid.")
        return True
    else:
        print(f"[ERROR] Dataset validation failed.")
        return False

def export_dataset(dataset_path: str, output_dir: str) -> Optional[Path]:
    """
    Validates and packages a dataset folder into a ZIP archive following the naming convention.
    """
    base_path = Path(dataset_path).resolve()
    if not base_path.exists():
        print(f"[ERROR] Source dataset path '{base_path}' does not exist.")
        return None
        
    # Check naming convention
    parsed = parse_name(base_path.name)
    if not parsed:
        print(f"[ERROR] Cannot export directory '{base_path.name}' because it does not match the naming convention.")
        print(f"Please rename the directory to match the convention or use 'init' to create a new one.")
        return None
        
    print(f"[INFO] Validating dataset before export...")
    if not validate_dataset(str(base_path)):
        print(f"[WARNING] Exporting anyway, but note that dataset has validation issues.")
        
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    zip_filename = out_path / base_path.name
    
    print(f"[INFO] Packaging dataset into {zip_filename}.zip ...")
    archive_path = shutil.make_archive(
        base_name=str(zip_filename),
        format="zip",
        root_dir=base_path.parent,
        base_dir=base_path.name
    )
    print(f"[SUCCESS] Exported dataset zip to: {archive_path}")
    return Path(archive_path)

def import_dataset(zip_path: str, extract_dir: str) -> Optional[Path]:
    """
    Imports and extracts a zipped dataset, validating its name and contents.
    """
    archive = Path(zip_path).resolve()
    if not archive.exists() or archive.suffix.lower() != ".zip":
        print(f"[ERROR] Invalid ZIP file: {zip_path}")
        return None
        
    folder_name = archive.stem
    parsed = parse_name(folder_name)
    if not parsed:
        print(f"[WARNING] Zip file name '{folder_name}' does not match standard naming convention.")
        
    target_dir = Path(extract_dir) / folder_name
    if target_dir.exists():
        print(f"[WARNING] Extraction directory '{target_dir}' already exists. Overwriting...")
        shutil.rmtree(target_dir)
        
    print(f"[INFO] Extracting {archive.name} to {target_dir}...")
    shutil.unpack_archive(str(archive), extract_dir)
    
    # Check if we need to adjust YAML path in the imported dataset
    yaml_file = target_dir / "dataset.yaml"
    if yaml_file.exists():
        try:
            with open(yaml_file, "r") as f:
                config = yaml.safe_load(f)
            # Update path to current absolute path
            config["path"] = str(target_dir.resolve())
            with open(yaml_file, "w") as f:
                yaml.dump(config, f, default_flow_style=False)
            print(f"[INFO] Updated path in 'dataset.yaml' to '{target_dir.resolve()}'")
        except Exception as e:
            print(f"[WARNING] Failed to update 'dataset.yaml' path during import: {e}")
            
    print(f"[INFO] Validating imported dataset...")
    validate_dataset(str(target_dir))
    
    print(f"[SUCCESS] Imported dataset to: {target_dir}")
    return target_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Dataset Management Helper")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Subcommand: init
    parser_init = subparsers.add_parser("init", help="Initialize a template dataset folder")
    parser_init.add_argument("--project", "-p", required=True, help="Project name")
    parser_init.add_argument("--version", "-v", required=True, help="Dataset version (e.g. v1)")
    parser_init.add_argument("--task", "-t", choices=["hbb", "obb", "segmentation"], required=True, help="YOLO task type")
    parser_init.add_argument("--outdir", "-o", default=".", help="Directory where template will be created")
    
    # Subcommand: validate
    parser_val = subparsers.add_parser("validate", help="Validate a dataset structure")
    parser_val.add_argument("--path", "-p", required=True, help="Path to the dataset directory")
    
    # Subcommand: export
    parser_exp = subparsers.add_parser("export", help="Zip dataset according to naming convention")
    parser_exp.add_argument("--path", "-p", required=True, help="Path to the dataset directory to export")
    parser_exp.add_argument("--outdir", "-o", default=".", help="Directory to save the zipped package")
    
    # Subcommand: import
    parser_imp = subparsers.add_parser("import", help="Import/extract a dataset zip package")
    parser_imp.add_argument("--zip", "-z", required=True, help="Path to the dataset zip package")
    parser_imp.add_argument("--outdir", "-o", default=".", help="Directory to extract the dataset")
    
    args = parser.parse_args()
    
    if args.command == "init":
        init_dataset(args.project, args.version, args.task, args.outdir)
    elif args.command == "validate":
        validate_dataset(args.path)
    elif args.command == "export":
        export_dataset(args.path, args.outdir)
    elif args.command == "import":
        import_dataset(args.zip, args.outdir)
    else:
        parser.print_help()
