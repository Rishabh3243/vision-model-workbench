import os
import sys
import shutil
import argparse
import datetime
from pathlib import Path

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.naming_utils import generate_name

def train_yolo(
    dataset_path: str,
    project_name: str,
    version: str,
    task_type: str,
    base_model: str,
    epochs: int,
    batch_size: int,
    imgsz: int,
    device: str,
    outdir: str
):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' library is not installed. Please run: pip install ultralytics")
        sys.exit(1)

    # 1. Locate the dataset.yaml file
    dataset_root = Path(dataset_path).resolve()
    yaml_path = dataset_root
    if dataset_root.is_dir():
        yaml_path = dataset_root / "dataset.yaml"
        if not yaml_path.exists():
            # Check if any .yaml is in the directory
            yaml_files = list(dataset_root.glob("*.yaml"))
            if yaml_files:
                yaml_path = yaml_files[0]
            else:
                print(f"[ERROR] Could not find dataset.yaml in '{dataset_root}'")
                sys.exit(1)
    
    if not yaml_path.exists():
        print(f"[ERROR] YAML file '{yaml_path}' does not exist.")
        sys.exit(1)

    print(f"[INFO] Using dataset YAML: {yaml_path}")

    # 2. Determine target directories using naming convention
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    run_name = generate_name(project_name, version, task_type, date_str)
    
    project_dir = workspace_root / "runs"
    
    print(f"[INFO] Initializing training for task '{task_type}'...")
    print(f"[INFO] Model run output directory name: {run_name}")
    
    # 3. Load YOLO model
    # Note: Ultralytics task mapping: hbb -> detect (standard), obb -> obb, segmentation -> segment
    yolo_task = "detect"
    if task_type.lower() == "obb":
        yolo_task = "obb"
    elif task_type.lower() in ["segmentation", "segment"]:
        yolo_task = "segment"
        
    print(f"[INFO] Loading base model '{base_model}' for task '{yolo_task}'...")
    model = YOLO(base_model, task=yolo_task)
    
    # 4. Start training
    # We set 'project' to runs/ and 'name' to the naming convention
    print(f"[INFO] Starting training for {epochs} epochs...")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True
    )
    
    # 5. Locate and copy the best weights
    best_weights_src = project_dir / run_name / "weights" / "best.pt"
    if best_weights_src.exists():
        dest_dir = Path(outdir).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weight with naming convention
        best_weights_dst = dest_dir / f"{run_name}.pt"
        shutil.copy(best_weights_src, best_weights_dst)
        
        print("\n" + "="*60)
        print("[SUCCESS] Training completed successfully!")
        print(f"Training run saved to: {project_dir / run_name}")
        print(f"Best model weights saved and renamed to: {best_weights_dst}")
        print("="*60 + "\n")
    else:
        print(f"[WARNING] Training finished, but best weights file could not be found at {best_weights_src}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Training Script with Naming Convention")
    
    # Required arguments for naming convention
    parser.add_argument("--project-name", "-p", required=True, help="Name of your project")
    parser.add_argument("--version", "-v", default="v1", help="Dataset/model version (e.g. v1)")
    parser.add_argument("--task-type", "-t", choices=["hbb", "obb", "segmentation"], required=True, 
                        help="YOLO task type (hbb=detect, obb=obb, segmentation=segment)")
    
    # Path arguments
    parser.add_argument("--dataset", "-d", required=True, help="Path to dataset directory or dataset.yaml")
    parser.add_argument("--outdir", "-o", default="weights", help="Directory where renamed best weights will be copied")
    
    # Training hyperparameters
    parser.add_argument("--model", "-m", default="yolov8n.pt", help="Base model weight file (e.g. yolov8n.pt, yolov11n.pt)")
    parser.add_argument("--epochs", "-e", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch", "-b", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--device", default="", help="Device to run on (e.g., cpu, 0, 1)")
    
    args = parser.parse_args()
    
    train_yolo(
        dataset_path=args.dataset,
        project_name=args.project_name,
        version=args.version,
        task_type=args.task_type,
        base_model=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        outdir=args.outdir
    )
