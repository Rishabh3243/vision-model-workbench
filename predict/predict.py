import os
import sys
import argparse
from pathlib import Path

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

def run_prediction(
    model_path: str,
    source: str,
    conf: float,
    device: str,
    save: bool,
    save_txt: bool
):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' library is not installed. Please run: pip install ultralytics")
        sys.exit(1)

    model_file = Path(model_path).resolve()
    if not model_file.exists():
        print(f"[ERROR] Model file '{model_file}' does not exist.")
        sys.exit(1)

    # 1. Load YOLO model
    print(f"[INFO] Loading trained YOLO model from {model_file}...")
    model = YOLO(str(model_file))

    # 2. Setup run folder named after model file name
    # This maintains the naming convention in the prediction runs!
    run_name = model_file.stem
    project_dir = workspace_root / "runs" / "predict"
    
    print(f"[INFO] Running inference on source: {source}")
    print(f"[INFO] Output folder: {project_dir / run_name}")

    # 3. Perform prediction
    results = model.predict(
        source=source,
        conf=conf,
        device=device,
        save=save,
        save_txt=save_txt,
        project=str(project_dir),
        name=run_name,
        exist_ok=True
    )

    print("\n" + "="*60)
    print("[SUCCESS] Prediction complete!")
    print(f"Results saved to: {project_dir / run_name}")
    print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Prediction/Inference Script")
    
    # Required arguments
    parser.add_argument("--model", "-m", required=True, help="Path to the trained YOLO weights (.pt file)")
    parser.add_argument("--source", "-s", required=True, help="Path to image, video, directory, or camera source")
    
    # Inference parameters
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--device", default="", help="Device to run on (e.g., cpu, 0, 1)")
    parser.add_argument("--no-save", action="store_false", dest="save", help="Do not save annotated images/videos")
    parser.add_argument("--save-txt", action="store_true", help="Save predictions as txt files")
    
    args = parser.parse_args()
    
    run_prediction(
        model_path=args.model,
        source=args.source,
        conf=args.conf,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt
    )
