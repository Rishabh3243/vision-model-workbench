import os
import sys
import shutil
import argparse
from pathlib import Path

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

def export_model(
    model_path: str,
    export_format: str,
    outdir: str,
    imgsz: tuple,
    half: bool,
    dynamic: bool,
    simplify: bool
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
    print(f"[INFO] Loading YOLO model from {model_file}...")
    model = YOLO(str(model_file))

    # 2. Perform export
    # By default, ultralytics saves the exported model in the same folder as model_file,
    # keeping the exact stem name (which contains the naming convention) and matching suffix.
    print(f"[INFO] Exporting model to format '{export_format}'...")
    
    # We pass imgsz as list/tuple
    exported_path_str = model.export(
        format=export_format,
        imgsz=imgsz,
        half=half,
        dynamic=dynamic,
        simplify=simplify
    )
    
    if not exported_path_str:
        print("[ERROR] Export did not return a path. It may have failed.")
        sys.exit(1)
        
    exported_path = Path(exported_path_str)
    print(f"[INFO] Model successfully exported to: {exported_path}")
    
    # 3. If outdir is specified and different from the default export location, move it
    dest_dir = Path(outdir).resolve()
    if dest_dir != exported_path.parent:
        dest_dir.mkdir(parents=True, exist_ok=True)
        final_dest = dest_dir / exported_path.name
        
        # Remove if it exists
        if final_dest.exists():
            if final_dest.is_dir():
                shutil.rmtree(final_dest)
            else:
                final_dest.unlink()
                
        # Move file or folder (some formats like OpenVINO or Engine export directories)
        print(f"[INFO] Moving exported model to output directory: {final_dest}")
        shutil.move(str(exported_path), str(final_dest))
        exported_path = final_dest

    print("\n" + "="*60)
    print("[SUCCESS] Export complete!")
    print(f"Exported model path: {exported_path}")
    print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Export Script with Naming Convention Preservation")
    
    # Required arguments
    parser.add_argument("--model", "-m", required=True, help="Path to trained PyTorch model (.pt)")
    parser.add_argument("--format", "-f", default="onnx", 
                        choices=["onnx", "openvino", "engine", "coreml", "tflite", "pb", "torchscript"],
                        help="Export format (default: onnx)")
    
    # Path/hyperparameters
    parser.add_argument("--outdir", "-o", default="", help="Optional directory to save the exported model")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[640, 640], help="Image size (width height)")
    parser.add_argument("--half", action="store_true", help="FP16 quantization")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic batch/axes for ONNX")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX model")
    
    args = parser.parse_args()
    
    # Clean up output directory path
    out_dir = args.outdir if args.outdir else str(Path(args.model).parent)
    
    # Normalize imgsz tuple/list format
    imgsz_val = args.imgsz
    if len(imgsz_val) == 1:
        imgsz_val = (imgsz_val[0], imgsz_val[0])
    else:
        imgsz_val = tuple(imgsz_val)

    export_model(
        model_path=args.model,
        export_format=args.format,
        outdir=out_dir,
        imgsz=imgsz_val,
        half=args.half,
        dynamic=args.dynamic,
        simplify=args.simplify
    )
