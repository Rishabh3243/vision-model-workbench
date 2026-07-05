import os
import sys
from pathlib import Path
from typing import List

def print_progress_bar(iteration: int, total: int, prefix: str = "", suffix: str = "", length: int = 30):
    """Prints a text progress bar to the console."""
    if total <= 0:
        return
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = "█" * filled_length + "-" * (length - filled_length)
    sys.stdout.write(f"\r{prefix} |{bar}| {percent}% {suffix}")
    sys.stdout.flush()
    if iteration == total:
        sys.stdout.write("\n")

def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    interval_type: str,
    interval_value: float,
    output_format: str = ".jpg",
    chunk_enabled: bool = False,
    frames_per_chunk: int = 500,
    global_counter: List[int] = None
) -> int:
    """Extracts frames from a single video file based on the specified interval."""
    try:
        import cv2
    except ImportError:
        print("[ERROR] 'opencv-python' (cv2) is required for frame extraction. Please install it using: pip install opencv-python")
        sys.exit(1)
        
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARNING] Could not open video file: {video_path}")
        return 0
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = video_path.name
    video_stem = video_path.stem
    
    if fps <= 0:
        print(f"[WARNING] Invalid FPS ({fps}) for video: {video_path}. Defaulting to 30.0")
        fps = 30.0
        
    # Calculate frame step
    if interval_type == "time":
        frame_step = max(1, int(fps * interval_value))
    else:
        frame_step = max(1, int(interval_value))
        
    extracted_count = 0
    frame_idx = 0
    
    # Clean output format
    fmt = output_format.lower()
    if not fmt.startswith("."):
        fmt = f".{fmt}"
        
    # Pre-draw progress bar
    print_progress_bar(0, total_frames, prefix=f"Extracting {video_name}", suffix=f"(0/{total_frames})")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % frame_step == 0:
            frame_name = f"{video_stem}_frame_{frame_idx:06d}{fmt}"
            
            # Resolve destination with chunking if enabled
            if chunk_enabled and global_counter is not None:
                chunk_idx = global_counter[0] // frames_per_chunk
                current_chunk_dir = output_dir / f"chunk_{chunk_idx}"
                current_chunk_dir.mkdir(parents=True, exist_ok=True)
                out_file = current_chunk_dir / frame_name
            else:
                out_file = output_dir / frame_name
                
            cv2.imwrite(str(out_file), frame)
            extracted_count += 1
            if global_counter is not None:
                global_counter[0] += 1
                
        # Limit print calls to improve performance
        if frame_idx % 10 == 0 or frame_idx == total_frames - 1:
            print_progress_bar(frame_idx + 1, total_frames, prefix=f"Extracting {video_name}", suffix=f"({frame_idx + 1}/{total_frames})")
            
        frame_idx += 1
        
    # Ensure final progress bar completes at 100%
    print_progress_bar(total_frames, total_frames, prefix=f"Extracting {video_name}", suffix=f"Done extracting ({total_frames}/{total_frames})")
    cap.release()
    return extracted_count

def run_frame_extractor(
    video_dir: str,
    output_dir: str,
    interval_type: str,
    interval_value: float,
    output_format: str = ".jpg",
    chunk_enabled: bool = False,
    frames_per_chunk: int = 500
) -> int:
    """Processes all video files in a folder and extracts frames from them."""
    src_dir = Path(video_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    if not src_dir.exists():
        raise FileNotFoundError(f"Video source directory '{src_dir}' does not exist.")
        
    video_extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}
    video_files = [f for f in src_dir.iterdir() if f.is_file() and f.suffix.lower() in video_extensions]
    
    if not video_files:
        print(f"[WARNING] No video files found in '{src_dir}'.")
        return 0
        
    print(f"[INFO] Found {len(video_files)} video files in '{src_dir}' for frame extraction.")
    print(f"[INFO] Extraction settings: Every {interval_value} {interval_type}(s).")
    if chunk_enabled:
        print(f"[INFO] Chunking enabled: Maximum {frames_per_chunk} frames per chunk folder.")
        
    total_extracted = 0
    global_counter = [0] # List reference to pass mutable counter
    
    for idx, video_file in enumerate(video_files):
        print(f"\n[INFO] Video {idx + 1}/{len(video_files)}:")
        count = extract_frames_from_video(
            video_path=video_file,
            output_dir=dst_dir,
            interval_type=interval_type,
            interval_value=interval_value,
            output_format=output_format,
            chunk_enabled=chunk_enabled,
            frames_per_chunk=frames_per_chunk,
            global_counter=global_counter
        )
        total_extracted += count
        
    print(f"\n[SUCCESS] Finished extracting {total_extracted} total frames into '{dst_dir}'.")
    return total_extracted

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract frames from videos at a given frame or time interval.")
    parser.add_argument("--video-dir", "-v", required=True, help="Directory containing video files")
    parser.add_argument("--output-dir", "-o", required=True, help="Directory to save extracted frames")
    parser.add_argument("--interval-type", "-t", choices=["frame", "time"], default="frame", help="Interval type: frame or time (seconds)")
    parser.add_argument("--interval-value", "-val", type=float, default=30.0, help="Interval value (e.g. 30 frames, or 1.5 seconds)")
    parser.add_argument("--format", "-f", default=".jpg", help="Output frame format (e.g. .jpg, .png)")
    parser.add_argument("--chunk", action="store_true", help="Enable frame chunking")
    parser.add_argument("--chunk-size", type=int, default=500, help="Number of frames per chunk folder")
    
    args = parser.parse_args()
    
    try:
        run_frame_extractor(
            video_dir=args.video_dir,
            output_dir=args.output_dir,
            interval_type=args.interval_type,
            interval_value=args.interval_value,
            output_format=args.format,
            chunk_enabled=args.chunk,
            frames_per_chunk=args.chunk_size
        )
    except Exception as e:
        print(f"[ERROR] Frame extractor failed: {e}")
        sys.exit(1)
