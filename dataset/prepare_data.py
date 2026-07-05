import os
import sys
import argparse
from pathlib import Path

# Add workspace root to sys.path
workspace_root = Path(__file__).resolve().parent.parent
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from utils.config_manager import ConfigManager
from dataset.video_downloader import run_downloader
from dataset.frame_extractor import run_frame_extractor

def main():
    parser = argparse.ArgumentParser(description="Stage 1: Pre-Annotation Data Preparation (Download & Extract)")
    parser.add_argument("--config", "-c", default=None, help="Path to config.json file (default: dataset/config.json)")
    args = parser.parse_args()
    
    # Load settings
    config = ConfigManager(args.config)
    
    raw_videos_dir = Path(config.get("temp_paths.raw_videos_dir", "./tmp/raw_videos")).resolve()
    extracted_frames_dir = Path(config.get("temp_paths.extracted_frames_dir", "./tmp/extracted_frames")).resolve()
    
    # 1. Create temporary folders
    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    extracted_frames_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Extract downloader settings
    downloader_type = config.get("downloader.type", "local")
    local_path = config.get("downloader.local_config.path", "")
    s3_bucket = config.get("downloader.s3_config.bucket", "")
    s3_prefix = config.get("downloader.s3_config.path", "")
    video_extensions = config.get("downloader.extensions", [".mp4", ".avi", ".mkv", ".mov"])
    
    # Select source print info based on type
    source_info = f"S3 Bucket: {s3_bucket}, Prefix: {s3_prefix}" if downloader_type.lower() == "s3" else local_path
    
    aws_creds = None
    if downloader_type.lower() == "s3":
        s3_cfg = config.get("downloader.s3_config", {})
        if s3_cfg.get("aws_access_key_id") and s3_cfg.get("aws_secret_access_key"):
            aws_creds = {
                "aws_access_key_id": s3_cfg.get("aws_access_key_id"),
                "aws_secret_access_key": s3_cfg.get("aws_secret_access_key")
            }
            if s3_cfg.get("endpoint_url"):
                aws_creds["endpoint_url"] = s3_cfg.get("endpoint_url")
            
    print("\n" + "="*60)
    print(" STAGE 1: PRE-ANNOTATION DATA PREPARATION (PREPARE DATA)")
    print("="*60)
    print(f"[INFO] Downloader Type: {downloader_type}")
    print(f"[INFO] Source Path:     {source_info}")
    print(f"[INFO] Raw Videos Dir:  {raw_videos_dir}")
    print(f"[INFO] Target Frames:   {extracted_frames_dir}")
    
    try:
        downloaded = run_downloader(
            source_type=downloader_type,
            source_path=local_path,
            dest_dir=str(raw_videos_dir),
            extensions=video_extensions,
            aws_creds=aws_creds,
            s3_bucket=s3_bucket,
            s3_prefix=s3_prefix
        )
        print(f"[SUCCESS] Download completed. Gathered {len(downloaded)} videos.")
    except Exception as e:
        print(f"[ERROR] Downloader failed: {e}")
        sys.exit(1)
        
    if not downloaded:
        print("[WARNING] No videos downloaded. Check configuration settings. Exiting.")
        return

    # 3. Frame Extraction settings
    interval_type = config.get("extractor.interval_type", "frame")
    interval_value = float(config.get("extractor.interval_value", 30.0))
    output_format = config.get("extractor.output_format", ".jpg")
    chunk_enabled = config.get("extractor.chunking.enabled", False)
    frames_per_chunk = int(config.get("extractor.chunking.frames_per_chunk", 500))
    
    print(f"\n[INFO] Extracting frames to: {extracted_frames_dir}")
    try:
        extracted_count = run_frame_extractor(
            video_dir=str(raw_videos_dir),
            output_dir=str(extracted_frames_dir),
            interval_type=interval_type,
            interval_value=interval_value,
            output_format=output_format,
            chunk_enabled=chunk_enabled,
            frames_per_chunk=frames_per_chunk
        )
        print("\n" + "="*60)
        print("[SUCCESS] Data preparation complete!")
        print(f"Extracted {extracted_count} frames into: {extracted_frames_dir}")
        print("ACTION REQUIRED: Manually annotate the frames inside this folder, then run package_data.py.")
        print("="*60 + "\n")
    except Exception as e:
        print(f"[ERROR] Frame extractor failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
