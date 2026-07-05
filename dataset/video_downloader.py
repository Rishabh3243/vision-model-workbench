import os
import sys
import shutil
from pathlib import Path
from urllib.parse import urlparse
from typing import List, Dict, Any

# Video extensions to search for
DEFAULT_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}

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

class ProgressPercentage(object):
    """Callback class to display download progress in real-time."""
    def __init__(self, filename: str, size: int):
        self._filename = filename
        self._size = size
        self._seen_so_far = 0
        
    def __call__(self, bytes_amount):
        self._seen_so_far += bytes_amount
        percentage = (self._seen_so_far / self._size) * 100 if self._size > 0 else 0.0
        filled = int(30 * self._seen_so_far // self._size) if self._size > 0 else 0
        bar = "█" * filled + "-" * (30 - filled)
        sys.stdout.write(f"\rDownloading {self._filename} |{bar}| {percentage:.1f}%")
        sys.stdout.flush()

def get_video_files_local(source_path: Path, extensions: set) -> List[Path]:
    """Recursively search for video files in a local directory."""
    video_files = []
    for path in source_path.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            video_files.append(path)
    return video_files

def download_local(source_dir: str, dest_dir: str, extensions: set) -> List[Path]:
    """Copies all videos from local source_dir and its subdirectories to dest_dir (flattened)."""
    src_path = Path(source_dir).resolve()
    dst_path = Path(dest_dir).resolve()
    dst_path.mkdir(parents=True, exist_ok=True)
    
    if not src_path.exists():
        raise FileNotFoundError(f"Local source directory '{src_path}' does not exist.")
        
    print(f"[INFO] Scanning local directory: {src_path}")
    videos = get_video_files_local(src_path, extensions)
    print(f"[INFO] Found {len(videos)} video files.")
    
    copied_files = []
    total_videos = len(videos)
    
    for idx, video in enumerate(videos):
        dst_file = dst_path / video.name
        if dst_file.exists():
            dst_file = dst_path / f"{video.stem}_{idx}{video.suffix}"
            
        print_progress_bar(idx, total_videos, prefix="Copying Videos", suffix=f"({idx}/{total_videos}) {video.name}")
        shutil.copy2(video, dst_file)
        copied_files.append(dst_file)
        
    if total_videos > 0:
        print_progress_bar(total_videos, total_videos, prefix="Copying Videos", suffix=f"Done copying {total_videos} videos.")
        
    return copied_files

def download_s3(bucket_name: str, prefix: str, dest_dir: str, extensions: set, aws_creds: Dict[str, Any] = None) -> List[Path]:
    """Downloads all videos from an S3 folder (prefix) to dest_dir (flattened)."""
    try:
        import boto3
    except ImportError:
        print("[ERROR] 'boto3' is required for S3 downloads. Please install it using: pip install boto3")
        sys.exit(1)
        
    dst_path = Path(dest_dir).resolve()
    dst_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize S3 client
    creds = aws_creds or {}
    s3_client = boto3.client("s3", **creds)
    
    print(f"[INFO] Scanning S3 Bucket: '{bucket_name}' with Prefix: '{prefix}'")
    paginator = s3_client.get_paginator("list_objects_v2")
    
    downloaded_files = []
    video_keys = []
    
    for page in paginator.paginate(Bucket=bucket_name, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            # Skip folders
            if key.endswith("/"):
                continue
            suffix = Path(key).suffix.lower()
            if suffix in extensions:
                video_keys.append((key, obj.get("Size", 0)))
                
    print(f"[INFO] Found {len(video_keys)} videos in S3 prefix.")
    total_videos = len(video_keys)
    
    for idx, (key, size) in enumerate(video_keys):
        original_name = Path(key).name
        dst_file = dst_path / original_name
        if dst_file.exists():
            dst_file = dst_path / f"{Path(key).stem}_{idx}{suffix}"
            
        print(f"[INFO] [{idx + 1}/{total_videos}] starting download...")
        callback = ProgressPercentage(original_name, size) if size > 0 else None
        
        s3_client.download_file(bucket_name, key, str(dst_file), Callback=callback)
        sys.stdout.write("\n") # Newline after progress bar completes
        downloaded_files.append(dst_file)
        
    return downloaded_files

def run_downloader(
    source_type: str,
    source_path: str,
    dest_dir: str,
    extensions: List[str] = None,
    aws_creds: Dict[str, Any] = None,
    s3_bucket: str = None,
    s3_prefix: str = None
) -> List[Path]:
    """Main entrypoint to run the downloader."""
    ext_set = set(extensions) if extensions else DEFAULT_VIDEO_EXTS
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in ext_set}
    
    if source_type.lower() == "local":
        return download_local(source_path, dest_dir, ext_set)
    elif source_type.lower() == "s3":
        if s3_bucket and s3_prefix is not None:
            bucket_name = s3_bucket
            prefix = s3_prefix.lstrip("/")
        else:
            parsed = urlparse(source_path)
            if parsed.scheme != "s3":
                raise ValueError(f"Invalid S3 URI: {source_path}. Expected format: s3://bucket-name/prefix/")
            bucket_name = parsed.netloc
            prefix = parsed.path.lstrip("/")
            
        return download_s3(bucket_name, prefix, dest_dir, ext_set, aws_creds)
    else:
        raise ValueError(f"Unknown source type: {source_type}. Supported types are 'local' or 's3'.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recursively download/gather video files into a flattened directory.")
    parser.add_argument("--source-type", "-t", choices=["local", "s3"], required=True, help="Source type: local directory or s3 bucket")
    parser.add_argument("--source", "-s", required=True, help="Source local folder path or S3 URI (s3://bucket/prefix/)")
    parser.add_argument("--dest", "-d", required=True, help="Destination folder where flattened videos will be stored")
    parser.add_argument("--exts", "-e", nargs="+", help="Video extensions to filter (default: mp4 avi mkv mov)")
    
    args = parser.parse_args()
    
    try:
        run_downloader(args.source_type, args.source, args.dest, args.exts)
        print("[SUCCESS] Video downloading and gathering complete.")
    except Exception as e:
        print(f"[ERROR] Downloader failed: {e}")
        sys.exit(1)
