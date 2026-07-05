import json
from pathlib import Path
from typing import Any, Dict, Optional

class ConfigManager:
    def __init__(self, config_path: Optional[str] = None):
        """
        Initializes the configuration manager.
        
        Args:
            config_path: Path to the config file. If not provided, it searches for config.json
                         in the project root directory.
        """
        if config_path:
            self.config_path = Path(config_path).resolve()
        else:
            # Default to dataset/config.json: utils/../dataset/config.json
            self.config_path = Path(__file__).resolve().parent.parent / "dataset" / "config.json"
            
        self.config_data: Dict[str, Any] = {}
        self.load()

    def load(self):
        """Loads configuration data from config.json or falls back to defaults."""
        if not self.config_path.exists():
            print(f"[INFO] Config file '{self.config_path}' not found. Generating default config...")
            self.config_data = self.get_default_config()
            self.save()
            return
            
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.config_data = json.load(f)
        except Exception as e:
            print(f"[WARNING] Failed to parse config file '{self.config_path}': {e}. Using defaults.")
            self.config_data = self.get_default_config()

    def save(self):
        """Saves current configuration to file."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.config_data, f, indent=2)
        except Exception as e:
            print(f"[ERROR] Failed to save configuration to '{self.config_path}': {e}")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Retrieves a config value by key, supporting dotted paths (e.g. 'downloader.source_type').
        """
        parts = key.split(".")
        val = self.config_data
        for part in parts:
            if isinstance(val, dict) and part in val:
                val = val[part]
            else:
                return default
        return val

    def set(self, key: str, value: Any):
        """
        Sets a config value by key, supporting dotted paths.
        """
        parts = key.split(".")
        val = self.config_data
        for part in parts[:-1]:
            val = val.setdefault(part, {})
        val[parts[-1]] = value

    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """Provides default fallback settings."""
        return {
            "dataset_info": {
                "project_name": "traffic_analysis",
                "version": "v1",
                "task_type": "hbb"
            },
            "temp_paths": {
                "raw_videos_dir": "./tmp/raw_videos",
                "extracted_frames_dir": "./tmp/extracted_frames"
            },
            "downloader": {
                "type": "local",
                "local_config": {
                    "path": "./input_videos"
                },
                "s3_config": {
                    "path": "s3://my-bucket/nested/video/folder/",
                    "aws_access_key_id": "",
                    "aws_secret_access_key": "",
                    "endpoint_url": "https://s3.amazonaws.com"
                },
                "extensions": [".mp4", ".avi", ".mkv", ".mov"]
            },
            "extractor": {
                "interval_type": "frame",
                "interval_value": 30.0,
                "output_format": ".jpg",
                "chunking": {
                    "enabled": True,
                    "frames_per_chunk": 500
                }
            },
            "packaging": {
                "annotated_images_dir": "./tmp/extracted_frames",
                "annotated_labels_dir": "./tmp/extracted_frames",
                "train_ratio": 0.8,
                "classes": {
                    "0": "person",
                    "1": "car",
                    "2": "bicycle",
                    "3": "truck"
                }
            },
            "paths": {
                "dataset_base_dir": "."
            }
        }
