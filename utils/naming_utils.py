import datetime
import re
from typing import Dict, Optional

def generate_name(project_name: str, version: str, task_type: str, date_str: Optional[str] = None) -> str:
    """
    Generates a name according to the naming convention:
    __<project_name>__version(<version>)__<task_type>___<date>__
    
    Args:
        project_name: Name of the project (spaces will be replaced with underscores).
        version: Version string (e.g., 'v1', 'v2').
        task_type: Task type, typically 'hbb', 'obb', or 'segmentation'.
        date_str: Optional date string in YYYYMMDD or YYYY-MM-DD. Defaults to current date (YYYYMMDD).
        
    Returns:
        Formatted string matching the naming convention.
    """
    # Sanitize inputs
    project_clean = re.sub(r'[^a-zA-Z0-9_-]', '_', project_name)
    version_clean = re.sub(r'[^a-zA-Z0-9_.-]', '_', version)
    task_clean = task_type.lower().strip()
    
    if not date_str:
        date_str = datetime.datetime.now().strftime("%Y%m%d")
    else:
        date_str = re.sub(r'[^a-zA-Z0-9_-]', '_', date_str)
        
    return f"__{project_clean}__version({version_clean})__{task_clean}___{date_str}__"

def parse_name(name: str) -> Optional[Dict[str, str]]:
    """
    Parses a name matching the naming convention:
    __<project_name>__version(<version>)__<task_type>___<date>__
    
    Args:
        name: The string (directory name or filename) to parse.
        
    Returns:
        A dictionary containing 'project_name', 'version', 'task_type', and 'date' if matched,
        otherwise None.
    """
    # Regex to match the custom format
    pattern = r"^__([a-zA-Z0-9_-]+)__version\(([^)]+)\)__([a-zA-Z0-9_-]+)___([a-zA-Z0-9_-]+)__(?:\.[a-zA-Z0-9]+)?$"
    match = re.match(pattern, name)
    if not match:
        return None
    
    return {
        "project_name": match.group(1),
        "version": match.group(2),
        "task_type": match.group(3),
        "date": match.group(4)
    }
