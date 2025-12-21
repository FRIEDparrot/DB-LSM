import os
import re
from pathlib import Path
import gmsh

def get_next_filename(save_base_dir: Path, base_name: str = "cell", ext: str = ".msh") -> Path:
    """
    Return a Path for the next available file named like "{base_name}_{n}{ext}".
    If directory doesn't exist it will be created.
    Example: if only "cell_1.msh" exists, returns ".../cell_2.msh".
    """
    save_base_dir = Path(save_base_dir)
    save_base_dir.mkdir(parents=True, exist_ok=True)

    # match e.g. cell_1.msh (case-insensitive ext)
    pat = re.compile(rf'^{re.escape(base_name)}_(\d+){re.escape(ext)}$', flags=re.IGNORECASE)

    max_idx = 0
    for fn in os.listdir(save_base_dir):
        m = pat.match(fn)
        if m:
            try:
                idx = int(m.group(1))
                if idx > max_idx:
                    max_idx = idx
            except ValueError:
                pass

    next_idx = max_idx + 1
    return f"{base_name}_{next_idx}{ext}"
