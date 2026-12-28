from pathlib import Path
import importlib

__repo_name__ = "ComfyUI-GNM"
__version__ = "1.0.0"

current_dir = Path(__file__).parent
nodes_dir = current_dir / "py"

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
WEB_DIRECTORY = "./web"


def load_nodes():
    if not nodes_dir.exists():
        return
    for file in sorted(nodes_dir.glob("*.py")):
        if file.stem in ("__init__", "AILab_utils"):
            continue
        try:
            module = importlib.import_module(f".py.{file.stem}", package=__package__)
            if hasattr(module, "NODE_CLASS_MAPPINGS"):
                NODE_CLASS_MAPPINGS.update(module.NODE_CLASS_MAPPINGS)
            if hasattr(module, "NODE_DISPLAY_NAME_MAPPINGS"):
                NODE_DISPLAY_NAME_MAPPINGS.update(module.NODE_DISPLAY_NAME_MAPPINGS)
        except Exception as e:
            print(f"[{__repo_name__}] Error loading {file.stem}: {e}")


load_nodes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

print(f'\033[36m[{__repo_name__}]\033[0m v'
      f'\033[93m{__version__}\033[0m | '
      f'\033[37m{len(NODE_CLASS_MAPPINGS)} nodes\033[0m '
      f'\033[92mLoaded\033[0m')
