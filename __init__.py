import logging
import os
import sys


logger = logging.getLogger("FL_BerniniR")
logger.setLevel(logging.INFO)

WEB_DIRECTORY = "./web"

current_dir = os.path.dirname(os.path.abspath(__file__))
vendor_dir = os.path.join(current_dir, "vendor", "Bernini")
if vendor_dir not in sys.path:
    sys.path.insert(0, vendor_dir)

try:
    from .modules.model_paths import register_model_folder

    register_model_folder()
except Exception as e:
    logger.warning("Could not register BerniniR model folder: %s", e)

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    print("FL Bernini-R Custom Nodes Loaded - Version 0.1.0")
except Exception as e:
    logger.error("Failed to load FL Bernini-R nodes: %s", e)
    import traceback

    traceback.print_exc()
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
