from .environment_check import FL_BerniniR_EnvironmentCheck
from .generate import FL_BerniniR_Generate
from .model_loader import FL_BerniniR_Loader
from .unload import FL_BerniniR_Unload


NODE_CLASS_MAPPINGS = {
    "FL_BerniniR_EnvironmentCheck": FL_BerniniR_EnvironmentCheck,
    "FL_BerniniR_Loader": FL_BerniniR_Loader,
    "FL_BerniniR_Generate": FL_BerniniR_Generate,
    "FL_BerniniR_Unload": FL_BerniniR_Unload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FL_BerniniR_EnvironmentCheck": "FL Bernini-R Environment Check",
    "FL_BerniniR_Loader": "FL Bernini-R Loader",
    "FL_BerniniR_Generate": "FL Bernini-R Generate",
    "FL_BerniniR_Unload": "FL Bernini-R Unload",
}
