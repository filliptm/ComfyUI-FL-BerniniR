from ..modules.loader import environment_report
from ..modules.media_io import compact_json


class FL_BerniniR_EnvironmentCheck:
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)
    FUNCTION = "check"
    CATEGORY = "FL/BerniniR"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def check(self):
        report = environment_report()
        text = compact_json(report)
        return {"ui": {"text": [text]}, "result": (text,)}
