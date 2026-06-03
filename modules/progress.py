import logging
import time

from comfy.utils import ProgressBar


logger = logging.getLogger("FL_BerniniR")


class BerniniProgress:
    def __init__(self, node_id=None, total=10):
        self.node_id = str(node_id) if node_id is not None else None
        self.total = max(1, int(total))
        self.value = 0
        self.pbar = ProgressBar(self.total)
        self.logs = []
        self.started = time.monotonic()
        self._last_event_at = 0.0

    def step(self, stage, message, extra=None):
        self.value = min(self.total, self.value + 1)
        self.pbar.update_absolute(self.value, self.total)
        self.emit(stage, message, value=self.value, extra=extra, force=True)

    def emit(self, stage, message, value=None, extra=None, force=False):
        elapsed = time.monotonic() - self.started
        if value is None:
            value = self.value
        self.logs.append({"stage": stage, "message": message, "elapsed": round(elapsed, 1)})
        self.logs = self.logs[-10:]
        now = time.monotonic()
        if not force and now - self._last_event_at < 0.25:
            return
        self._last_event_at = now
        payload = {
            "node": self.node_id,
            "status": "running",
            "stage": stage,
            "message": message,
            "value": int(value),
            "max": self.total,
            "elapsed": round(elapsed, 1),
            "logs": self.logs,
        }
        if extra:
            payload.update(extra)
        self._send(payload)

    def finish(self, stage="Done", message="Completed."):
        self.value = self.total
        self.pbar.update_absolute(self.total, self.total)
        self.emit(stage, message, value=self.total, extra={"status": "done"}, force=True)

    def _send(self, payload):
        if self.node_id is None:
            return
        try:
            from server import PromptServer

            PromptServer.instance.send_sync("fl_bernini_progress", payload)
        except Exception as e:
            logger.debug("Bernini progress send failed: %s", e)
