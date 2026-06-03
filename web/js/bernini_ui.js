import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const STYLES = `
  .flbernini-widget {
    background: #17181c;
    border: 1px solid #2a2d34;
    border-radius: 8px;
    color: #f4f4f5;
    display: flex;
    flex-direction: column;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    gap: 8px;
    min-height: 180px;
    padding: 10px;
  }
  .flbernini-head { display: flex; justify-content: space-between; gap: 8px; align-items: center; }
  .flbernini-title { font-size: 11px; font-weight: 700; }
  .flbernini-mode { background: #7c3aed; border-radius: 999px; color: white; font-size: 10px; font-weight: 700; padding: 4px 8px; }
  .flbernini-requires { color: #cbd5e1; font-size: 10px; line-height: 1.35; }
  .flbernini-bar { background: #27272a; border-radius: 999px; height: 9px; overflow: hidden; }
  .flbernini-fill { background: linear-gradient(90deg, #7c3aed, #06b6d4); height: 100%; width: 0%; transition: width 140ms linear; }
  .flbernini-message { color: #e5e7eb; font-size: 10px; min-height: 26px; line-height: 1.3; }
  .flbernini-logs { background: #101114; border: 1px solid #27272a; border-radius: 6px; color: #a1a1aa; font-size: 9px; max-height: 70px; overflow: hidden; padding: 6px; }
  .flbernini-log { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
`;

const REQUIREMENTS = {
  t2i: "Prompt only. Outputs one image.",
  i2i: "Requires image. Outputs one image.",
  t2v: "Prompt only. Outputs video.",
  v2v: "Requires video_path. Outputs video.",
  mv2v: "Requires video_path. Outputs video.",
  r2v: "Requires reference_images. Outputs video.",
  rv2v: "Requires video_path + reference_images. Outputs video.",
  ads2v: "Requires video_path. Outputs video.",
};

class BerniniWidget {
  constructor(container, node) {
    this.node = node;
    injectStyles();
    this.el = document.createElement("div");
    this.el.className = "flbernini-widget";
    this.el.innerHTML = `
      <div class="flbernini-head"><span class="flbernini-title">Bernini-R Modality</span><span class="flbernini-mode" data-role="mode">mode</span></div>
      <div class="flbernini-requires" data-role="requires"></div>
      <div class="flbernini-bar"><div class="flbernini-fill" data-role="fill"></div></div>
      <div class="flbernini-message" data-role="message">Run to see Bernini-R progress.</div>
      <div class="flbernini-logs" data-role="logs"></div>
    `;
    this.modeEl = this.el.querySelector('[data-role="mode"]');
    this.requiresEl = this.el.querySelector('[data-role="requires"]');
    this.fillEl = this.el.querySelector('[data-role="fill"]');
    this.messageEl = this.el.querySelector('[data-role="message"]');
    this.logsEl = this.el.querySelector('[data-role="logs"]');
    container.appendChild(this.el);
    this.updateMode();
  }

  updateMode() {
    const taskWidget = this.node.widgets?.find((w) => w.name === "task_type");
    const mode = taskWidget?.value || "t2i";
    this.modeEl.textContent = mode;
    this.requiresEl.textContent = REQUIREMENTS[mode] || "";
  }

  reset() {
    this.fillEl.style.width = "0%";
    this.messageEl.textContent = "Waiting for backend progress...";
    this.logsEl.textContent = "";
    this.updateMode();
  }

  update(detail) {
    const pct = Math.max(0, Math.min(100, (Number(detail.value || 0) / Math.max(1, Number(detail.max || 1))) * 100));
    this.fillEl.style.width = `${pct}%`;
    this.messageEl.textContent = `${detail.stage || "running"}: ${detail.message || ""}`;
    const logs = Array.isArray(detail.logs) ? detail.logs.slice(-5) : [];
    this.logsEl.innerHTML = "";
    for (const log of logs) {
      const row = document.createElement("div");
      row.className = "flbernini-log";
      row.textContent = `${Number(log.elapsed || 0).toFixed(1)}s ${log.stage}: ${log.message}`;
      this.logsEl.appendChild(row);
    }
  }
}

function injectStyles() {
  if (document.getElementById("flbernini-styles")) return;
  const style = document.createElement("style");
  style.id = "flbernini-styles";
  style.textContent = STYLES;
  document.head.appendChild(style);
}

const INSTANCES = new Map();

app.registerExtension({
  name: "ComfyUI.FL_BerniniR.UI",
  nodeCreated(node) {
    const comfyClass = (node.constructor && node.constructor.comfyClass) || "";
    if (comfyClass !== "FL_BerniniR_Generate") return;
    const container = document.createElement("div");
    container.style.width = "100%";
    const widget = node.addDOMWidget("bernini_ui", "flbernini-ui", container, {
      getMinHeight: () => 210,
      hideOnZoom: false,
      serialize: false,
    });
    const [oldW, oldH] = node.size;
    node.setSize([Math.max(oldW, 420), Math.max(oldH, 820)]);
    setTimeout(() => {
      const inst = new BerniniWidget(container, node);
      INSTANCES.set(node.id, inst);
      const task = node.widgets?.find((w) => w.name === "task_type");
      if (task) {
        const oldCallback = task.callback;
        task.callback = (...args) => {
          oldCallback?.apply(task, args);
          inst.updateMode();
        };
      }
    }, 50);
    widget.onRemove = () => INSTANCES.delete(node.id);
  },
});

api.addEventListener("executing", (event) => {
  const detail = event.detail;
  if (!detail?.node) return;
  const inst = INSTANCES.get(parseInt(detail.node, 10));
  if (inst) inst.reset();
});

api.addEventListener("fl_bernini_progress", (event) => {
  const detail = event.detail;
  if (!detail || detail.node == null) return;
  const inst = INSTANCES.get(parseInt(detail.node, 10));
  if (inst) inst.update(detail);
});
