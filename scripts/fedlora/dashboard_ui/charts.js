"use strict";

const chartColors = ["#a5c6ff", "#c4a9ff", "#78e1b7", "#f3c385", "#f6a4b9"];
const chartNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 4 });
const chartShort = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });

function elapsedLabel(seconds) {
  const time = Math.max(0, Math.round(seconds));
  if (time < 60) return `${time}s`;
  return `${Math.floor(time / 60)}:${String(time % 60).padStart(2, "0")}`;
}

class TrainingChart {
  constructor(canvas, empty, legend, readout) {
    Object.assign(this, { canvas, empty, legend, readout, series: [], cursor: null });
    this.draw = this.draw.bind(this);
    new ResizeObserver(this.draw).observe(canvas);
    canvas.addEventListener("pointermove", (event) => {
      if (!this.plotWidth || !this.series.length) return;
      const part = (event.offsetX - this.left) / this.plotWidth;
      this.select(part * this.maxX);
    });
    canvas.addEventListener("pointerleave", () => this.select(null));
    canvas.addEventListener("blur", () => this.select(null));
    canvas.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key) || !this.positions.length) return;
      const index = this.positions.indexOf(this.cursor);
      const next = event.key === "Home" ? 0 : event.key === "End" ? this.positions.length - 1
        : index < 0 ? this.positions.length - 1 : index + (event.key === "ArrowRight" ? 1 : -1);
      event.preventDefault();
      this.select(this.positions[Math.max(0, Math.min(this.positions.length - 1, next))]);
    });
    this.positions = [];
  }

  update(series, options) {
    this.series = series.filter(({ points }) => points.length);
    const key = JSON.stringify([options.label, ...this.series.map(({ label, color }) => [label, color])]);
    if (key !== this.legendKey) {
      this.cursor = null;
      this.legendKey = key;
      this.legend.replaceChildren(...this.series.map(({ label, color }) => {
        const item = make("span", "plot-item", label);
        item.style.setProperty("--series-color", color);
        return item;
      }));
    }
    this.options = options;
    this.canvas.tabIndex = this.series.length ? 0 : -1;
    this.empty.hidden = Boolean(this.series.length);
    this.draw();
  }

  select(value) {
    const next = value === null ? null : this.positions.reduce((closest, x) =>
      Math.abs(x - value) < Math.abs(closest - value) ? x : closest, this.positions[0]);
    if (next === this.cursor) return;
    this.cursor = next;
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      this.draw();
    });
  }

  draw() {
    const { canvas, series, options } = this;
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height || !options) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const { label, format = chartNumber.format, axis = format, xLabel, step = false, maxX = 1, bounded = false } = options;
    const coordinates = new Set();
    let low = Infinity, high = -Infinity;
    for (const { points } of series) {
      for (const [x, y] of points) {
        coordinates.add(x);
        low = Math.min(low, y);
        high = Math.max(high, y);
      }
    }
    this.positions = [...coordinates].sort((a, b) => a - b);
    this.maxX = Math.max(1, maxX, this.positions.at(-1) || 0);
    this.left = width > 390 ? 58 : 47;
    const top = 18, end = width - 17, bottom = height - 29;
    this.plotWidth = Math.max(1, end - this.left);
    const pad = Math.max((high - low) * 0.14, Math.abs(high) * 0.025, 0.000001);
    const min = step || !series.length ? 0 : Math.max(0, low - pad);
    const max = !series.length ? 1 : step ? Math.max(4, Math.ceil(high / 4) * 4)
      : bounded ? Math.min(1, high + pad) : high + pad;
    const xAt = (x) => this.left + this.plotWidth * x / this.maxX;
    const yAt = (y) => bottom - (bottom - top) * (y - min) / (max - min);
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#9baac0";
    ctx.strokeStyle = "#324055";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i += 1) {
      const y = top + (bottom - top) * i / 4;
      ctx.beginPath();
      ctx.moveTo(this.left, y);
      ctx.lineTo(end, y);
      ctx.stroke();
      if (series.length) ctx.fillText(axis(max - (max - min) * i / 4), this.left - 8, y + 4);
    }
    const ticks = Math.min(width > 520 ? 6 : 4, Math.max(1, Math.floor(this.maxX)));
    ctx.textAlign = "center";
    for (let i = 0; i <= ticks; i += 1) {
      const value = Math.round(i * this.maxX / ticks);
      const x = xAt(Math.min(this.maxX, value));
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      if (series.length) ctx.fillText(xLabel(value), x, bottom + 19);
    }

    for (const { points, color } of series) {
      const path = new Path2D();
      const first = points[0], last = points.at(-1);
      path.moveTo(xAt(first[0]), yAt(first[1]));
      const skip = Math.max(1, Math.floor(points.length / (this.plotWidth * 2)));
      let previous = first;
      for (let i = skip; i < points.length; i += skip) {
        const [x, y] = points[i];
        if (step) path.lineTo(xAt(x), yAt(previous[1]));
        path.lineTo(xAt(x), yAt(y));
        previous = points[i];
      }
      const lastX = xAt(step ? this.maxX : last[0]);
      if (step) path.lineTo(xAt(last[0]), yAt(previous[1]));
      path.lineTo(xAt(last[0]), yAt(last[1]));
      path.lineTo(lastX, yAt(last[1]));
      if (series.length === 1 && points.length > 1) {
        const fill = new Path2D(path);
        fill.lineTo(lastX, bottom);
        fill.lineTo(xAt(first[0]), bottom);
        fill.closePath();
        const gradient = ctx.createLinearGradient(0, top, 0, bottom);
        gradient.addColorStop(0, `${color}46`);
        gradient.addColorStop(1, `${color}04`);
        ctx.fillStyle = gradient;
        ctx.fill(fill);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.stroke(path);
      ctx.fillStyle = color;
      for (const [x, y] of points.length <= 25 ? points : [last]) {
        ctx.beginPath();
        ctx.arc(xAt(x), yAt(y), 3.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const shown = this.positions.includes(this.cursor) ? this.cursor : this.positions.at(-1);
    const values = series.flatMap(({ label: name, points }) => {
      const point = step ? points.findLast(([x]) => x <= shown) : points.find(([x]) => x === shown);
      return point ? [`${name} ${format(point[1])}`] : [];
    });
    if (this.cursor === shown && shown !== undefined) {
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "#c6d3e9";
      ctx.lineWidth = 1;
      ctx.moveTo(xAt(shown), top);
      ctx.lineTo(xAt(shown), bottom);
      ctx.stroke();
    }
    const summary = values.length ? `${xLabel(shown)} · ${values.join(" · ")}` : "No samples yet";
    if (this.readout.textContent !== summary) this.readout.textContent = summary;
    canvas.setAttribute("aria-label", `${label}. ${summary}`);
  }
}

class TrainingProgress {
  constructor() {
    this.clients = new Map();
    this.maxX = 0;
    this.revision = 0;
  }

  record(event) {
    if (!["client-start", "client-step", "client-upload"].includes(event.event) || !Number.isFinite(event.at)) return;
    this.startedAt ??= event.at;
    if (event.event === "client-start") return;
    const id = String(event.client);
    if (!this.clients.has(id)) {
      this.clients.set(id, { steps: [], uploads: [], bytes: [], attempts: new Map(), uploaded: new Set() });
    }
    const client = this.clients.get(id);
    const elapsed = Math.max(0, event.at - this.startedAt);
    this.maxX = Math.max(this.maxX, elapsed);
    const append = (points, count) => {
      if (!points.length) points.push([0, 0]);
      points.push([Math.max(elapsed, points.at(-1)[0]), points.at(-1)[1] + count]);
      this.revision += 1;
    };
    if (event.event === "client-step") {
      const previous = client.attempts.get(event.attempt) || 0;
      if (event.step <= previous) return;
      client.attempts.set(event.attempt, event.step);
      append(client.steps, event.step - previous);
    } else if (!client.uploaded.has(event.attempt)) {
      client.uploaded.add(event.attempt);
      append(client.uploads, 1);
      append(client.bytes, event.bytes);
    }
  }

  render(chart, metric, scope, devices) {
    const key = JSON.stringify([metric, scope, this.revision, devices]);
    if (key === this.rendered) return;
    this.rendered = key;
    const series = devices.flatMap(([id, label], index) => {
      const client = this.clients.get(String(id));
      return client && (scope === "all" || scope === String(id))
        ? [{ label, color: chartColors[index % chartColors.length], points: client[metric] }] : [];
    });
    const labels = { steps: "Cumulative optimizer steps", uploads: "Cumulative uploads", bytes: "Cumulative upload volume" };
    chart.update(series, {
      label: labels[metric], format: metric === "bytes" ? byteLabel : chartNumber.format,
      axis: metric === "bytes" ? byteLabel : chartShort.format, xLabel: elapsedLabel, maxX: this.maxX, step: true,
    });
  }
}

function syncChartDevices(select, devices) {
  const selected = select.value;
  const signature = JSON.stringify(devices);
  if (signature === select.dataset.devices) return;
  select.dataset.devices = signature;
  select.replaceChildren(new Option("All devices", "all"), ...devices.map(([id, label]) => new Option(label, id)));
  select.value = devices.some(([id]) => String(id) === selected) ? selected : "all";
}
