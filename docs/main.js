"use strict";
const $ = (name) => document.getElementById(name);
// Typeset complete expressions, including the two limits used by the slider.
for (const math of document.querySelectorAll(".tex")) {
  katex.render(math.textContent, math, {
    displayMode: math.tagName === "DIV",
    throwOnError: false,
    trust: false,
  });
  // Keep sentence punctuation with the inline formula at a line break.
  const next = math.nextSibling;
  if (math.matches("span") && next?.nodeType === Node.TEXT_NODE && /^[,.?!]/.test(next.data)) {
    math.append(next.data[0]);
    next.deleteData(0, 1);
  }
}

// Reflow the paper's wide multi-panel figures using their source coordinates.
// The full-resolution image remains the fallback and the accessible description.
for (const figure of document.querySelectorAll("[data-panels]")) {
  const image = figure.querySelector("img");
  const width = Number(image.getAttribute("width"));
  const height = Number(image.getAttribute("height"));
  const legend = Number(figure.dataset.legend || 0);
  const panels = document.createElement("div");
  const ranges = figure.dataset.panels.split(" ");
  panels.className = "panels cols-" + ranges.length;
  panels.setAttribute("role", "img");
  panels.setAttribute("aria-label", image.alt);

  function panel(left, right, top, bottom, className) {
    const frame = document.createElement("div");
    frame.className = className;
    frame.style.aspectRatio = right - left + " / " + (bottom - top);
    const copy = image.cloneNode(false);
    copy.alt = "";
    copy.style.width = (100 * width) / (right - left) + "%";
    copy.style.left = (-100 * left) / (right - left) + "%";
    copy.style.top = (-100 * top) / (bottom - top) + "%";
    frame.append(copy);
    panels.append(frame);
  }
  if (legend) panel(630, 2020, 0, legend, "legend");
  for (const range of ranges) {
    const [left, right] = range.split("-").map(Number);
    panel(left, right, legend, height, "panel");
  }
  image.after(panels);
}

const header = document.querySelector("header");
const menu = document.querySelector(".menu");
function navigate() {
  const span = document.documentElement.scrollHeight - innerHeight;
  document.querySelector(".progress").style.width =
    (span > 0 ? (scrollY * 100) / span : 0) + "%";
}
menu.onclick = () =>
  menu.setAttribute(
    "aria-expanded",
    menu.getAttribute("aria-expanded") !== "true",
  );
header
  .querySelectorAll("a")
  .forEach(
    (a) => (a.onclick = () => menu.setAttribute("aria-expanded", "false")),
  );
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    menu.setAttribute("aria-expanded", "false");
    menu.focus();
  }
});
window.addEventListener("scroll", navigate, { passive: true });
window.addEventListener("resize", navigate);
new ResizeObserver(navigate).observe(document.querySelector("main"));
navigate();

let model = "circle";
const slider = $("budget");
const risk = (c) =>
  1 + 1 / (1 + 2 * c * c) + (model === "torus" ? 1 + 2 / (2 + c * c) : 0);
const line = (x, y, u, v, stroke, width = 1, extra = "") =>
  `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${stroke}" stroke-width="${width}" ${extra}/>`;
const dot = (x, y, r, fill, stroke = fill) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>`;
const label = (x, y, t, anchor = "middle", cls = "") =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${t}</text>`;

function drawShape(c) {
  const blue = "#6244c9",
    coral = "#de6b18",
    gray = "#8191a6",
    ink = "#0a192f";
  const torus = model === "torus";
  const shapes = torus
    ? [
        [110, 142, 82, "1"],
        [272, 142, 41, "½"],
      ]
    : [[169, 142, 107, ""]];
  let svg = "";
  for (const [x, y, r, unit] of shapes) {
    const angle = unit === "½" ? -1.99 : -0.79;
    // The risk curve extends to zero. Cap the schematic arc at its widest span.
    const span = c === 0
      ? 1.33
      : Math.min(1.33, (0.42 / Math.sqrt(c)) * (unit === "½" ? 2 : 1));
    const position = (theta) => [
      x + r * Math.cos(theta),
      y + r * Math.sin(theta),
    ];
    const [px, py] = position(angle),
      [sx, sy] = position(angle - span),
      [ex, ey] = position(angle + span);
    const a = r * 0.53 * Math.sin(angle),
      b = r * 0.53 * Math.cos(angle);
    svg +=
      line(x - r - 14, y, x + r + 14, y, gray) +
      line(x, y - r - 14, x, y + r + 14, gray);
    svg += dot(x, y, r, "none", ink);
    const path = `M ${sx} ${sy} A ${r} ${r} 0 0 1 ${ex} ${ey}`;
    svg += `<path d="${path}" fill="none" stroke="${blue}" stroke-width="17" opacity=".18"/><path d="${path}" fill="none" stroke="${blue}" stroke-width="2.8"/>`;
    svg += line(x, y, px, py, gray, 1.2, 'stroke-dasharray="4 4"');
    svg +=
      line(px - a, py + b, px + a, py - b, coral, 2.6) +
      dot(px, py, 5.3, coral);
    if (torus) svg += label(x, y + r + 34, "radius " + unit);
    else
      svg +=
        label(x + r + 26, y + 5, "x", "middle", "math") +
        label(x + 10, y - r - 16, "y", "middle", "math") +
        label(px + 9, py - 11, "p", "middle", "math");
  }
  if (torus) svg += label(218, 150, "×", "middle", "math");
  $("shape").innerHTML = svg;
  $("shape").setAttribute(
    "aria-label",
    torus
      ? "Two circle factors of the product torus with radii one and one half"
      : "Unit circle with a pilot tangent and schematic angular uncertainty",
  );
  $("shape-note").textContent = torus
    ? "The two circles are factors of a product torus in four dimensions. Their normal eigenvalues are ½ and 2."
    : "The violet arc shows pilot uncertainty. The orange line is the tangent.";
}

function drawCurve(c) {
  const d = model === "circle" ? 1 : 2;
  const x = (v) => 50 + v * 155,
    y = (v) => 234 - (v / d - 1) * 191;
  const ink = "#14233b",
    grid = "#c3d0de",
    blue = "#6244c9",
    orange = "#de6b18";
  let svg = "";
  for (let i = 0; i <= 4; i++) {
    const v = d * (1 + i / 4);
    svg +=
      line(x(0), y(v), x(3), y(v), grid) +
      label(40, y(v) + 5, String(+v.toFixed(2)), "end");
  }
  for (let i = 0; i <= 6; i++) {
    const v = i / 2;
    svg +=
      line(x(v), y(1 * d), x(v), y(2 * d), grid) + label(x(v), 258, String(v));
  }
  svg += line(50, 25, 50, 234, ink, 1.3) + line(50, 234, 525, 234, ink, 1.3);
  svg +=
    label(50, 17, "nR", "middle", "math") + label(539, 258, "c", "end", "math");
  const path = Array.from(
    { length: 301 },
    (_, i) => `${i ? "L" : "M"}${x(i / 100)} ${y(risk(i / 100))}`,
  ).join(" ");
  svg += `<path d="${path}" fill="none" stroke="${blue}" stroke-width="3"/>`;
  for (const [ratio, mean, se] of measured[model]) {
    const u = x(ratio),
      top = y(mean + se),
      bot = y(mean - se);
    svg +=
      line(u, top, u, bot, ink, 1.6) +
      line(u - 5, top, u + 5, top, ink, 1.6) +
      line(u - 5, bot, u + 5, bot, ink, 1.6);
    svg += dot(u, y(mean), 3.4, ink, "#fff");
  }
  const px = x(c),
    py = y(risk(c));
  svg +=
    line(px, py, px, 234, orange, 1.6, 'stroke-dasharray="4 4"') +
    dot(px, py, 6.8, orange, "white");
  $("curve").innerHTML = svg;
  $("curve").setAttribute(
    "aria-label",
    `At scaled pilot ${c.toFixed(2)}, the limiting normalized risk is ${risk(c).toFixed(3)}. Finite estimates at one half, one and two are ${measured[model].map((r) => r[1].toFixed(3)).join(", ")}.`,
  );
}

function render() {
  const c = slider.valueAsNumber;
  $("ratio").value = c.toFixed(2);
  $("risk").value = risk(c).toFixed(3);
  slider.style.setProperty("--fill", (100 * c) / slider.max + "%");
  slider.setAttribute(
    "aria-valuetext",
    `Scaled pilot ${c.toFixed(2)}, limiting risk ${risk(c).toFixed(3)}`,
  );
  document
    .querySelectorAll("[data-model]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.model === model));
  for (const limit of document.querySelectorAll("[data-limit]")) {
    limit.hidden = limit.dataset.limit !== model;
  }
  drawShape(c);
  drawCurve(c);
}
let frame;
function stop() {
  cancelAnimationFrame(frame);
  frame = undefined;
  $("play").innerHTML = '<span aria-hidden="true">▶</span> Play';
}
$("play").onclick = () => {
  if (frame !== undefined) {
    stop();
    return;
  }
  if (slider.valueAsNumber >= Number(slider.max)) {
    slider.value = slider.min;
    render();
  }
  const start = performance.now(),
    initial = slider.valueAsNumber;
  $("play").innerHTML = '<span aria-hidden="true">Ⅱ</span> Pause';
  function tick(now) {
    const next = Math.min(3, initial + (now - start) / 3400);
    if (Math.round(next * 100) !== Math.round(slider.valueAsNumber * 100)) {
      slider.value = next;
      render();
    }
    if (next < 3) frame = requestAnimationFrame(tick);
    else stop();
  }
  frame = requestAnimationFrame(tick);
};
slider.oninput = () => {
  stop();
  render();
};
$("reset").onclick = () => {
  stop();
  slider.value = slider.min;
  render();
};
document.querySelectorAll("[data-model]").forEach(
  (button) =>
    (button.onclick = () => {
      stop();
      model = button.dataset.model;
      render();
    }),
);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
render();

document.querySelectorAll("[data-copy]").forEach((button) => {
  const status = button.querySelector('[role="status"]');
  let timer;
  button.onclick = async () => {
    const block = $(button.dataset.copy);
    let result = "Copied";
    try {
      await navigator.clipboard.writeText(block.textContent);
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(block);
      try {
        if (document.execCommand("copy")) selection.removeAllRanges();
        else result = "Text selected";
      } catch {
        result = "Text selected";
      }
    }
    clearTimeout(timer);
    status.textContent = result;
    button.classList.add("feedback");
    timer = setTimeout(() => {
      button.classList.remove("feedback");
      status.textContent = "";
    }, 1500);
  };
});

// The order in measurements.js is the original object or sequence ID order.
function enableDistribution() {
  const select = $("collection");
  const plot = $("gain-plot");
  const axis = $("gain-axis");
  let rows, index, unit;
  for (const name of Object.keys(gains)) {
    select.add(new Option(name.replace("MVImgNet ", "MVImgNet RGB "), name));
  }
  select.value = "COIL-100";
  function inspect(position) {
    const next = Math.max(0, Math.min(rows.length - 1, position));
    if (next === index) return;
    if (index !== undefined) plot.children[index].classList.remove("inspected");
    index = next;
    plot.children[index].classList.add("inspected");
    const { id, gain } = rows[index];
    const caption =
      unit +
      " " +
      id +
      " · " +
      Math.abs(gain).toFixed(2) +
      "% " +
      (gain >= 0 ? "lower MSE" : "higher MSE");
    $("unit-gain").textContent = caption;
    plot.setAttribute("aria-valuenow", index + 1);
    plot.setAttribute("aria-valuetext", caption);
  }
  function drawDistribution() {
    const values = gains[select.value];
    rows = values
      .map((gain, i) => ({ gain, id: i + 1 }))
      .sort((a, b) => a.gain - b.gain);
    unit = select.value.startsWith("COIL") ? "Object" : "Sequence";
    $("unit-type").textContent = unit.toLowerCase();
    const mean = values.reduce((a, b) => a + b, 0) / rows.length;
    const wins = values.filter((g) => g > 0).length;
    $("gain-mean").textContent =
      "Mean " +
      mean.toFixed(2) +
      "% · " +
      wins +
      "/" +
      rows.length +
      " improved";
    const peak = Math.max(...values.map(Math.abs));
    const step = peak > 50 ? 20 : peak > 20 ? 10 : peak > 10 ? 5 : 2;
    const bottom = Math.min(0, Math.floor(rows[0].gain / step)) * step;
    const top = Math.ceil(rows[rows.length - 1].gain / step) * step;
    const y = (value) => (100 * (value - bottom)) / (top - bottom) + "%";
    plot.setAttribute("aria-valuemax", rows.length);
    plot.replaceChildren();
    axis.replaceChildren();
    for (let value = bottom; value <= top; value += step) {
      const tick = document.createElement("span");
      tick.textContent = value + "%";
      tick.style.bottom = y(value);
      if (!value) tick.className = "origin";
      axis.append(tick);
    }
    plot.style.setProperty("--average", y(mean));
    for (const { gain } of rows) {
      const bar = document.createElement("span");
      bar.className = gain >= 0 ? "positive" : "negative";
      bar.style.bottom = y(0);
      bar.style.height = (Math.abs(gain) * 100) / (top - bottom) + "%";
      plot.append(bar);
    }
    index = undefined;
    inspect(Math.floor((rows.length - 1) / 2));
  }
  function hit(event) {
    const rect = plot.getBoundingClientRect();
    inspect(
      Math.floor(((event.clientX - rect.left) / rect.width) * rows.length),
    );
  }
  plot.onpointerdown = hit;
  plot.onpointermove = (event) => {
    if (event.pointerType === "mouse" || event.buttons) hit(event);
  };
  plot.onkeydown = (event) => {
    const positions = {
      ArrowLeft: index - 1,
      ArrowRight: index + 1,
      ArrowDown: index - 1,
      ArrowUp: index + 1,
      Home: 0,
      End: rows.length - 1,
      PageUp: index + 10,
      PageDown: index - 10,
    };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    inspect(positions[event.key]);
  };
  select.onchange = drawDistribution;
  drawDistribution();
  $("distribution").hidden = false;
}
if (typeof gains !== "undefined") enableDistribution();
