// SPDX-License-Identifier: GPL-3.0-or-later
// Every figure on the page is read from the files in data/ and formatted here.
"use strict";

const $ = (selector) => document.querySelector(selector);

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function load(path, type) {
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return type === "json" ? response.json() : response.text();
}

function reportError(error) {
  const box = $("#load-errors");
  box.hidden = false;
  box.textContent += `Could not load data (${error.message}). Static plots are shown instead. `;
  document.querySelectorAll("details.fallback").forEach((d) => { d.open = true; });
}

// ---------- number formatting ----------

const count = (x) => x.toLocaleString("en-US");
const sig = (x, digits = 3) => Number(x.toPrecision(digits)).toLocaleString("en-US", { maximumSignificantDigits: digits });

function duration(ms) {
  if (ms >= 1000) return `${sig(ms / 1000)} s`;
  if (ms >= 1) return `${sig(ms)} ms`;
  return `${sig(ms * 1000)} µs`;
}

// ---------- benchmark CSV ----------

function splitCsvLine(line) {
  const cells = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c === '"' && line[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { cells.push(cell); cell = ""; }
    else cell += c;
  }
  cells.push(cell);
  return cells;
}

// Google Benchmark CSV: a free-text preamble, then the header row. Only the
// _median and _stddev rows are used; nan cells become null.
function parseBenchmark(text) {
  const lines = text.split(/\r?\n/);
  const start = lines.findIndex((line) => line.startsWith("name,"));
  if (start < 0) throw new Error("benchmark CSV has no header row");
  const header = splitCsvLine(lines[start]);
  const number = (value) => {
    const x = Number(value);
    return value !== "" && Number.isFinite(x) ? x : null;
  };
  const cases = new Map();
  const labels = new Set();
  for (const line of lines.slice(start + 1)) {
    if (!line) continue;
    const cells = splitCsvLine(line);
    const row = Object.fromEntries(header.map((key, i) => [key, cells[i] ?? ""]));
    if (!/_(median|stddev)$/.test(row.name)) continue;
    // Some names carry a run option, e.g. BM_LU/0/5000/iterations:1_median.
    const match = /^BM_(\w+?)\/(\d+)\/(\d+)(?:\/iterations:\d+)?_(median|stddev)$/.exec(row.name);
    if (!match) throw new Error(`unrecognised benchmark name ${row.name}`);
    const [, algorithm, family, size, statistic] = match;
    const key = `${algorithm}/${family}/${size}`;
    if (!cases.has(key)) cases.set(key, { algorithm, family: Number(family) });
    const entry = cases.get(key);
    if (row.time_unit !== "ms") throw new Error(`unexpected time unit ${row.time_unit}`);
    if (statistic === "median") {
      entry.time = number(row.real_time);
      entry.n = number(row.n);
      entry.nnz = number(row.nnz ?? "");
      entry.iterations = number(row.iters);
      entry.residual = number(row.rel_residual);
      labels.add(row.label);
    } else {
      entry.stddev = number(row.real_time);
    }
  }
  const preamble = lines.slice(0, start);
  return {
    rows: [...cases.values()].filter((c) => c.time !== null && c.time !== undefined),
    labels: [...labels],
    cpu: preamble.find((line) => line.startsWith("Run on")) ?? "",
    timestamp: preamble[0] ?? "",
  };
}

const find = (data, algorithm, family, n) =>
  data.rows.find((r) => r.algorithm === algorithm && r.family === family && r.n === n);

const sizesFor = (data, algorithm, family) =>
  data.rows.filter((r) => r.algorithm === algorithm && r.family === family).map((r) => r.n).sort((a, b) => a - b);

// ---------- charts ----------

const SHAPES = {
  circle: (x, y) => svg("circle", { cx: x, cy: y, r: 4.5 }),
  square: (x, y) => svg("rect", { x: x - 4, y: y - 4, width: 8, height: 8 }),
  triangle: (x, y) => svg("path", { d: `M${x} ${y - 5.5}L${x + 5} ${y + 4}H${x - 5}Z` }),
};

function legendFor(series) {
  return el("ul", { class: "legend" }, ...series.map((s) => {
    const key = svg("svg", { viewBox: "0 0 26 12", "aria-hidden": "true" });
    const line = svg("line", { x1: 0, x2: 26, y1: 6, y2: 6, class: `series-line ${s.style}` });
    if (s.dash) line.setAttribute("stroke-dasharray", s.dash);
    key.append(line);
    if (s.shape) {
      const mark = SHAPES[s.shape](13, 6);
      mark.setAttribute("class", `marker ${s.style}`);
      key.append(mark);
    }
    return el("li", {}, key, s.name);
  }));
}

function logTicks(min, max) {
  const ticks = [];
  for (let e = Math.ceil(Math.log10(min) - 1e-9); e <= Math.floor(Math.log10(max) + 1e-9); e++) ticks.push(e);
  const step = Math.max(1, Math.ceil(ticks.length / 7));
  return ticks.filter((_, i) => i % step === 0).map((e) => 10 ** e);
}

function linearTicks(max) {
  const raw = max / 5;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = Math.max(1, magnitude * [1, 2, 5, 10].find((m) => m * magnitude >= raw));
  const ticks = [];
  for (let v = 0; v <= max; v += step) ticks.push(v);
  return ticks;
}

const powerLabel = (v) => (v === 0 ? "0" : v >= 0.001 && v <= 100000 ? count(v) : v.toExponential(0));

// Keeps the lowest and highest point of each horizontal pixel so that long
// histories draw quickly without losing their envelope.
function thin(points, columns) {
  if (points.length <= columns * 2) return points;
  const size = points.length / columns;
  const result = [points[0]];
  for (let i = 0; i < columns; i++) {
    const bucket = points.slice(Math.floor(i * size), Math.floor((i + 1) * size));
    if (!bucket.length) continue;
    const low = bucket.reduce((a, b) => (b.y < a.y ? b : a));
    const high = bucket.reduce((a, b) => (b.y > a.y ? b : a));
    result.push(...[low, high].sort((a, b) => a.x - b.x));
  }
  result.push(points[points.length - 1]);
  return result;
}

function lineChart(host, options) {
  const { series, xLog, yDomain, xLabel, yLabel, title, describe } = options;
  const width = Math.max(260, Math.floor(host.clientWidth - 20));
  const height = 300;
  const margin = { top: 10, right: 12, bottom: 40, left: 62 };
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const xMin = xLog ? Math.min(...xs) / 1.4 : 0;
  const xMax = xLog ? Math.max(...xs) * 1.4 : Math.max(...xs, 1);
  const [yMin, yMax] = yDomain;
  const scale = (value, lo, hi, from, to, log) => {
    const f = log ? Math.log(value / lo) / Math.log(hi / lo) : (value - lo) / (hi - lo);
    return from + f * (to - from);
  };
  const px = (x) => scale(x, xMin, xMax, margin.left, width - margin.right, xLog);
  const py = (y) => scale(Math.max(y, yMin), yMin, yMax, height - margin.bottom, margin.top, true);

  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: "0" });
  root.append(svg("title", {}, describe));

  for (const v of logTicks(yMin, yMax)) {
    root.append(svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: py(v), y2: py(v) }));
    root.append(svg("text", { x: margin.left - 6, y: py(v) + 4, "text-anchor": "end" }, powerLabel(v)));
  }
  for (const v of xLog ? logTicks(xMin, xMax) : linearTicks(xMax)) {
    root.append(svg("line", { class: "grid", x1: px(v), x2: px(v), y1: margin.top, y2: height - margin.bottom }));
    root.append(svg("text", { x: px(v), y: height - margin.bottom + 16, "text-anchor": "middle" }, powerLabel(v)));
  }
  root.append(svg("text", { x: (margin.left + width) / 2, y: height - 4, "text-anchor": "middle" }, xLabel));
  root.append(svg("text", {
    transform: `translate(12 ${(height - margin.bottom) / 2}) rotate(-90)`, "text-anchor": "middle",
  }, yLabel));

  for (const s of series) {
    const points = thin(s.points, width);
    const path = svg("path", {
      class: `series-line ${s.style}`,
      d: points.map((p, i) => `${i ? "L" : "M"}${px(p.x).toFixed(1)} ${py(p.y).toFixed(1)}`).join(""),
    });
    if (s.dash) path.setAttribute("stroke-dasharray", s.dash);
    root.append(path);
    if (!s.shape) continue;
    for (const p of s.points) {
      if (p.error) {
        const top = py(p.y + p.error);
        const bottom = py(p.y - p.error);
        const x = px(p.x);
        root.append(svg("path", {
          class: `errorbar ${s.style}`, d: `M${x} ${top}V${bottom}M${x - 5} ${top}h10M${x - 5} ${bottom}h10`,
        }));
      }
      const mark = SHAPES[s.shape](px(p.x), py(p.y));
      mark.setAttribute("class", `marker ${s.style}`);
      root.append(mark);
    }
  }

  // Hover, touch and arrow keys move a crosshair and fill the readout below.
  const crosshair = svg("line", { class: "crosshair", y1: margin.top, y2: height - margin.bottom, visibility: "hidden" });
  root.append(crosshair);
  const readout = el("p", { class: "readout", "aria-live": "polite" }, "Hover, tap or use arrow keys to read values.");
  const stops = [...new Set(series.filter((s) => !s.reference).flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  let index = -1;
  const show = (i) => {
    index = Math.min(stops.length - 1, Math.max(0, i));
    const x = stops[index];
    crosshair.setAttribute("x1", px(x));
    crosshair.setAttribute("x2", px(x));
    crosshair.setAttribute("visibility", "visible");
    const lines = series.filter((s) => !s.reference).map((s) => {
      const point = s.points.find((p) => p.x === x);
      if (point) return `${s.name}: ${point.text}`;
      return x > s.points.at(-1).x ? `${s.name}: already finished` : `${s.name}: no value`;
    });
    readout.textContent = `${xLabel} ${count(x)}\n${lines.join("\n")}`;
  };
  root.addEventListener("pointermove", (event) => {
    const box = root.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    let best = 0;
    for (let i = 1; i < stops.length; i++) {
      if (Math.abs(px(stops[i]) - at) < Math.abs(px(stops[best]) - at)) best = i;
    }
    show(best);
  });
  root.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const step = Math.max(1, Math.floor(stops.length / 100));
    show(index + (event.key === "ArrowRight" ? step : -step));
  });

  const figure = el("figure", { class: "chart" });
  if (title) figure.append(el("h4", {}, title));
  figure.append(legendFor(series), root, readout);
  host.append(figure);
}

// ---------- benchmark charts and tables ----------

const SOLVER_NAMES = { LU: "LU", CG: "CG", PCG: "PCG", DenseCG2D: "Dense CG", SparseCG: "Sparse CG", SparsePCG: "Sparse PCG" };

function benchmarkPanels(host, data, facts, families, solvers, xLabel) {
  host.replaceChildren();
  const rows = data.rows.filter((r) => families.includes(r.family));
  const yDomain = [
    Math.min(...rows.map((r) => r.time)) / 2,
    Math.max(...rows.map((r) => r.time + (r.stddev ?? 0))) * 2,
  ];
  const cells = families.map(() => el("div"));
  host.append(...cells);
  families.forEach((family, i) => {
    const title = facts.families[family];
    const series = solvers.map(([algorithm, style, shape, dash]) => ({
      name: SOLVER_NAMES[algorithm], style, shape, dash,
      points: sizesFor(data, algorithm, family).map((n) => {
        const r = find(data, algorithm, family, n);
        const spread = r.stddev === null || r.stddev === undefined ? "" : ` ± ${duration(r.stddev)}`;
        return { x: n, y: r.time, error: r.stddev, text: `${duration(r.time)}${spread}` };
      }),
    }));
    lineChart(cells[i], {
      series, yDomain, xLog: true, xLabel, yLabel: "time per solve (ms)", title,
      describe: `${title}: median solve time against size for ${series.map((s) => s.name).join(", ")}`,
    });
  });
}

function benchmarkTable(host, data, facts) {
  const sparse = data.rows.some((r) => r.nnz !== null);
  const head = ["Solver", "Family", "n", ...(sparse ? ["nonzeros"] : []), "Median", "Std dev", "Iterations", "Relative residual"];
  const rows = [...data.rows].sort((a, b) => a.family - b.family || a.n - b.n || a.algorithm.localeCompare(b.algorithm));
  host.replaceChildren(el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...[
      SOLVER_NAMES[r.algorithm], facts.families[r.family], count(r.n),
      ...(sparse ? [count(r.nnz)] : []),
      duration(r.time), r.stddev == null ? "n/a" : duration(r.stddev),
      r.algorithm === "LU" ? "direct" : count(r.iterations),
      r.residual === null ? "n/a" : r.residual.toExponential(2),
    ].map((value) => el("td", {}, String(value))))))));
}

// ---------- headline tiles ----------

function tile(value, what, ...lines) {
  return el("article", { class: "card tile" },
    el("p", { class: "value" }, value),
    el("p", { class: "what" }, what),
    ...lines.map((line, i) => el("p", { class: i ? "caveat" : "" }, line)));
}

function headlineTiles(dense, sparse, facts) {
  const tolerance = facts.benchmark_tolerance;
  const unequal = `CG/PCG stop at relative residual ${tolerance} while LU solves to roughly machine precision, so this is not an equal-accuracy comparison.`;
  const iterativeOnly = `Both sides stop at relative residual ${tolerance}; LU is not involved.`;
  const timing = (r) => `${duration(r.time)} ± ${duration(r.stddev)}`;
  const noise = (...rows) => {
    const worst = Math.max(...rows.map((r) => r.stddev / r.time));
    return worst > 0.1 ? ` Run-to-run variation is large here (standard deviation up to ${sig(100 * worst, 2)}% of the median), so read the factor as approximate.` : "";
  };
  const largest = (data, algorithm, family) => sizesFor(data, algorithm, family).at(-1);
  const tiles = [];

  const n = largest(dense, "LU", 0);
  const lu = find(dense, "LU", 0, n);
  for (const name of ["PCG", "CG"]) {
    const r = find(dense, name, 0, n);
    tiles.push(tile(`${sig(lu.time / r.time, 2)}×`, `${name} faster than LU, ${facts.families[0].toLowerCase()}, n = ${count(n)}`,
      `${timing(r)} against ${timing(lu)} (median ± standard deviation).${noise(r, lu)}`, unequal));
  }

  const dn = largest(sparse, "DenseCG2D", 2);
  const denseCg = find(sparse, "DenseCG2D", 2, dn);
  const sparseCg = find(sparse, "SparseCG", 2, dn);
  tiles.push(tile(`${sig(denseCg.time / sparseCg.time, 2)}×`, `Sparse CG faster than dense CG, ${facts.families[2]}, n = ${count(dn)}`,
    `Same ${count(sparseCg.iterations)} iterations; only the storage differs.`, iterativeOnly));

  const sn = largest(sparse, "SparseCG", 3);
  const cg = find(sparse, "SparseCG", 3, sn);
  const pcg = find(sparse, "SparsePCG", 3, sn);
  tiles.push(tile(`${sig(cg.time / pcg.time, 2)}×`, `Jacobi-PCG faster than CG, ${facts.families[3]}, n = ${count(sn)}`,
    `${count(pcg.iterations)} iterations against ${count(cg.iterations)}. A constructed best case for Jacobi.`, iterativeOnly));

  const pn = largest(sparse, "SparsePCG", 2);
  const plainCg = find(sparse, "SparseCG", 2, pn);
  const plainPcg = find(sparse, "SparsePCG", 2, pn);
  tiles.push(tile(`${sig(plainCg.time / plainPcg.time, 2)}×`, `Where Jacobi does not help: ${facts.families[2]}, n = ${count(pn)}`,
    `PCG takes ${count(plainPcg.iterations)} iterations, CG takes ${count(plainCg.iterations)}. A value below one means PCG was slower.`, iterativeOnly));

  $("#tiles").replaceChildren(...tiles);
}

// ---------- sections ----------

function showFacts(facts) {
  document.querySelectorAll("[data-fact]").forEach((node) => { node.textContent = facts[node.dataset.fact]; });
  document.querySelectorAll("[data-command]").forEach((node) => { node.textContent = facts.commands[node.dataset.command]; });
  $("#requirements").replaceChildren(...facts.requirements.map((text) => el("li", {}, text)));
}

function showEnvironment(facts, dense, sparse) {
  const unique = (values) => [...new Set(values)];
  const cpu = unique([dense.cpu, sparse.cpu]).join("; ");
  const labels = unique([...dense.labels, ...sparse.labels]);
  const dates = unique([dense.timestamp.slice(0, 10), sparse.timestamp.slice(0, 10)]).join(" and ");
  document.querySelectorAll("[data-environment]").forEach((node) => {
    node.replaceChildren(
      `Machine: ${facts.machine}; the benchmark reports "${cpu}". The CPU model was not recorded. `,
      `Recorded ${dates}. Compiler and flags as written by the benchmark: `,
      el("code", { class: "label-string" }, labels.join("; ")),
      ` (the compiler was ${facts.tested_compiler}).`);
  });
}

function showStatus(status, facts) {
  const failures = status.failed_tests.length
    ? el("div", { class: "warning" }, el("p", {}, "Failed tests:"),
        el("ul", {}, ...status.failed_tests.map((name) => el("li", {}, el("code", {}, name)))))
    : el("p", {}, "No failed tests were reported in this run.");
  $("#status").replaceChildren(
    el("p", { class: "counts" },
      `${count(status.passed)} passed, ${count(status.failed)} failed, ${count(status.skipped)} skipped, out of ${count(status.total)} tests.`),
    failures,
    el("p", { class: "caveat" },
      `Run ${status.date} with ${status.compiler}; build type ${status.build_type}, coverage and AddressSanitizer ${status.coverage_asan ? "on" : "off"}. Tested toolchain: ${facts.tested_compiler} only.`));
}

function showHistories(histories) {
  const select = $("#matrix-select");
  const host = $("#chart-history");
  $("#history-tolerance").textContent = histories.tolerance.toExponential(0);
  select.replaceChildren(...histories.cases.map((c) =>
    el("option", { value: c.id }, `${c.label}, n = ${count(c.n)}, ${c.storage}`)));
  const preferred = histories.cases.find((c) => c.id === "poisson_2d_scaled");
  if (preferred) select.value = preferred.id;

  const draw = () => {
    const chosen = histories.cases.find((c) => c.id === select.value);
    const series = [["cg", "CG", "cg", ""], ["pcg", "Jacobi-PCG", "pcg", "6 3"]].map(([key, name, style, dash]) => ({
      name, style, dash,
      points: chosen[key].history.map((y, x) => ({ x, y, text: y.toExponential(2) })).filter((p) => p.y > 0),
    }));
    series.push({
      name: "tolerance", style: "ref", dash: "2 4", reference: true,
      points: [0, Math.max(chosen.cg.iterations, chosen.pcg.iterations)].map((x) =>
        ({ x, y: histories.tolerance, text: histories.tolerance.toExponential(0) })),
    });
    const values = series.flatMap((s) => s.points.map((p) => p.y));
    host.replaceChildren();
    lineChart(host, {
      series, xLog: false, xLabel: "iteration", yLabel: "relative residual",
      yDomain: [Math.min(...values) / 3, Math.max(...values) * 3],
      describe: `Relative residual by iteration for ${chosen.label}: CG ${chosen.cg.iterations} iterations, Jacobi-PCG ${chosen.pcg.iterations}`,
    });
    $("#history-counts").textContent =
      `CG: ${count(chosen.cg.iterations)} iterations (${chosen.cg.status}). Jacobi-PCG: ${count(chosen.pcg.iterations)} iterations (${chosen.pcg.status}).`;
  };
  select.addEventListener("change", draw);

  const plain = histories.cases.find((c) => c.id === "poisson_2d");
  if (plain) {
    $("#no-gain").textContent =
      `At n = ${count(plain.n)}, CG takes ${count(plain.cg.iterations)} iterations and PCG takes ${count(plain.pcg.iterations)}.`;
  }
  return draw;
}

async function main() {
  const facts = await load("data/project.json", "json");
  showFacts(facts);
  const redraws = [];

  const benchmarks = async () => {
    const [dense, sparse] = await Promise.all(
      [facts.benchmark_files.dense, facts.benchmark_files.sparse].map(async (path) => parseBenchmark(await load(path))));
    showEnvironment(facts, dense, sparse);
    headlineTiles(dense, sparse, facts);
    benchmarkTable($("#table-dense"), dense, facts);
    benchmarkTable($("#table-sparse"), sparse, facts);
    const draw = () => {
      benchmarkPanels($("#chart-time"), dense, facts, [0, 1],
        [["LU", "base", "triangle", "2 3"], ["CG", "cg", "circle", ""], ["PCG", "pcg", "square", "6 3"]], "n");
      benchmarkPanels($("#chart-sparse"), sparse, facts, [2, 3],
        [["DenseCG2D", "base", "triangle", "2 3"], ["SparseCG", "cg", "circle", ""], ["SparsePCG", "pcg", "square", "6 3"]], "n");
    };
    draw();
    redraws.push(draw);
  };

  const histories = async () => {
    const draw = showHistories(await load("data/convergence.json", "json"));
    draw();
    redraws.push(draw);
  };

  const status = async () => {
    try {
      showStatus(await load("data/status.json", "json"), facts);
    } catch (error) {
      $("#status").replaceChildren(el("p", {}, "Test status is not available."));
      throw error;
    }
  };

  // Each part loads on its own, so one missing file does not blank the others.
  await Promise.all([benchmarks, histories, status].map((part) => part().catch(reportError)));

  let width = window.innerWidth;
  let timer;
  window.addEventListener("resize", () => {
    if (window.innerWidth === width) return;
    width = window.innerWidth;
    clearTimeout(timer);
    timer = setTimeout(() => redraws.forEach((draw) => draw()), 150);
  });
}

main().catch(reportError);
