"use strict";

const get = (id) => document.getElementById(id);
const pct = new Intl.NumberFormat("id-ID", { style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 2 });
const dec = new Intl.NumberFormat("id-ID", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const num = new Intl.NumberFormat("id-ID");
const SVG_NS = "http://www.w3.org/2000/svg";

let chartsState = null;
let lastPrediction = null;
let barMetricMode = "both";
let activeThreshold = 0.40;
let osmMap = null;
let markerLayer = null;

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function initMap() {
  if (typeof window.L === "undefined") {
    get("map-status").textContent = "Peta Leaflet tidak dapat dimuat (mode offline). Daftar lokasi tetap ditampilkan di bawah.";
    return;
  }
  osmMap = window.L.map("osm-map", { scrollWheelZoom: true }).setView([-2.5, 118.0], 5);
  window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(osmMap);
  markerLayer = window.L.layerGroup().addTo(osmMap);
}

function renderMapSearch(mapSearch, predictedLabel) {
  const statusEl = get("map-status");
  const listEl = get("map-list");
  const places = mapSearch.places || [];

  if (mapSearch.match_mode === "exact") {
    statusEl.textContent = `Ditemukan ${num.format(mapSearch.total_matches)} lokasi persis untuk "${mapSearch.query}" di data OSM Indonesia (menampilkan ${places.length}).`;
  } else if (mapSearch.match_mode === "close") {
    statusEl.textContent = `Ditemukan ${num.format(mapSearch.total_matches)} lokasi yang memuat semua kata "${mapSearch.query}" di data OSM Indonesia (menampilkan ${places.length}).`;
  } else if (mapSearch.match_mode === "similar") {
    statusEl.textContent = `Nama persis "${mapSearch.query}" tidak ditemukan di data OSM Indonesia. Menampilkan ${places.length} contoh tempat serupa berdasarkan kata "${mapSearch.matched_token}" (dari ${num.format(mapSearch.total_matches)} lokasi).`;
  } else if (mapSearch.match_mode === "nominatim") {
    statusEl.textContent = `Hasil pencarian OSM Live (Nominatim): ditemukan ${places.length} lokasi untuk "${mapSearch.query}".`;
  } else {
    statusEl.textContent = `Tidak ditemukan lokasi yang cocok untuk "${mapSearch.query}" di data OSM Indonesia. Coba tombol "Cari di OSM Live" di kanan.`;
  }

  if (osmMap && markerLayer) {
    markerLayer.clearLayers();
    const bounds = [];
    places.forEach((p) => {
      const isLive = p.split === "live-osm";
      const isMatch = !isLive && p.label === predictedLabel;
      const color = isLive ? "#2f5b75" : isMatch ? "#006663" : "#c95f0c";
      const marker = window.L.circleMarker([p.lat, p.lon], {
        radius: 7,
        fillColor: color,
        color: "#fff",
        weight: 2,
        opacity: 1,
        fillOpacity: 0.9,
      });
      const compareLine = isLive
        ? `Tag OSM Live: <code>${escapeHtml(p.label)}</code>`
        : `Tag OSM asli: <code>${escapeHtml(p.label)}</code> ${isMatch ? "(Cocok dengan model)" : "(Berbeda dari model)"}`;
      marker.bindPopup(
        `<strong>${escapeHtml(p.name)}</strong><br>` +
          `${compareLine}<br>` +
          `Prediksi model: <code>${escapeHtml(predictedLabel || "-")}</code><br>` +
          `Koordinat: ${p.lat.toFixed(5)}, ${p.lon.toFixed(5)} · <a href="${escapeHtml(p.osm_url)}" target="_blank" rel="noopener">Buka di OSM</a>`
      );
      marker.addTo(markerLayer);
      bounds.push([p.lat, p.lon]);
    });
    if (bounds.length === 1) {
      osmMap.setView(bounds[0], 14);
    } else if (bounds.length > 1) {
      osmMap.fitBounds(bounds, { padding: [30, 30], maxZoom: 13 });
    } else {
      osmMap.setView([-2.5, 118.0], 5);
    }
  }

  listEl.replaceChildren(
    ...places.slice(0, 8).map((p) => {
      const li = document.createElement("li");
      const title = document.createElement("strong");
      title.textContent = p.name;
      const meta = document.createElement("span");
      const statusTxt = p.split === "live-osm" ? "OSM Live" : p.label === predictedLabel ? "Cocok" : "Berbeda";
      meta.textContent = `${p.label} · ${statusTxt} · (${p.lat.toFixed(4)}, ${p.lon.toFixed(4)})`;
      const link = document.createElement("a");
      link.href = p.osm_url;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = "Lihat di OpenStreetMap";
      li.append(title, meta, link);
      return li;
    })
  );
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== null) el.textContent = text;
  return el;
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "Permintaan gagal.");
  return body;
}

function shortModelName(id) {
  const map = {
    A1_word20k_logreg_unweighted: "A1: LogReg unweighted (Word 20k)",
    A2_word20k_logreg_sqrt: "A2: SGD sqrt (Word 20k)",
    B1_word50k_char50k_logreg_unweighted: "B1: LogReg unweighted (Word+Char)",
    B2_word50k_char50k_logreg_sqrt: "B2: SGD sqrt ★ Terpilih (Word+Char)",
    C1_word50k_char50k_linearsvc_unweighted: "C1: LinearSVC cal. (Word+Char)",
    C2_word50k_char50k_linearsvc_sqrt: "C2: LinearSVC sqrt cal. (Word+Char)",
    C3_word50k_char50k_complement_nb: "C3: ComplementNB (Word+Char)",
  };
  return map[id] || id;
}

function getAllModels(data) {
  return [
    {
      id: "rules",
      label: "Aturan kata kunci (W11)",
      features: "Kata kunci",
      accuracy: data.baselines.keyword_rules.accuracy,
      macro_f1: data.baselines.keyword_rules.macro_f1,
      fit_seconds: null,
      converged: null,
      refugee_housing_preds: null,
      isBest: false,
    },
    {
      id: "w11",
      label: "LogReg balanced (W11)",
      features: "Word 20k",
      accuracy: data.baselines.week11_logreg_balanced.accuracy,
      macro_f1: data.baselines.week11_logreg_balanced.macro_f1,
      fit_seconds: 1202.5,
      converged: false,
      refugee_housing_preds: 1205,
      isBest: false,
    },
    ...data.experiments.map((e) => ({
      ...e,
      label: shortModelName(e.id),
      isBest: e.id === data.selected_best_id,
    })),
  ];
}

function renderTable(models) {
  const tbody = get("comparison-body");
  tbody.replaceChildren(
    ...models.map((m) => {
      const tr = document.createElement("tr");
      if (m.isBest) tr.className = "best-row";
      const cells = [
        m.label,
        m.features === "word20k" ? "Word 20k" : m.features === "word50k_char50k" ? "Word+Char 100k" : m.features,
        pct.format(m.accuracy),
        dec.format(m.macro_f1),
        m.fit_seconds == null ? "—" : `${m.fit_seconds.toFixed(1)} dtk`,
        m.converged == null ? "—" : m.converged ? "Ya" : "Tidak",
      ];
      cells.forEach((txt, idx) => {
        const cell = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) cell.scope = "row";
        cell.textContent = txt;
        tr.appendChild(cell);
      });
      return tr;
    })
  );
}

function renderBarChart(models) {
  const host = get("chart-bars");
  const W = 820;
  const rowH = 38;
  const padL = 250;
  const padR = 66;
  const padT = 22;
  const H = padT + models.length * rowH + 26;
  const chartW = W - padL - padR;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Grafik perbandingan model" });

  // Vertical gridlines
  for (let g = 0; g <= 5; g++) {
    const val = g * 0.2;
    const x = padL + val * chartW;
    svg.appendChild(svgEl("line", { x1: x, y1: padT - 4, x2: x, y2: H - 22, stroke: "#dbe7ec", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x, y: H - 6, "text-anchor": "middle", class: "axis-txt" }, `${Math.round(val * 100)}%`));
  }

  models.forEach((m, i) => {
    const y0 = padT + i * rowH;
    const grp = svgEl("g", { class: "bar-group" });
    grp.appendChild(svgEl("rect", { x: 0, y: y0, width: W, height: rowH - 2, fill: m.isBest ? "#edf7f6" : "transparent", rx: 6 }));
    grp.appendChild(svgEl("text", { x: padL - 10, y: y0 + rowH / 2 + 4, "text-anchor": "end", class: m.isBest ? "label-bold" : "label-txt" }, m.label));

    const showAcc = barMetricMode === "both" || barMetricMode === "accuracy";
    const showF1 = barMetricMode === "both" || barMetricMode === "macro_f1";

    if (showAcc) {
      const h = barMetricMode === "both" ? 12 : 20;
      const y = barMetricMode === "both" ? y0 + 6 : y0 + 9;
      const w = m.accuracy * chartW;
      grp.appendChild(svgEl("rect", { x: padL, y, width: w, height: h, rx: 3, fill: m.isBest ? "#006663" : "#244757" }));
      grp.appendChild(svgEl("text", { x: padL + w + 6, y: y + h - 2, class: "val-txt" }, pct.format(m.accuracy)));
    }
    if (showF1) {
      const h = barMetricMode === "both" ? 12 : 20;
      const y = barMetricMode === "both" ? y0 + 20 : y0 + 9;
      const w = m.macro_f1 * chartW;
      grp.appendChild(svgEl("rect", { x: padL, y, width: w, height: h, rx: 3, fill: m.isBest ? "#49a89f" : "#89a5b1" }));
      grp.appendChild(svgEl("text", { x: padL + w + 6, y: y + h - 2, class: "val-txt" }, dec.format(m.macro_f1)));
    }

    grp.addEventListener("mouseenter", () => {
      const fitInfo = m.fit_seconds == null ? "tanpa pelatihan" : `waktu latih ${m.fit_seconds.toFixed(1)} detik (${m.converged ? "konvergen" : "tidak konvergen"})`;
      const refInfo = m.refugee_housing_preds == null ? "" : ` · prediksi refugee_housing: ${num.format(m.refugee_housing_preds)} (aktual 29)`;
      get("tip-bars").textContent = `${m.label} — Akurasi ${pct.format(m.accuracy)}, Macro-F1 ${dec.format(m.macro_f1)}, ${fitInfo}${refInfo}.`;
    });
    svg.appendChild(grp);
  });

  host.replaceChildren(svg);
}

function renderAbstentionChart(points) {
  const host = get("chart-abstention");
  const W = 820;
  const H = 310;
  const padL = 62;
  const padR = 26;
  const padT = 20;
  const padB = 42;
  const cw = W - padL - padR;
  const ch = H - padT - padB;

  const valid = points.filter((p) => p.accuracy_on_answered !== null);
  const minAcc = 0.75;
  const maxAcc = 1.0;

  const xOf = (cov) => padL + cov * cw;
  const yOf = (acc) => padT + (1 - (acc - minAcc) / (maxAcc - minAcc)) * ch;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg", role: "img", "aria-label": "Kurva penolakan cakupan vs akurasi" });

  // Grid
  for (let a = 0.75; a <= 1.001; a += 0.05) {
    const y = yOf(a);
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#dbe7ec", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", class: "axis-txt" }, `${Math.round(a * 100)}%`));
  }
  for (let c = 0; c <= 1.001; c += 0.2) {
    const x = xOf(c);
    svg.appendChild(svgEl("line", { x1: x, y1: padT, x2: x, y2: H - padB, stroke: "#dbe7ec", "stroke-dasharray": "3 3" }));
    svg.appendChild(svgEl("text", { x, y: H - padB + 16, "text-anchor": "middle", class: "axis-txt" }, `${Math.round(c * 100)}%`));
  }
  svg.appendChild(svgEl("text", { x: padL + cw / 2, y: H - 6, "text-anchor": "middle", class: "axis-title" }, "Cakupan prediksi yang dijawab (%)"));
  svg.appendChild(svgEl("text", { x: 16, y: padT + ch / 2, "text-anchor": "middle", transform: `rotate(-90 16 ${padT + ch / 2})`, class: "axis-title" }, "Akurasi (%)"));

  // Curve path
  const d = valid.map((p, idx) => `${idx === 0 ? "M" : "L"} ${xOf(p.coverage).toFixed(1)} ${yOf(p.accuracy_on_answered).toFixed(1)}`).join(" ");
  svg.appendChild(svgEl("path", { d, fill: "none", stroke: "#006663", "stroke-width": 2.8 }));

  // Interactive dots
  valid.forEach((p) => {
    const isActive = Math.abs(p.threshold - activeThreshold) < 0.001;
    const cx = xOf(p.coverage);
    const cy = yOf(p.accuracy_on_answered);
    if (isActive) {
      svg.appendChild(svgEl("line", { x1: cx, y1: padT, x2: cx, y2: H - padB, stroke: "#006663", "stroke-dasharray": "4 3", opacity: 0.55 }));
      svg.appendChild(svgEl("circle", { cx, cy, r: 9, fill: "#006663", opacity: 0.2 }));
    }
    const dot = svgEl("circle", {
      cx,
      cy,
      r: isActive ? 5.5 : 4,
      fill: isActive ? "#006663" : "#fff",
      stroke: "#006663",
      "stroke-width": 2,
      class: "clickable-dot",
    });
    const describe = () => {
      get("tip-abstention").textContent =
        `Ambang ${Math.round(p.threshold * 100)}%: menjawab ${num.format(p.answered)} baris (${pct.format(p.coverage)}) dengan akurasi ${pct.format(p.accuracy_on_answered)}, menolak ${num.format(p.abstained)} baris.`;
    };
    dot.addEventListener("mouseenter", describe);
    dot.addEventListener("click", () => {
      setThreshold(p.threshold);
      describe();
    });
    svg.appendChild(dot);
  });

  host.replaceChildren(svg);
}

function renderHeatmap(confusion) {
  const host = get("chart-heatmap");
  const labels = confusion.labels;
  const matrix = confusion.matrix;
  const totals = confusion.row_totals;
  const n = labels.length;
  const cell = 30;
  const padL = 175;
  const padT = 18;
  const padB = 138;
  const W = padL + n * cell + 24;
  const H = padT + n * cell + padB;
  const maxVal = Math.max(...matrix.flat(), 1);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg heatmap-svg", role: "img", "aria-label": "Matriks kebingungan 12 kategori terbesar" });

  for (let r = 0; r < n; r++) {
    svg.appendChild(svgEl("text", { x: padL - 8, y: padT + r * cell + cell / 2 + 4, "text-anchor": "end", class: "axis-txt" }, labels[r]));
    for (let c = 0; c < n; c++) {
      const v = matrix[r][c];
      const intensity = Math.pow(v / maxVal, 0.45);
      const shade = Math.round(248 - intensity * 215);
      const fill = r === c ? `rgb(${Math.round(235 - intensity * 215)}, ${Math.round(246 - intensity * 144)}, ${Math.round(245 - intensity * 146)})` : `rgb(${shade}, ${shade}, ${shade})`;
      const rect = svgEl("rect", {
        x: padL + c * cell,
        y: padT + r * cell,
        width: cell - 1,
        height: cell - 1,
        fill,
        stroke: "#e1ecef",
        class: "heat-cell",
      });
      rect.addEventListener("mouseenter", () => {
        const share = totals[r] ? pct.format(v / totals[r]) : "0%";
        get("tip-heatmap").textContent =
          `Acuan: ${labels[r]} → Prediksi: ${labels[c]} · ${num.format(v)} baris (${share} dari ${num.format(totals[r])} baris acuan).`;
      });
      svg.appendChild(rect);
      if (v >= 80) {
        svg.appendChild(
          svgEl(
            "text",
            {
              x: padL + c * cell + cell / 2,
              y: padT + r * cell + cell / 2 + 3,
              "text-anchor": "middle",
              class: "cell-num",
              fill: intensity > 0.55 ? "#fff" : "#142d3d",
            },
            String(v)
          )
        );
      }
    }
  }
  for (let c = 0; c < n; c++) {
    const tx = padL + c * cell + cell / 2;
    const ty = padT + n * cell + 8;
    svg.appendChild(svgEl("text", { x: tx, y: ty, "text-anchor": "end", transform: `rotate(-55 ${tx} ${ty})`, class: "axis-txt" }, labels[c]));
  }
  host.replaceChildren(svg);
}

function renderErrorPanel(diff) {
  const host = get("chart-errors");
  const left = document.createElement("div");
  left.className = "error-box";
  left.innerHTML = `<h4>Perubahan prediksi Minggu 11 → Minggu 12</h4>`;

  const items = [
    { label: "Sama-sama benar", val: diff.both_right, color: "#496573" },
    { label: "Diperbaiki di W12 (+)", val: diff.fixed_in_week12, color: "#006663" },
    { label: "Turun di W12 (−)", val: diff.regressed_in_week12, color: "#b85d19" },
    { label: "Sama-sama salah", val: diff.both_wrong, color: "#93aab5" },
  ];
  const maxV = Math.max(...items.map((x) => x.val));
  items.forEach((it) => {
    const row = document.createElement("div");
    row.className = "mini-bar-row";
    row.innerHTML = `<span>${it.label}</span><strong>${num.format(it.val)}</strong><div class="mini-track"><div class="mini-fill" style="width:${(it.val / maxV) * 100}%;background:${it.color}"></div></div>`;
    row.addEventListener("mouseenter", () => {
      get("tip-errors").textContent = `${it.label}: ${num.format(it.val)} baris validasi (keuntungan bersih: +${num.format(diff.net_correct_gain)} prediksi benar; over-prediksi refugee_housing turun ${num.format(diff.w11_refugee_housing_preds)} → ${num.format(diff.w12_refugee_housing_preds)}).`;
    });
    left.appendChild(row);
  });

  const right = document.createElement("div");
  right.className = "error-box";
  right.innerHTML = `<h4>Pasangan OSM yang paling sering masih tertukar (B2)</h4>`;
  const ul = document.createElement("ol");
  ul.className = "confused-list";
  diff.top10_remaining_confused_pairs.slice(0, 6).forEach((p) => {
    const li = document.createElement("li");
    li.innerHTML = `<span><code>${p.reference}</code> → <code>${p.prediction}</code></span><strong>${num.format(p.count)}</strong>`;
    ul.appendChild(li);
  });
  right.appendChild(ul);

  host.replaceChildren(left, right);
}

function updateThresholdUI() {
  get("threshold").value = activeThreshold.toFixed(2);
  get("threshold-value").textContent = `${Math.round(activeThreshold * 100)}%`;

  if (chartsState) {
    const pt = chartsState.abstention.find((p) => Math.abs(p.threshold - activeThreshold) < 0.001);
    if (pt && pt.accuracy_on_answered !== null) {
      get("kpi-abst").textContent = pct.format(pt.accuracy_on_answered);
      get("kpi-abst-detail").textContent = `Cakupan ${pct.format(pt.coverage)} pada ambang ${Math.round(activeThreshold * 100)}%`;
      get("slider-live-stats").textContent =
        `Ambang ${Math.round(activeThreshold * 100)}%: menjawab ${pct.format(pt.coverage)} nama validasi dengan akurasi ${pct.format(pt.accuracy_on_answered)} (${num.format(pt.abstained)} nama ditandai ragu).`;
    }
    renderAbstentionChart(chartsState.abstention);
  }
  if (lastPrediction) renderPrediction(lastPrediction);
}

function setThreshold(val) {
  activeThreshold = Math.round(val * 20) / 20;
  updateThresholdUI();
}

function renderPrediction(result) {
  lastPrediction = result;
  get("result-name").textContent = `${result.name} (${result.active_features} fitur aktif)`;
  const topScore = result.top[0]?.score ?? 0;
  const badge = get("decision-badge");
  badge.hidden = false;
  if (topScore >= activeThreshold) {
    badge.className = "badge badge-ok";
    badge.textContent = "Dijawab otomatis";
  } else {
    badge.className = "badge badge-abstain";
    badge.textContent = "Tidak dapat ditentukan";
  }

  const rows = result.top.map(({ label, score }) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    const value = document.createElement("strong");
    const bar = document.createElement("progress");
    name.textContent = label;
    value.textContent = pct.format(score);
    bar.value = score;
    bar.max = 1;
    row.append(name, value, bar);
    return row;
  });
  get("predictions").replaceChildren(...rows);
  get("rule-label").textContent = result.rule.label;
  get("rule-detail").textContent = result.rule.keyword
    ? `Kata kunci cocok: "${result.rule.keyword}"`
    : "Tidak ada kata kunci cocok → menggunakan kategori cadangan (place_of_worship).";
  get("feature-note").hidden = result.has_features;
  get("empty").hidden = true;
  get("result").hidden = false;
  get("nominatim-btn").disabled = false;
  if (result.map_search) {
    renderMapSearch(result.map_search, result.top[0]?.label || "");
  }
}

async function init() {
  try {
    const [summary, charts] = await Promise.all([fetchJson("/api/summary"), fetchJson("/api/charts")]);
    chartsState = charts;

    const w11 = summary.baselines.week11_logreg_balanced;
    const dAcc = (summary.model.accuracy - w11.accuracy) * 100;
    const dF1 = summary.model.macro_f1 - w11.macro_f1;

    get("kpi-acc").textContent = pct.format(summary.model.accuracy);
    get("kpi-acc-delta").textContent = `+${dAcc.toFixed(2)}% dari Minggu 11`;
    get("kpi-f1").textContent = dec.format(summary.model.macro_f1);
    get("kpi-f1-delta").textContent = `+${dF1.toFixed(4)} dari Minggu 11`;
    get("kpi-conv").textContent = summary.converged ? "Konvergen (Ya)" : "Belum konvergen";
    get("kpi-runtime").textContent = `${summary.model.fit_seconds.toFixed(1)} dtk · RAM ${summary.peak_task_ram_gib} GiB`;
    get("run-summary").textContent = `${num.format(summary.val_rows)} nama validasi · ${num.format(summary.classes)} kategori · ${summary.run_id} (test.csv belum disentuh)`;

    const models = getAllModels(charts);
    renderTable(models);
    renderBarChart(models);
    renderHeatmap(charts.confusion);
    renderErrorPanel(charts.error_diff);
    updateThresholdUI();
  } catch {
    get("run-summary").textContent = "Gagal memuat data dasbor. Pastikan server Python masih berjalan.";
  }
}

const form = get("predict-form");
const input = get("name");
const exampleButtons = [...document.querySelectorAll("[data-example]")];
let inFlight = false;

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (inFlight) return;
  const name = input.value.trim();
  if (!name) {
    get("status").textContent = "Masukkan nama tempat.";
    input.focus();
    return;
  }
  inFlight = true;
  get("submit").disabled = true;
  exampleButtons.forEach((b) => (b.disabled = true));
  get("status").textContent = "Memproses…";
  try {
    const result = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    renderPrediction(result);
    get("status").textContent = "";
  } catch (error) {
    get("status").textContent = error.message;
  } finally {
    inFlight = false;
    get("submit").disabled = false;
    exampleButtons.forEach((b) => (b.disabled = false));
  }
});

exampleButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    input.value = btn.dataset.example;
    form.requestSubmit();
  });
});

get("threshold").addEventListener("input", (e) => {
  setThreshold(parseFloat(e.target.value));
});

document.querySelectorAll(".seg").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    barMetricMode = btn.dataset.metric;
    if (chartsState) renderBarChart(getAllModels(chartsState));
  });
});

get("nominatim-btn").addEventListener("click", async () => {
  const q = (lastPrediction?.name || input.value).trim();
  if (!q) return;
  const btn = get("nominatim-btn");
  btn.disabled = true;
  get("map-status").textContent = `Mencari "${q}" secara langsung di OpenStreetMap Nominatim…`;
  try {
    const res = await fetchJson(`/api/nominatim?q=${encodeURIComponent(q)}`);
    renderMapSearch(res, lastPrediction?.top?.[0]?.label || "");
  } catch (err) {
    get("map-status").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});

initMap();
init();
