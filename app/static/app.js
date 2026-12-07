"use strict";

const CLUSTER_COLORS = {
  1: "#D97706",
  2: "#1E40AF",
  3: "#0F766E",
  4: "#7C3AED",
  5: "#BE123C",
  6: "#0369A1",
  [-1]: "#64748B",
};

const TAB_HEADERS = {
  overview: [
    "Ringkasan Eksekutif & Kerangka Analisis",
    "Pemetaan kemiskinan, pendidikan, dan ketenagakerjaan 514 kabupaten/kota tahun 2025",
  ],
  eda: [
    "Kualitas Data & Eksplorasi Indikator (EDA)",
    "Rekonsiliasi 26 Duplikasi Pemekaran Papua, 7 Penyeragaman Nama, Audit Korelasi, & Deteksi Nilai Ekstrem",
  ],
  modeling: [
    "Eksplorasi Model & Penyetelan Parameter",
    "Komputasi Real-Time Multi-Algoritma pada 6 Fitur Terstandardisasi (Tahun 2025)",
  ],
  comparison: [
    "Komparasi Lintas Paradigma & Evaluasi Model",
    "Perbandingan Kinerja Partisi Keras (K-Means, Ward), Kepadatan (DBSCAN, OPTICS, Multistage), & Fuzzy/Possibilistic",
  ],
  profiles: [
    "Profil Substantif, Ketidakpastian, & Batasan Wilayah",
    "Interpretasi Kontekstual Berbasis Satuan Asli, Wilayah Transisional/Ekstrem, & Ruang Lingkup Kesimpulan",
  ],
};

const state = {
  bootstrap: null,
  analysis: null,
  activeTab: "overview",
  activeDiag: "k_sweep",
  searchText: "",
  profSearchText: "",
};

const el = (id) => document.getElementById(id);

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return Number(val).toLocaleString("id-ID", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtInt(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return Number(val).toLocaleString("id-ID", { maximumFractionDigits: 0 });
}

function setStatus(text, loading = false) {
  const pill = el("api-status");
  pill.textContent = text;
  pill.classList.toggle("loading", loading);
}

function getQueryParams() {
  return new URLSearchParams({
    method: el("ctrl-method").value,
    k: el("ctrl-k").value,
    w: el("ctrl-w").value,
    eps: el("ctrl-eps").value,
    min_samples: el("ctrl-minpts").value,
    province: el("ctrl-province").value,
    status: el("ctrl-status").value,
  });
}

function syncControlVisibility() {
  const m = el("ctrl-method").value;
  el("wrap-k").hidden = !["fcm", "fpcm", "pcm", "kmeans", "ward"].includes(m);
  el("wrap-w").hidden = !["fcm", "fpcm", "pcm"].includes(m);
  el("wrap-eps").hidden = !["dbscan", "multistage"].includes(m);
  el("wrap-minpts").hidden = !["dbscan", "optics", "multistage"].includes(m);
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  const [title, sub] = TAB_HEADERS[tabName];
  el("header-title").textContent = title;
  el("header-sub").textContent = sub;
  renderActiveTabCharts();
}

function renderActiveTabCharts() {
  if (!state.bootstrap || !state.analysis) return;
  if (state.activeTab === "overview") {
    renderOverviewRegionalChart();
  } else if (state.activeTab === "eda") {
    renderEdaDistribution();
    renderCorrelationHeatmap();
  } else if (state.activeTab === "modeling") {
    renderPcaScatter();
    renderValidationBars();
    renderDiagnosticChart();
  } else if (state.activeTab === "comparison") {
    renderOpticsChart();
  } else if (state.activeTab === "profiles") {
    renderProfileZChart();
  }
}

/* ---------- TAB 1: OVERVIEW VISUALS ---------- */
const PROVINCE_TO_CORRIDOR = {
  "Aceh": "Sumatera", "Sumatera Utara": "Sumatera", "Sumatera Barat": "Sumatera",
  "Riau": "Sumatera", "Kepulauan Riau": "Sumatera", "Jambi": "Sumatera",
  "Sumatera Selatan": "Sumatera", "Kep. Bangka Belitung": "Sumatera",
  "Bengkulu": "Sumatera", "Lampung": "Sumatera",
  "Dki Jakarta": "Jawa", "Jawa Barat": "Jawa", "Banten": "Jawa",
  "Jawa Tengah": "Jawa", "D I Yogyakarta": "Jawa", "Jawa Timur": "Jawa",
  "Bali": "Bali & Nusra", "Nusa Tenggara Barat": "Bali & Nusra", "Nusa Tenggara Timur": "Bali & Nusra",
  "Kalimantan Barat": "Kalimantan", "Kalimantan Tengah": "Kalimantan",
  "Kalimantan Selatan": "Kalimantan", "Kalimantan Timur": "Kalimantan", "Kalimantan Utara": "Kalimantan",
  "Sulawesi Utara": "Sulawesi", "Gorontalo": "Sulawesi", "Sulawesi Tengah": "Sulawesi",
  "Sulawesi Barat": "Sulawesi", "Sulawesi Selatan": "Sulawesi", "Sulawesi Tenggara": "Sulawesi",
  "Maluku": "Maluku & Papua", "Maluku Utara": "Maluku & Papua",
  "Papua": "Maluku & Papua", "Papua Barat": "Maluku & Papua",
  "Papua Barat Daya": "Maluku & Papua", "Papua Selatan": "Maluku & Papua",
  "Papua Tengah": "Maluku & Papua", "Papua Pegunungan": "Maluku & Papua",
};

function renderOverviewRegionalChart() {
  const regions = state.analysis.regions;
  const corridors = ["Maluku & Papua", "Bali & Nusra", "Sulawesi", "Sumatera", "Kalimantan", "Jawa"];
  const counts = {};
  corridors.forEach((c) => {
    counts[c] = { 1: 0, 2: 0, 3: 0, total: 0 };
  });

  regions.forEach((r) => {
    const cor = PROVINCE_TO_CORRIDOR[r.provinsi] || "Lainnya";
    if (!counts[cor]) counts[cor] = { 1: 0, 2: 0, 3: 0, total: 0 };
    counts[cor][r.cluster_fcm] = (counts[cor][r.cluster_fcm] || 0) + 1;
    counts[cor].total += 1;
  });

  const ordered = [...corridors].reverse();
  const traces = [1, 2, 3].map((cl) => {
    const pcts = ordered.map((c) => (counts[c].total > 0 ? (counts[c][cl] / counts[c].total) * 100 : 0));
    return {
      y: ordered,
      x: pcts,
      text: pcts.map((v) => (v >= 12 ? `${v.toFixed(1)}%` : "")),
      textposition: "inside",
      insidetextanchor: "middle",
      textfont: { color: "#FFFFFF", size: 10.5 },
      customdata: ordered.map((c) => `${counts[c][cl]} dari ${counts[c].total} kab/kota`),
      type: "bar",
      orientation: "h",
      name: `Tipologi ${cl}`,
      marker: { color: CLUSTER_COLORS[cl] },
      hovertemplate: "%{y} — Tipologi " + cl + ": %{x:.1f}% (%{customdata})<extra></extra>",
    };
  });

  Plotly.newPlot(
    "chart-ov-regions",
    traces,
    {
      barmode: "stack",
      margin: { t: 38, r: 16, b: 48, l: 120 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: "Proporsi Wilayah (%)" }, range: [0, 100], gridcolor: "#E2E8F0" },
      yaxis: { automargin: true, ticks: "outside", ticklen: 8, tickcolor: "rgba(0,0,0,0)" },
      legend: { orientation: "h", y: 1.16, x: 0, traceorder: "normal" },
    },
    { responsive: true, displayModeBar: false }
  );
}

/* ---------- TAB 2: EDA ---------- */
function initEdaTab() {
  const b = state.bootstrap;
  const varSel = el("eda-var-select");
  varSel.innerHTML = "";
  b.all_numeric_columns.forEach((col) => {
    const opt = document.createElement("option");
    opt.value = col;
    opt.textContent = `${b.column_labels[col]} (${b.column_units[col]})`;
    varSel.appendChild(opt);
  });

  const edaProvSel = el("eda-province-select");
  b.provinces.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p;
    opt.textContent = p;
    edaProvSel.appendChild(opt);
  });

  const tbody = document.querySelector("#table-eda-stats tbody");
  const stats = b.audit_summary.eda.descriptive_stats;
  tbody.innerHTML = b.all_numeric_columns
    .map((col) => {
      const s = stats[col];
      return `<tr>
        <td><b>${b.column_labels[col]}</b><br><span style="color:#64748B;font-size:11px;">${b.column_units[col]}</span></td>
        <td class="num">${fmtNum(s.mean, 2)}</td>
        <td class="num">${fmtNum(s.median, 2)}</td>
        <td class="num">${fmtNum(s.std, 2)}</td>
        <td class="num">${fmtNum(s.min, 2)}</td>
        <td class="num">${fmtNum(s.max, 2)}</td>
        <td class="num">${fmtNum(s.skewness, 2)}</td>
      </tr>`;
    })
    .join("");
}

function renderEdaDistribution() {
  const b = state.bootstrap;
  const col = el("eda-var-select").value;
  const prov = el("eda-province-select").value;
  const subset = prov === "ALL" ? state.analysis.regions : state.analysis.regions.filter((r) => r.provinsi === prov);
  const vals = subset.map((r) => r[col]);
  const sortedVals = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(sortedVals.length / 2);
  const localMedian = sortedVals.length % 2 !== 0 ? sortedVals[mid] : (sortedVals[mid - 1] + sortedVals[mid]) / 2;
  const localMin = Math.min(...vals);
  const localMax = Math.max(...vals);
  const natStats = b.audit_summary.eda.descriptive_stats[col];

  el("eda-dist-sub").textContent =
    prov === "ALL"
      ? `Distribusi nasional (514 kab/kota) dengan garis median`
      : `Provinsi ${prov} (${vals.length} kab/kota) dibandingkan median lokal & nasional`;

  Plotly.newPlot(
    "chart-eda-dist",
    [
      {
        x: vals,
        type: "histogram",
        nbinsx: prov === "ALL" ? 28 : Math.min(12, Math.max(5, vals.length)),
        marker: { color: "#1E40AF", line: { color: "#FFFFFF", width: 0.7 } },
        name: "Kab/Kota",
      },
    ],
    {
      margin: { t: 24, r: 16, b: 46, l: 48 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: `${b.column_labels[col]} (${b.column_units[col]})` }, gridcolor: "#E2E8F0" },
      yaxis: { title: { text: "Jumlah Kab/Kota" }, gridcolor: "#E2E8F0", rangemode: "tozero" },
      shapes: [
        {
          type: "line",
          x0: localMedian,
          x1: localMedian,
          y0: 0,
          y1: 1,
          yref: "paper",
          line: { color: "#D97706", width: 2, dash: "dash" },
        },
      ],
      annotations: [
        {
          x: localMedian,
          y: 0.96,
          yref: "paper",
          text: `Median: ${fmtNum(localMedian, 2)}`,
          showarrow: false,
          xanchor: "left",
          bgcolor: "#FFFBEB",
          font: { size: 11, color: "#92400E" },
        },
      ],
    },
    { responsive: true, displayModeBar: false }
  );

  const isFeature = b.feature_columns.includes(col);
  el("eda-var-note").innerHTML = `<b>Peran:</b> ${
    isFeature ? "Fitur Jarak" : "Variabel Profiling"
  } &bull; Rentang pilihan: <b>${fmtNum(localMin, 2)}</b> s.d. <b>${fmtNum(localMax, 2)}</b> (${
    b.column_units[col]
  }) &bull; Median Nasional: <b>${fmtNum(natStats.median, 2)}</b>.`;
}

function renderCorrelationHeatmap() {
  const c = state.bootstrap.correlation_8vars;
  const shortLabels = ["P0", "GK", "RLS", "HLS", "TPT", "TPAK-P", "P1 (Konteks)", "IPM (Konteks)"];
  Plotly.newPlot(
    "chart-eda-corr",
    [
      {
        z: c.matrix,
        x: shortLabels,
        y: shortLabels,
        type: "heatmap",
        zmin: -1,
        zmax: 1,
        colorscale: "RdBu",
        reversescale: true,
        texttemplate: "%{z:.2f}",
        hovertemplate: "%{y} vs %{x}: r = %{z:.4f}<extra></extra>",
      },
    ],
    {
      margin: { t: 18, r: 16, b: 68, l: 92 },
      paper_bgcolor: "#FFFFFF",
      yaxis: { autorange: "reversed" },
    },
    { responsive: true, displayModeBar: false }
  );
}

/* ---------- TAB 3: MODELING ---------- */
function updateModelingKpis() {
  const a = state.analysis;
  const s = a.summary;
  const fCount = a.filtered_regions.length;
  el("kpi-count").textContent = fmtInt(fCount);
  el("kpi-count-note").textContent =
    a.filter_meta.province === "ALL"
      ? `Dari total ${s.n_total} kab/kota di ${s.n_provinces} provinsi`
      : `Provinsi ${a.filter_meta.province} (dari ${s.n_total} nasional)`;

  el("kpi-clusters").textContent = `K = ${s.n_clusters}`;
  const iterStr = s.n_iter ? ` | ${s.n_iter} iterasi` : "";
  el("kpi-clusters-note").textContent = `${a.params.method_label}${iterStr}`;

  el("kpi-sil").textContent = s.silhouette !== null ? fmtNum(s.silhouette, 4) : "N/A";
  const fInd = s.fuzzy_indices;
  el("kpi-sil-note").textContent =
    fInd.MPC !== null
      ? `MPC: ${fmtNum(fInd.MPC, 4)} | PCI: ${fmtNum(fInd.PCI, 4)} | DBI: ${fmtNum(s.davies_bouldin, 4)}`
      : `DBI: ${fmtNum(s.davies_bouldin, 4)} | BSS/TSS: ${fmtNum(s.bss_tss_ratio, 4)} | Noise: ${fmtNum(s.noise_pct, 2)}%`;

  el("kpi-uncert").textContent = `${s.n_transitional} / ${s.n_dbscan_noise}`;
  el("kpi-uncert-note").textContent = `${s.n_transitional} transisional (U < 0,65) • ${s.n_dbscan_noise} ekstrem DBSCAN (ε=${a.params.eps})`;
  el("badge-active-method").textContent = a.params.method.toUpperCase();

  el("modeling-takeaway").innerHTML = `<b>Catatan Evaluasi:</b> Kesesuaian label dominan K-Means vs FCM saat ini <b>${fmtNum(
    s.agreement_kmeans_fcm_pct,
    2
  )}%</b>. Nilai Silhouette moderat (~0,29) menandakan struktur wilayah berupa kontinum sehingga derajat keanggotaan <i>fuzzy</i> dan deteksi <i>noise</i> melengkapi partisi keras.`;
}

function renderPcaScatter() {
  const a = state.analysis;
  const pcaVar = state.bootstrap.pca_var_ratio;
  const regions = a.filtered_regions;

  const groups = {};
  regions.forEach((r) => {
    const cl = r.cluster_active;
    if (!groups[cl]) groups[cl] = [];
    groups[cl].push(r);
  });

  const traces = Object.keys(groups)
    .map(Number)
    .sort((x, y) => x - y)
    .map((cl) => {
      const pts = groups[cl];
      const name = cl === -1 ? `Noise (-1) [${pts.length}]` : `Cluster ${cl} [${pts.length}]`;
      return {
        x: pts.map((p) => p.pca_1),
        y: pts.map((p) => p.pca_2),
        mode: "markers",
        type: "scatter",
        name,
        text: pts.map(
          (p) =>
            `<b>${p.kab_kota}</b> (${p.provinsi})<br>P0: ${p.p0_persen_miskin}% | IPM: ${p.ipm}<br>Max U (FCM): ${p.max_u_fcm} | Max T (PCM): ${p.max_t_pcm}`
        ),
        hovertemplate: "%{text}<extra></extra>",
        marker: {
          size: 7.5,
          color: CLUSTER_COLORS[cl] || "#334155",
          opacity: 0.84,
          line: { color: "#FFFFFF", width: 0.7 },
        },
      };
    });

  const transPts = regions.filter((r) => r.is_transitional);
  if (transPts.length > 0) {
    traces.push({
      x: transPts.map((p) => p.pca_1),
      y: transPts.map((p) => p.pca_2),
      mode: "markers",
      type: "scatter",
      name: `Transisional U<0,65 [${transPts.length}]`,
      text: transPts.map(
        (p) =>
          `<b>${p.kab_kota}</b> (Transisional)<br>U = [${p.u_vector.join(", ")}]<br>Max T (PCM): ${p.max_t_pcm}`
      ),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: 11,
        color: "rgba(0,0,0,0)",
        line: { color: "#0F172A", width: 1.6 },
      },
    });
  }

  Plotly.newPlot(
    "chart-pca",
    traces,
    {
      margin: { t: 40, r: 18, b: 54, l: 60 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: `PC1 (${(pcaVar[0] * 100).toFixed(2)}% variasi)` }, gridcolor: "#E2E8F0", zerolinecolor: "#CBD5E1" },
      yaxis: { title: { text: `PC2 (${(pcaVar[1] * 100).toFixed(2)}% variasi)` }, gridcolor: "#E2E8F0", zerolinecolor: "#CBD5E1" },
      legend: { orientation: "h", y: 1.14, x: 0 },
    },
    { responsive: true, displayModeBar: false }
  );

  el("pca-note").innerHTML = `<b>Catatan Skala &amp; Keterbatasan:</b> Proyeksi PCA 2D mencakup <b>${(
    (pcaVar[0] + pcaVar[1]) *
    100
  ).toFixed(2)}%</b> variasi total; seluruh algoritma dihitung pada ruang Z-score 6 dimensi penuh.`;
}

function renderValidationBars() {
  const bars = state.analysis.validation_bars.filter((b) => b.silhouette !== null);
  Plotly.newPlot(
    "chart-val-bars",
    [
      {
        y: bars.map((b) => b.label).reverse(),
        x: bars.map((b) => b.silhouette).reverse(),
        type: "bar",
        orientation: "h",
        marker: { color: "#1E40AF" },
        text: bars.map((b) => fmtNum(b.silhouette, 4)).reverse(),
        textposition: "outside",
        hovertemplate: "%{y}<br>Silhouette: %{x:.4f}<extra></extra>",
      },
    ],
    {
      margin: { t: 12, r: 44, b: 42, l: 138 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: "Silhouette (Mulai dari 0)" }, range: [0, 0.45], gridcolor: "#E2E8F0" },
      yaxis: { automargin: true },
    },
    { responsive: true, displayModeBar: false }
  );
}

function renderDiagnosticChart() {
  const b = state.bootstrap;
  const diag = state.activeDiag;

  if (diag === "k_sweep") {
    const km = b.sweep_k.filter((r) => r.Metode === "K-Means");
    const ward = b.sweep_k.filter((r) => r.Metode === "Agglomerative (Ward)");
    Plotly.newPlot(
      "chart-diag",
      [
        {
          x: km.map((r) => r.K),
          y: km.map((r) => r.silhouette),
          name: "Silhouette K-Means",
          type: "scatter",
          mode: "lines+markers",
          line: { color: "#1E40AF", width: 2.5 },
        },
        {
          x: ward.map((r) => r.K),
          y: ward.map((r) => r.silhouette),
          name: "Silhouette Ward",
          type: "scatter",
          mode: "lines+markers",
          line: { color: "#0F766E", width: 2.5 },
        },
        {
          x: km.map((r) => r.K),
          y: km.map((r) => r.Inertia),
          name: "Inertia K-Means (Elbow)",
          yaxis: "y2",
          type: "scatter",
          mode: "lines+markers",
          line: { color: "#D97706", width: 2, dash: "dot" },
        },
      ],
      {
        margin: { t: 24, r: 64, b: 44, l: 54 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        xaxis: { title: { text: "Jumlah Cluster (K)" }, dtick: 1, gridcolor: "#E2E8F0" },
        yaxis: { title: { text: "Silhouette (0–0,4)" }, range: [0, 0.4], gridcolor: "#E2E8F0" },
        yaxis2: { title: { text: "Inertia (SSE)" }, overlaying: "y", side: "right", showgrid: false },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );
  } else if (diag === "k_dist") {
    const kd = state.analysis.k_dist;
    Plotly.newPlot(
      "chart-diag",
      [
        {
          x: kd.map((_, i) => i + 1),
          y: kd,
          type: "scatter",
          mode: "lines",
          name: `Jarak tetangga ke-${state.analysis.params.min_samples}`,
          line: { color: "#1E40AF", width: 2.2 },
        },
      ],
      {
        margin: { t: 24, r: 20, b: 44, l: 54 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        xaxis: { title: { text: "Urutan Kabupaten/Kota (514 wilayah)" }, gridcolor: "#E2E8F0" },
        yaxis: { title: { text: "Jarak k-NN (Z-score)" }, rangemode: "tozero", gridcolor: "#E2E8F0" },
        shapes: [
          {
            type: "line",
            x0: 0,
            x1: kd.length,
            y0: state.analysis.params.eps,
            y1: state.analysis.params.eps,
            line: { color: "#D97706", width: 2, dash: "dash" },
          },
        ],
      },
      { responsive: true, displayModeBar: false }
    );
  } else if (diag === "w_sweep") {
    const ws = b.sweep_w;
    Plotly.newPlot(
      "chart-diag",
      [
        { x: ws.map((r) => r.w), y: ws.map((r) => r.MPC), name: "MPC (makin tinggi makin tegas)", mode: "lines+markers", line: { color: "#1E40AF", width: 2.5 } },
        { x: ws.map((r) => r.w), y: ws.map((r) => r.PCI), name: "PCI", mode: "lines+markers", line: { color: "#0F766E", width: 2.5 } },
        { x: ws.map((r) => r.w), y: ws.map((r) => r.PEI), name: "PEI (makin rendah makin tegas)", mode: "lines+markers", line: { color: "#D97706", width: 2.5 } },
      ],
      {
        margin: { t: 24, r: 20, b: 44, l: 54 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        xaxis: { title: { text: "Parameter Fuzzifier (w)" }, gridcolor: "#E2E8F0" },
        yaxis: { title: { text: "Nilai Indeks Validasi Fuzzy" }, range: [0, 1.05], gridcolor: "#E2E8F0" },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );
  } else if (diag === "conv") {
    const cv = b.curves;
    Plotly.newPlot(
      "chart-diag",
      [
        { x: cv.fcm_obj.map((_, i) => i + 1), y: cv.fcm_obj, name: "FCM", mode: "lines", line: { color: "#1E40AF", width: 2.4 } },
        { x: cv.fpcm_obj.map((_, i) => i + 1), y: cv.fpcm_obj, name: "FPCM", mode: "lines", line: { color: "#0F766E", width: 2.4, dash: "dash" } },
        { x: cv.pcm_obj.map((_, i) => i + 1), y: cv.pcm_obj, name: "PCM", mode: "lines", line: { color: "#D97706", width: 2 } },
      ],
      {
        margin: { t: 24, r: 20, b: 44, l: 58 },
        paper_bgcolor: "#FFFFFF",
        plot_bgcolor: "#FFFFFF",
        xaxis: { title: { text: "Iterasi" }, gridcolor: "#E2E8F0" },
        yaxis: { title: { text: "Nilai Fungsi Objektif" }, gridcolor: "#E2E8F0" },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displayModeBar: false }
    );
  }
}

function buildStatusBadges(r) {
  const cl = r.cluster_active;
  const clBadge =
    cl === -1
      ? '<span class="badge badge-noise">Noise (-1)</span>'
      : `<span class="badge badge-c${cl}">Cluster ${cl}</span>`;
  const transBadge = r.is_transitional ? ' <span class="badge badge-trans">Transisional</span>' : "";
  const noiseBadge = cl !== -1 && r.is_noise ? ' <span class="badge badge-noise">Ekstrem (-1)</span>' : "";
  return `${clBadge}${transBadge}${noiseBadge}`;
}

function renderRegionsTable() {
  const term = state.searchText.trim().toLowerCase();
  const rows = state.analysis.filtered_regions.filter(
    (r) => !term || r.kab_kota.toLowerCase().includes(term) || r.provinsi.toLowerCase().includes(term)
  );
  const shown = rows.slice(0, 150);

  const tbody = document.querySelector("#table-regions tbody");
  tbody.innerHTML = shown
    .map(
      (r) => `<tr class="clickable-row" data-kab="${r.kab_kota}">
        <td><b>${r.kab_kota}</b></td>
        <td style="color:#475569;">${r.provinsi}</td>
        <td class="num">${fmtNum(r.p0_persen_miskin, 2)}</td>
        <td class="num">${fmtInt(r.garis_kemiskinan)}</td>
        <td class="num">${fmtNum(r.rls_tahun, 2)}</td>
        <td class="num">${fmtNum(r.tpt_persen, 2)}</td>
        <td class="num">${fmtNum(r.ipm, 2)}</td>
        <td class="num">${fmtNum(r.max_u_fcm, 3)}</td>
        <td class="num">${fmtNum(r.max_t_pcm, 3)}</td>
        <td>${buildStatusBadges(r)}</td>
      </tr>`
    )
    .join("");

  el("table-regions-foot").textContent =
    rows.length > shown.length
      ? `Menampilkan ${shown.length} dari ${rows.length} wilayah yang cocok (gunakan pencarian atau filter provinsi untuk mempersempit).`
      : `Menampilkan seluruh ${rows.length} wilayah yang cocok.`;

  tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
    tr.addEventListener("click", () => openRegionModal(tr.dataset.kab));
  });
}

function openRegionModal(kabName) {
  const region = state.analysis.regions.find((r) => r.kab_kota === kabName);
  if (!region) return;
  const b = state.bootstrap;

  el("modal-title").textContent = region.kab_kota;
  el("modal-sub").textContent = `Provinsi ${region.provinsi} • Cluster Aktif: ${
    region.cluster_active === -1 ? "Noise (-1)" : "Cluster " + region.cluster_active
  }`;

  const uRows = region.u_vector
    .map((u, idx) => `<tr><td>Cluster ${idx + 1}</td><td class="num">${fmtNum(u, 4)}</td><td class="num">${fmtNum(region.t_vector[idx], 4)}</td></tr>`)
    .join("");

  const featRows = b.all_numeric_columns
    .map((col) => {
      const z = region.z_features[col];
      const zStr = z !== undefined ? fmtNum(z, 3) : "— (Variabel Profiling)";
      return `<tr><td>${b.column_labels[col]}</td><td class="num">${fmtNum(region[col], 2)} ${b.column_units[col]}</td><td class="num">${zStr}</td></tr>`;
    })
    .join("");

  el("modal-body").innerHTML = `
    <div class="callout-info">
      Status FCM: <b>${region.is_transitional ? "Wilayah Transisional (Max U < 0,65)" : "Keanggotaan Tegas"}</b> &bull;
      Status DBSCAN (ε=${state.analysis.params.eps}): <b>${region.is_noise ? "Ekstrem / Noise (-1)" : "Core / Border"}</b>
    </div>
    <table>
      <thead><tr><th>Komponen Cluster</th><th class="num">Membership FCM (U)</th><th class="num">Typicality PCM (T)</th></tr></thead>
      <tbody>${uRows}</tbody>
    </table>
    <table>
      <thead><tr><th>Indikator (2025)</th><th class="num">Nilai Asli</th><th class="num">Z-Score</th></tr></thead>
      <tbody>${featRows}</tbody>
    </table>
  `;
  el("detail-modal").hidden = false;
}

/* ---------- TAB 4: COMPARISON ---------- */
function renderComparisonTables() {
  const b = state.bootstrap;
  document.querySelector("#table-comp-hard tbody").innerHTML = b.comp_hard
    .map(
      (r) => `<tr>
      <td><b>${r.Metode}</b></td>
      <td class="num">${r.n_clusters}</td>
      <td class="num">${fmtNum(r.noise_pct, 2)}%</td>
      <td class="num">${fmtNum(r.silhouette, 4)}</td>
      <td class="num">${fmtNum(r.davies_bouldin, 4)}</td>
      <td class="num">${fmtNum(r.bss_tss_ratio, 4)}</td>
    </tr>`
    )
    .join("");

  document.querySelector("#table-comp-fuzzy tbody").innerHTML = b.comp_fuzzy
    .map(
      (r) => `<tr>
      <td><b>${r.Metode}</b></td>
      <td class="num">${r.Iterasi}</td>
      <td class="num">${fmtNum(r.PEI, 4)}</td>
      <td class="num">${fmtNum(r.PCI, 4)}</td>
      <td class="num">${fmtNum(r.MPC, 4)}</td>
      <td class="num">${r.Cluster_Argmax}</td>
    </tr>`
    )
    .join("");
}

function renderOpticsChart() {
  const reach = state.bootstrap.curves.reachability;
  Plotly.newPlot(
    "chart-optics",
    [
      {
        x: reach.map((_, i) => i + 1),
        y: reach,
        type: "scatter",
        mode: "lines",
        line: { color: "#1E40AF", width: 1.5 },
        name: "Reachability",
      },
    ],
    {
      margin: { t: 16, r: 16, b: 44, l: 54 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: "Urutan OPTICS (514 Kab/Kota)" }, gridcolor: "#E2E8F0" },
      yaxis: { title: { text: "Reachability Distance" }, rangemode: "tozero", gridcolor: "#E2E8F0" },
    },
    { responsive: true, displayModeBar: false }
  );
}

/* ---------- TAB 5: PROFILES ---------- */
function renderProfilesTab() {
  const a = state.analysis;
  const b = state.bootstrap;
  el("prof-method-name").textContent = a.params.method_label;
  el("prof-method-badge").textContent = a.params.method_label;

  const cols = ["cluster", "n_wilayah", "persen_wilayah", ...b.all_numeric_columns];
  const thead = document.querySelector("#table-profiles-orig thead");
  thead.innerHTML = `<tr>${cols
    .map((c) => {
      const label = c === "cluster" ? "Cluster" : c === "n_wilayah" ? "N" : c === "persen_wilayah" ? "%" : b.column_labels[c];
      return `<th class="${c === "cluster" ? "" : "num"}">${label}</th>`;
    })
    .join("")}</tr>`;

  const tbody = document.querySelector("#table-profiles-orig tbody");
  tbody.innerHTML = a.profiles_orig
    .map(
      (r) => `<tr>${cols
        .map((c) => {
          if (c === "cluster") {
            const cl = r[c];
            return cl === -1
              ? '<td><span class="badge badge-noise">Noise (-1)</span></td>'
              : `<td><span class="badge badge-c${cl}">Cluster ${cl}</span></td>`;
          }
          const digits = c === "n_wilayah" || c === "garis_kemiskinan" || c === "pdrb_adhk_milyar" ? 0 : 2;
          return `<td class="num">${digits === 0 ? fmtInt(r[c]) : fmtNum(r[c], digits)}</td>`;
        })
        .join("")}</tr>`
    )
    .join("");

  renderProfileHighlightsTable();
}

function renderProfileHighlightsTable() {
  const mode = el("prof-cluster-filter").value;
  const q = state.profSearchText.trim().toLowerCase();
  let rows = state.analysis.regions;
  let scopeLabel = "Sorotan";

  if (mode === "TRANS") {
    rows = rows.filter((r) => r.is_transitional).sort((a, b) => a.max_u_fcm - b.max_u_fcm);
    scopeLabel = "Transisional";
  } else if (mode === "NOISE") {
    rows = rows.filter((r) => r.is_noise).sort((a, b) => a.max_t_pcm - b.max_t_pcm);
    scopeLabel = "Ekstrem";
  } else if (mode === "ALL") {
    if (q) {
      rows = [...rows].sort((a, b) => a.kab_kota.localeCompare(b.kab_kota));
      scopeLabel = "Ditemukan";
    } else {
      // Default sorot gabungan transisional + ekstrem agar informatif
      rows = rows.filter((r) => r.is_transitional || r.is_noise).sort((a, b) => a.max_t_pcm - b.max_t_pcm);
    }
  } else {
    const cid = Number(mode);
    rows = rows.filter((r) => r.cluster_active === cid);
    scopeLabel = `Cluster ${cid}`;
  }

  if (q) {
    rows = rows.filter((r) => r.kab_kota.toLowerCase().includes(q) || r.provinsi.toLowerCase().includes(q));
  }

  el("prof-list-count").textContent = fmtInt(rows.length);
  el("prof-list-scope").textContent = scopeLabel;
  const tbody = document.querySelector("#table-prof-highlights tbody");
  tbody.innerHTML = rows
    .slice(0, 120)
    .map(
      (r) => `<tr class="clickable-row" data-kab="${r.kab_kota}">
        <td><b>${r.kab_kota}</b></td>
        <td style="color:#475569;">${r.provinsi}</td>
        <td class="num">${fmtNum(r.p0_persen_miskin, 2)}</td>
        <td class="num">${fmtInt(r.garis_kemiskinan)}</td>
        <td class="num">${fmtNum(r.rls_tahun, 2)}</td>
        <td class="num">${fmtNum(r.ipm, 2)}</td>
        <td class="num">${fmtNum(r.max_u_fcm, 3)}</td>
        <td class="num">${fmtNum(r.max_t_pcm, 3)}</td>
        <td>${buildStatusBadges(r)}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr.clickable-row").forEach((tr) => {
    tr.addEventListener("click", () => openRegionModal(tr.dataset.kab));
  });
}

function renderProfileZChart() {
  const a = state.analysis;
  const b = state.bootstrap;
  const cols = [...b.feature_columns, "ipm"];
  const labels = cols.map((c) => (c === "ipm" ? "IPM (Konteks)" : b.column_labels[c]));

  const traces = a.profiles_z.map((row) => {
    const cl = row.cluster;
    return {
      y: [...labels].reverse(),
      x: [...cols].reverse().map((c) => row[c]),
      type: "bar",
      orientation: "h",
      name: cl === -1 ? "Noise (-1)" : `Cluster ${cl}`,
      marker: { color: CLUSTER_COLORS[cl] || "#334155" },
    };
  });

  Plotly.newPlot(
    "chart-profile-z",
    traces,
    {
      barmode: "group",
      margin: { t: 24, r: 20, b: 46, l: 215 },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      xaxis: { title: { text: "Rata-rata Z-Score (0 = Rata-rata Nasional)" }, gridcolor: "#E2E8F0", zerolinecolor: "#0F172A" },
      yaxis: { automargin: true },
      legend: { orientation: "h", y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );
}

/* ---------- ORCHESTRATION ---------- */
async function fetchAndRenderAnalysis() {
  setStatus("Menghitung...", true);
  syncControlVisibility();
  const params = getQueryParams();
  const exportUrl = `/api/export?${params.toString()}`;
  el("btn-export").href = exportUrl;
  const btnExportProf = el("btn-export-prof");
  if (btnExportProf) btnExportProf.href = exportUrl;

  try {
    const res = await fetch(`/api/analyze?${params.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.analysis = await res.json();
    updateModelingKpis();
    renderRegionsTable();
    renderProfilesTab();
    renderActiveTabCharts();
    setStatus("Tersinkron", false);
  } catch (err) {
    console.error(err);
    setStatus("Gagal memuat API", true);
  }
}

async function initApp() {
  setStatus("Memuat...", true);
  const res = await fetch("/api/bootstrap");
  state.bootstrap = await res.json();

  const provSel = el("ctrl-province");
  state.bootstrap.provinces.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p;
    opt.textContent = p;
    provSel.appendChild(opt);
  });

  initEdaTab();
  renderComparisonTables();
  await fetchAndRenderAnalysis();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      state.activeDiag = btn.dataset.diag;
      renderDiagnosticChart();
    });
  });

  ["ctrl-method", "ctrl-province", "ctrl-status"].forEach((id) => {
    el(id).addEventListener("change", fetchAndRenderAnalysis);
  });

  const sliderMap = [
    ["ctrl-k", "val-k"],
    ["ctrl-w", "val-w"],
    ["ctrl-eps", "val-eps"],
    ["ctrl-minpts", "val-minpts"],
  ];
  sliderMap.forEach(([sliderId, valId]) => {
    el(sliderId).addEventListener("input", () => {
      el(valId).textContent = el(sliderId).value;
    });
    el(sliderId).addEventListener("change", fetchAndRenderAnalysis);
  });

  el("eda-var-select").addEventListener("change", renderEdaDistribution);
  el("eda-province-select").addEventListener("change", renderEdaDistribution);
  el("prof-cluster-filter").addEventListener("change", renderProfileHighlightsTable);

  el("search-region").addEventListener("input", (e) => {
    state.searchText = e.target.value;
    renderRegionsTable();
  });

  el("search-prof-region").addEventListener("input", (e) => {
    state.profSearchText = e.target.value;
    renderProfileHighlightsTable();
  });

  el("btn-reset").addEventListener("click", () => {
    el("ctrl-method").value = "fcm";
    el("ctrl-k").value = "3";
    el("val-k").textContent = "3";
    el("ctrl-w").value = "1.2";
    el("val-w").textContent = "1.2";
    el("ctrl-eps").value = "1.3";
    el("val-eps").textContent = "1.3";
    el("ctrl-minpts").value = "5";
    el("val-minpts").textContent = "5";
    el("ctrl-province").value = "ALL";
    el("ctrl-status").value = "all";
    el("search-region").value = "";
    state.searchText = "";
    el("search-prof-region").value = "";
    state.profSearchText = "";
    fetchAndRenderAnalysis();
  });

  el("modal-close").addEventListener("click", () => {
    el("detail-modal").hidden = true;
  });
  el("detail-modal").addEventListener("click", (e) => {
    if (e.target === el("detail-modal")) el("detail-modal").hidden = true;
  });
}

document.addEventListener("DOMContentLoaded", initApp);
