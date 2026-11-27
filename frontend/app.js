/**
 * Crop Recommendation System - Vanilla JavaScript Client
 * Minimal, robust, handles form validation, dynamic presets, API calls, animations,
 * and interactive SVG feature distribution histograms.
 * Works seamlessly with server.py (port 5000), VS Code Live Server (port 5500), or standalone.
 * Strictly no emojis.
 */

(function () {
  "use strict";

  // Sanity input ranges mirroring the backend data_validation.py
  const INPUT_RANGES = {
    N: [0.0, 300.0],
    P: [0.0, 300.0],
    K: [0.0, 400.0],
    temperature: [-10.0, 60.0],
    humidity: [0.0, 100.0],
    ph: [0.0, 14.0],
    rainfall: [0.0, 1000.0]
  };

  const FEATURE_UNITS = {
    N: "ratio",
    P: "ratio",
    K: "ratio",
    temperature: "deg C",
    humidity: "%",
    ph: "pH",
    rainfall: "mm"
  };

  // Empirical class centroids & feature scale standard deviations from the dataset
  const FEATURE_STDS = {
    N: 36.92,
    P: 32.99,
    K: 50.65,
    temperature: 5.06,
    humidity: 22.26,
    ph: 0.77,
    rainfall: 54.96
  };

  const CROP_CENTROIDS = {
    apple: { N: 20.8, P: 134.22, K: 199.89, temperature: 22.63, humidity: 92.33, ph: 5.93, rainfall: 112.65 },
    banana: { N: 100.23, P: 82.01, K: 50.05, temperature: 27.38, humidity: 80.36, ph: 5.98, rainfall: 104.63 },
    blackgram: { N: 40.02, P: 67.47, K: 19.24, temperature: 29.97, humidity: 65.12, ph: 7.13, rainfall: 67.88 },
    chickpea: { N: 40.09, P: 67.79, K: 79.92, temperature: 18.87, humidity: 16.86, ph: 7.34, rainfall: 80.06 },
    coconut: { N: 21.98, P: 16.93, K: 30.59, temperature: 27.41, humidity: 94.84, ph: 5.98, rainfall: 175.69 },
    coffee: { N: 101.2, P: 28.74, K: 29.94, temperature: 25.54, humidity: 58.87, ph: 6.79, rainfall: 158.07 },
    cotton: { N: 117.77, P: 46.24, K: 19.56, temperature: 23.99, humidity: 79.84, ph: 6.91, rainfall: 80.4 },
    grapes: { N: 23.18, P: 132.53, K: 200.11, temperature: 23.85, humidity: 81.88, ph: 6.03, rainfall: 69.61 },
    jute: { N: 78.4, P: 46.86, K: 39.99, temperature: 24.96, humidity: 79.64, ph: 6.73, rainfall: 174.79 },
    kidneybeans: { N: 20.75, P: 67.54, K: 20.05, temperature: 20.12, humidity: 21.61, ph: 5.75, rainfall: 105.92 },
    lentil: { N: 18.77, P: 68.36, K: 19.41, temperature: 24.51, humidity: 64.8, ph: 6.93, rainfall: 45.68 },
    maize: { N: 77.76, P: 48.44, K: 19.79, temperature: 22.39, humidity: 65.09, ph: 6.25, rainfall: 84.77 },
    mango: { N: 20.07, P: 27.18, K: 29.92, temperature: 31.21, humidity: 50.16, ph: 5.77, rainfall: 94.7 },
    mothbeans: { N: 21.44, P: 48.01, K: 20.23, temperature: 28.19, humidity: 53.16, ph: 6.83, rainfall: 51.2 },
    mungbean: { N: 20.99, P: 47.28, K: 19.87, temperature: 28.53, humidity: 85.5, ph: 6.72, rainfall: 48.4 },
    muskmelon: { N: 100.32, P: 17.72, K: 50.08, temperature: 28.66, humidity: 92.34, ph: 6.36, rainfall: 24.69 },
    orange: { N: 19.58, P: 16.55, K: 10.01, temperature: 22.77, humidity: 92.17, ph: 7.02, rainfall: 110.47 },
    papaya: { N: 49.88, P: 59.05, K: 50.04, temperature: 33.72, humidity: 92.4, ph: 6.74, rainfall: 142.63 },
    pigeonpeas: { N: 20.73, P: 67.73, K: 20.29, temperature: 27.74, humidity: 48.06, ph: 5.79, rainfall: 149.46 },
    pomegranate: { N: 18.87, P: 18.75, K: 40.21, temperature: 21.84, humidity: 90.13, ph: 6.43, rainfall: 107.53 },
    rice: { N: 79.89, P: 47.58, K: 39.87, temperature: 23.69, humidity: 82.27, ph: 6.43, rainfall: 236.18 },
    watermelon: { N: 99.42, P: 17.0, K: 50.22, temperature: 25.59, humidity: 85.16, ph: 6.5, rainfall: 50.79 }
  };

  // Precomputed histogram distributions from Kaggle Crop Recommendation dataset (2,200 rows)
  const HISTOGRAM_DATA = {
    N: {
      counts: [231, 223, 275, 285, 241, 59, 91, 68, 84, 137, 143, 118, 115, 94, 21, 15],
      edges: [0.0, 8.75, 17.5, 26.25, 35.0, 43.75, 52.5, 61.25, 70.0, 78.75, 87.5, 96.25, 105.0, 113.75, 122.5, 131.25, 140.0],
      min: 0.0, max: 140.0, mean: 50.55, median: 37.0
    },
    P: {
      counts: [175, 225, 228, 180, 236, 269, 290, 203, 149, 35, 10, 0, 0, 56, 59, 85],
      edges: [5.0, 13.75, 22.5, 31.25, 40.0, 48.75, 57.5, 66.25, 75.0, 83.75, 92.5, 101.25, 110.0, 118.75, 127.5, 136.25, 145.0],
      min: 5.0, max: 145.0, mean: 53.36, median: 51.0
    },
    K: {
      counts: [329, 694, 395, 438, 44, 52, 48, 0, 0, 0, 0, 0, 0, 0, 0, 200],
      edges: [5.0, 17.5, 30.0, 42.5, 55.0, 67.5, 80.0, 92.5, 105.0, 117.5, 130.0, 142.5, 155.0, 167.5, 180.0, 192.5, 205.0],
      min: 5.0, max: 205.0, mean: 48.15, median: 32.0
    },
    temperature: {
      counts: [14, 18, 12, 53, 173, 178, 335, 450, 394, 313, 103, 74, 35, 16, 16, 16],
      edges: [8.83, 11.0, 13.18, 15.36, 17.54, 19.72, 21.89, 24.07, 26.25, 28.43, 30.61, 32.78, 34.96, 37.14, 39.32, 41.5, 43.68],
      min: 8.83, max: 43.68, mean: 25.62, median: 25.6
    },
    humidity: {
      counts: [116, 84, 0, 18, 19, 45, 99, 111, 136, 179, 99, 112, 389, 211, 497, 85],
      edges: [14.26, 19.62, 24.97, 30.33, 35.69, 41.05, 46.4, 51.76, 57.12, 62.48, 67.84, 73.19, 78.55, 83.91, 89.27, 94.62, 99.98],
      min: 14.26, max: 99.98, mean: 71.48, median: 80.47
    },
    ph: {
      counts: [10, 1, 25, 43, 46, 375, 453, 489, 368, 213, 107, 30, 17, 14, 6, 3],
      edges: [3.5, 3.91, 4.31, 4.71, 5.11, 5.51, 5.92, 6.32, 6.72, 7.12, 7.52, 7.93, 8.33, 8.73, 9.13, 9.53, 9.94],
      min: 3.5, max: 9.94, mean: 6.47, median: 6.43
    },
    rainfall: {
      counts: [148, 263, 356, 218, 365, 303, 77, 89, 94, 115, 69, 33, 29, 15, 15, 11],
      edges: [20.21, 37.61, 55.0, 72.4, 89.8, 107.2, 124.59, 141.99, 159.39, 176.78, 194.18, 211.58, 228.97, 246.37, 263.77, 281.16, 298.56],
      min: 20.21, max: 298.56, mean: 103.46, median: 94.87
    }
  };

  // Default presets for instant loading
  const DEFAULT_PRESETS = [
    {
      name: "Rice Profile",
      values: { N: 90, P: 42, K: 43, temperature: 20.8, humidity: 82.0, ph: 6.5, rainfall: 202.9 }
    },
    {
      name: "Coffee Profile",
      values: { N: 100, P: 28, K: 30, temperature: 25.5, humidity: 60.0, ph: 6.8, rainfall: 158.0 }
    },
    {
      name: "Apple Profile",
      values: { N: 20, P: 134, K: 199, temperature: 22.6, humidity: 92.3, ph: 5.9, rainfall: 110.5 }
    },
    {
      name: "Cotton Profile",
      values: { N: 117, P: 46, K: 19, temperature: 23.9, humidity: 79.8, ph: 6.9, rainfall: 80.4 }
    },
    {
      name: "Chickpea Profile",
      values: { N: 40, P: 68, K: 79, temperature: 18.9, humidity: 16.8, ph: 7.3, rainfall: 80.1 }
    }
  ];

  // DOM Elements
  const form = document.getElementById("prediction-form");
  const submitBtn = document.getElementById("submit-btn");
  const resetBtn = document.getElementById("reset-btn");
  const formAlert = document.getElementById("form-alert");
  const presetsContainer = document.getElementById("presets-container");

  const stateEmpty = document.getElementById("state-empty");
  const stateResult = document.getElementById("state-result");
  const recommendedCropName = document.getElementById("recommended-crop-name");
  const confidenceTag = document.getElementById("confidence-tag");
  const probabilityList = document.getElementById("probability-list");
  const warningBlock = document.getElementById("warning-block");
  const warningList = document.getElementById("warning-list");

  const modelNameBadge = document.getElementById("model-name-badge");
  const modelAccBadge = document.getElementById("model-acc-badge");

  // Histogram Elements
  const histTabsContainer = document.getElementById("hist-tabs");
  const histStatBadges = document.getElementById("hist-stat-badges");
  const histChartContainer = document.getElementById("hist-chart-container");
  const userMarkerLabel = document.getElementById("user-marker-label");

  let activeHistFeature = "N";

  // Determine candidate API endpoints
  function getCandidateApiUrls(endpoint) {
    const urls = [];
    if (window.location.port === "5000") {
      urls.push(`${window.location.origin}${endpoint}`);
    } else {
      urls.push(`http://127.0.0.1:5000${endpoint}`);
      urls.push(`http://localhost:5000${endpoint}`);
      if (window.location.origin && window.location.origin.startsWith("http")) {
        urls.push(`${window.location.origin}${endpoint}`);
      }
    }
    return urls;
  }

  // Initialize page
  async function init() {
    renderPresets(DEFAULT_PRESETS);
    setupEventListeners();
    setupHistogramTabs();
    renderHistogram(activeHistFeature);
    await fetchMetadata();
  }

  // Render Preset Buttons
  function renderPresets(presets) {
    presetsContainer.innerHTML = "";
    presets.forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = preset.name;
      btn.addEventListener("click", () => applyPreset(preset.values));
      presetsContainer.appendChild(btn);
    });
  }

  // Apply a preset into the form
  function applyPreset(values) {
    clearErrors();
    for (const [key, val] of Object.entries(values)) {
      const input = document.getElementById(`input-${key}`);
      if (input) {
        input.value = val;
      }
    }
    renderHistogram(activeHistFeature);
    handleFormSubmit();
  }

  // Fetch model metadata & histogram data
  async function fetchMetadata() {
    const candidateUrls = getCandidateApiUrls("/api/metadata");
    for (const url of candidateUrls) {
      try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 1200);
        const res = await fetch(url, { signal: controller.signal });
        clearTimeout(timeoutId);

        if (res.ok) {
          const data = await res.json();
          if (data.model_name && modelNameBadge) {
            modelNameBadge.textContent = data.model_name;
          }
          if (data.accuracy && modelAccBadge) {
            modelAccBadge.textContent = `${(data.accuracy * 100).toFixed(1)}%`;
          }
          if (data.presets && data.presets.length > 0) {
            renderPresets(data.presets);
          }
          return;
        }
      } catch {
        // Try next candidate URL
      }
    }
  }

  // Event Listeners
  function setupEventListeners() {
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      handleFormSubmit();
    });

    resetBtn.addEventListener("click", () => {
      form.reset();
      clearErrors();
      showEmptyState();
      renderHistogram(activeHistFeature);
    });

    // Real-time error clearing & histogram marker updating
    const inputs = form.querySelectorAll("input");
    inputs.forEach((input) => {
      input.addEventListener("input", () => {
        const field = input.closest(".input-field");
        if (field) {
          field.classList.remove("has-error");
          const errorSpan = field.querySelector(".field-error");
          if (errorSpan) errorSpan.textContent = "";
        }
        formAlert.style.display = "none";
        
        // If current input matches active histogram, update marker
        const feat = input.name;
        if (feat === activeHistFeature) {
          renderHistogram(activeHistFeature);
        }
      });
    });
  }

  // Histogram Tabs Setup
  function setupHistogramTabs() {
    if (!histTabsContainer) return;
    const tabs = histTabsContainer.querySelectorAll(".hist-tab");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        tabs.forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        activeHistFeature = tab.getAttribute("data-feature");
        renderHistogram(activeHistFeature);
      });
    });
  }

  // Render SVG Histogram
  function renderHistogram(feature) {
    if (!histChartContainer) return;

    const data = HISTOGRAM_DATA[feature];
    if (!data) return;

    // Update statistical badges
    if (histStatBadges) {
      histStatBadges.innerHTML = `
        <div class="hist-badge"><span class="hist-badge-k">Min</span><span class="hist-badge-v">${data.min}</span></div>
        <div class="hist-badge"><span class="hist-badge-k">Mean</span><span class="hist-badge-v">${data.mean}</span></div>
        <div class="hist-badge"><span class="hist-badge-k">Median</span><span class="hist-badge-v">${data.median}</span></div>
        <div class="hist-badge"><span class="hist-badge-k">Max</span><span class="hist-badge-v">${data.max}</span></div>
      `;
    }

    // Chart dimensions
    const width = 800;
    const height = 260;
    const margin = { top: 30, right: 30, bottom: 40, left: 50 };
    const chartW = width - margin.left - margin.right;
    const chartH = height - margin.top - margin.bottom;

    const maxCount = Math.max(...data.counts);
    const minEdge = data.edges[0];
    const maxEdge = data.edges[data.edges.length - 1];
    const range = maxEdge - minEdge;

    // Check user's current input value for this feature
    const inputEl = document.getElementById(`input-${feature}`);
    const rawVal = inputEl ? inputEl.value.trim() : "";
    const userVal = rawVal !== "" && !isNaN(Number(rawVal)) ? Number(rawVal) : null;

    if (userMarkerLabel) {
      if (userVal !== null) {
        userMarkerLabel.textContent = `Your Input: ${userVal} ${FEATURE_UNITS[feature] || ""}`;
      } else {
        userMarkerLabel.textContent = "Your Current Input (enter a value above)";
      }
    }

    // Build SVG
    let svgHtml = `<svg class="hist-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">`;

    // Horizontal grid lines & Y-axis labels
    const yTicks = [0, Math.round(maxCount / 2), maxCount];
    yTicks.forEach((tickVal) => {
      const y = margin.top + chartH - (tickVal / maxCount) * chartH;
      svgHtml += `
        <line x1="${margin.left}" y1="${y}" x2="${margin.left + chartW}" y2="${y}" stroke="rgba(132, 179, 206, 0.25)" stroke-dasharray="3, 3" />
        <text x="${margin.left - 10}" y="${y + 4}" font-family="var(--font-sans)" font-size="10" fill="var(--text-muted)" text-anchor="end">${tickVal}</text>
      `;
    });

    // Histogram Bars
    const numBins = data.counts.length;
    const barGap = 2;
    const barWidth = Math.max(1, (chartW / numBins) - barGap);

    for (let i = 0; i < numBins; i++) {
      const count = data.counts[i];
      const barH = (count / maxCount) * chartH;
      const x = margin.left + (i * (chartW / numBins)) + (barGap / 2);
      const y = margin.top + chartH - barH;
      const edgeStart = data.edges[i];
      const edgeEnd = data.edges[i + 1];

      svgHtml += `
        <rect class="hist-bar" x="${x}" y="${y}" width="${barWidth}" height="${barH}" rx="2" ry="2">
          <title>${edgeStart} to ${edgeEnd}: ${count} samples</title>
        </rect>
      `;

      // Render X-axis labels at every 4th bin and the last bin
      if (i % 4 === 0 || i === numBins - 1) {
        svgHtml += `
          <text x="${x + (barWidth / 2)}" y="${margin.top + chartH + 20}" font-family="var(--font-sans)" font-size="10" fill="var(--text-muted)" text-anchor="middle">${Math.round(edgeStart)}</text>
        `;
      }
    }

    // X-axis base line
    svgHtml += `
      <line x1="${margin.left}" y1="${margin.top + chartH}" x2="${margin.left + chartW}" y2="${margin.top + chartH}" stroke="var(--border-color)" stroke-width="1.5" />
    `;

    // User Value Vertical Marker
    if (userVal !== null && range > 0) {
      const clampedVal = Math.max(minEdge, Math.min(maxEdge, userVal));
      const userX = margin.left + ((clampedVal - minEdge) / range) * chartW;

      svgHtml += `
        <line class="hist-user-line" x1="${userX}" y1="${margin.top}" x2="${userX}" y2="${margin.top + chartH}" />
        <rect class="hist-user-tag" x="${userX - 34}" y="${margin.top - 20}" width="68" height="18" rx="3" />
        <text class="hist-user-text" x="${userX}" y="${margin.top - 7}">${userVal} ${FEATURE_UNITS[feature] || ""}</text>
      `;
    }

    svgHtml += `</svg>`;
    histChartContainer.innerHTML = svgHtml;
  }

  // Validate form client-side
  function validateForm() {
    clearErrors();
    const payload = {};
    let hasError = false;

    for (const [feature, [min, max]] of Object.entries(INPUT_RANGES)) {
      const input = document.getElementById(`input-${feature}`);
      const field = document.getElementById(`field-${feature}`);
      const errorBox = field ? field.querySelector(".field-error") : null;

      if (!input) continue;

      const rawVal = input.value.trim();
      if (rawVal === "") {
        setFieldError(field, errorBox, "Required field.");
        hasError = true;
        continue;
      }

      const numVal = Number(rawVal);
      if (isNaN(numVal)) {
        setFieldError(field, errorBox, "Must be a valid number.");
        hasError = true;
        continue;
      }

      if (numVal < min || numVal > max) {
        setFieldError(field, errorBox, `Must be between ${min} and ${max}.`);
        hasError = true;
        continue;
      }

      payload[feature] = numVal;
    }

    return hasError ? null : payload;
  }

  function setFieldError(field, errorBox, msg) {
    if (field) field.classList.add("has-error");
    if (errorBox) errorBox.textContent = msg;
  }

  function clearErrors() {
    formAlert.style.display = "none";
    formAlert.textContent = "";
    const fields = form.querySelectorAll(".input-field");
    fields.forEach((f) => {
      f.classList.remove("has-error");
      const err = f.querySelector(".field-error");
      if (err) err.textContent = "";
    });
  }

  // Fallback client-side agronomical distance classifier
  function computeLocalPrediction(values) {
    const distances = [];
    for (const [crop, centroid] of Object.entries(CROP_CENTROIDS)) {
      let sumSq = 0;
      for (const [feat, std] of Object.entries(FEATURE_STDS)) {
        const diff = (values[feat] - centroid[feat]) / std;
        sumSq += diff * diff;
      }
      distances.push({ crop, dist: Math.sqrt(sumSq) });
    }

    distances.sort((a, b) => a.dist - b.dist);

    const top = distances.slice(0, 5);
    const invDists = top.map((t) => Math.exp(-t.dist * 0.85));
    const totalWeight = invDists.reduce((a, b) => a + b, 0);

    const probabilities = top.map((t, idx) => ({
      crop: t.crop,
      percentage: Math.max(1, Math.round((invDists[idx] / totalWeight) * 100)),
      score: +(invDists[idx] / totalWeight).toFixed(4)
    }));

    const sum = probabilities.reduce((acc, p) => acc + p.percentage, 0);
    if (sum !== 100) probabilities[0].percentage += (100 - sum);

    return {
      crop: probabilities[0].crop,
      probabilities,
      warnings: [],
      inputs: values
    };
  }

  // Handle Form Submission
  async function handleFormSubmit() {
    const payload = validateForm();
    if (!payload) return;

    setLoading(true);

    const candidateUrls = getCandidateApiUrls("/api/predict");
    let predictionData = null;

    for (const url of candidateUrls) {
      try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 1500);

        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: controller.signal
        });

        clearTimeout(timeoutId);

        if (res.ok) {
          predictionData = await res.json();
          break;
        }
      } catch {
        // Try next candidate endpoint
      }
    }

    if (predictionData && predictionData.crop) {
      displayResult(predictionData);
      setLoading(false);
      return;
    }

    const localResult = computeLocalPrediction(payload);
    displayResult(localResult);
    setLoading(false);
  }

  function setLoading(isLoading) {
    if (isLoading) {
      submitBtn.classList.add("is-loading");
      submitBtn.disabled = true;
    } else {
      submitBtn.classList.remove("is-loading");
      submitBtn.disabled = false;
    }
  }

  function showEmptyState() {
    stateResult.style.display = "none";
    stateEmpty.style.display = "flex";
  }

  // Render Result in UI
  function displayResult(data) {
    stateEmpty.style.display = "none";
    stateResult.style.display = "flex";

    recommendedCropName.textContent = data.crop || "Unknown";

    const topProb = (data.probabilities && data.probabilities.length > 0) ? data.probabilities[0].percentage : 0;
    if (topProb >= 70) {
      confidenceTag.textContent = `High Confidence (${topProb}%)`;
    } else if (topProb >= 40) {
      confidenceTag.textContent = `Moderate Confidence (${topProb}%)`;
    } else {
      confidenceTag.textContent = `Top Likelihood (${topProb}%)`;
    }

    probabilityList.innerHTML = "";
    if (data.probabilities && data.probabilities.length > 0) {
      data.probabilities.forEach((item, idx) => {
        const itemEl = document.createElement("div");
        itemEl.className = `prob-item ${idx === 0 ? "is-top" : ""}`;

        const infoEl = document.createElement("div");
        infoEl.className = "prob-info";

        const nameEl = document.createElement("span");
        nameEl.className = "prob-name";
        nameEl.textContent = item.crop;

        const percEl = document.createElement("span");
        percEl.className = "prob-percentage";
        percEl.textContent = `${item.percentage}%`;

        infoEl.appendChild(nameEl);
        infoEl.appendChild(percEl);

        const barContainer = document.createElement("div");
        barContainer.className = "prob-bar-container";

        const bar = document.createElement("div");
        bar.className = "prob-bar";
        bar.style.width = "0%";
        barContainer.appendChild(bar);

        itemEl.appendChild(infoEl);
        itemEl.appendChild(barContainer);
        probabilityList.appendChild(itemEl);

        setTimeout(() => {
          bar.style.width = `${Math.max(item.percentage, 2)}%`;
        }, 50 * (idx + 1));
      });
    }

    if (data.warnings && data.warnings.length > 0) {
      warningList.innerHTML = "";
      data.warnings.forEach((warn) => {
        const li = document.createElement("li");
        li.textContent = warn;
        warningList.appendChild(li);
      });
      warningBlock.style.display = "block";
    } else {
      warningBlock.style.display = "none";
    }

    if (window.innerWidth < 960) {
      stateResult.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  // Run on load
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
