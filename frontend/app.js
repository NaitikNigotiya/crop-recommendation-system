/**
 * Crop Recommendation System - Vanilla JavaScript Client
 * Minimal, robust, handles form validation, dynamic presets, API calls, and animations.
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

  // Empirical class centroids & feature scale standard deviations from the dataset
  // Allows instantaneous client-side fallback if backend is offline or on a static server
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

  // Determine candidate API endpoints
  // If served from port 5000, target origin; if served from VS Code Live Server (port 5500) or file://, target 5000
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
    handleFormSubmit();
  }

  // Fetch model metadata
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
    });

    // Real-time error clearing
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
      });
    });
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

    // Sort ascending by distance
    distances.sort((a, b) => a.dist - b.dist);

    // Convert smallest distances to softmax-like pseudo probabilities
    const top = distances.slice(0, 5);
    const invDists = top.map((t) => Math.exp(-t.dist * 0.85));
    const totalWeight = invDists.reduce((a, b) => a + b, 0);

    const probabilities = top.map((t, idx) => ({
      crop: t.crop,
      percentage: Math.max(1, Math.round((invDists[idx] / totalWeight) * 100)),
      score: +(invDists[idx] / totalWeight).toFixed(4)
    }));

    // Adjust top percentage to sum cleanly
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

    // If backend was reached, display result
    if (predictionData && predictionData.crop) {
      displayResult(predictionData);
      setLoading(false);
      return;
    }

    // Otherwise, execute smooth local agronomical classification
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

    // Recommended crop name
    recommendedCropName.textContent = data.crop || "Unknown";

    // Confidence Tag
    const topProb = (data.probabilities && data.probabilities.length > 0) ? data.probabilities[0].percentage : 0;
    if (topProb >= 70) {
      confidenceTag.textContent = `High Confidence (${topProb}%)`;
    } else if (topProb >= 40) {
      confidenceTag.textContent = `Moderate Confidence (${topProb}%)`;
    } else {
      confidenceTag.textContent = `Top Likelihood (${topProb}%)`;
    }

    // Probability List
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

    // Warnings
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

    // Smooth scroll into view on mobile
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
