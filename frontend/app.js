(() => {
  const healthDot = document.getElementById("health-dot");
  const healthStatus = document.getElementById("health-status");
  const healthDevice = document.getElementById("health-device");
  const healthModel = document.getElementById("health-model");
  const healthCkpt = document.getElementById("health-ckpt");

  const modePredictBtn = document.getElementById("mode-predict-btn");
  const modeScanBtn = document.getElementById("mode-scan-btn");
  const gridSelector = document.getElementById("grid-selector");
  const gridPills = Array.from(document.querySelectorAll(".grid-pill"));
  const leftPanelTitle = document.getElementById("left-panel-title");
  const rightPanelTitle = document.getElementById("right-panel-title");
  const tileSummary = document.getElementById("tile-summary");
  const tileGrid = document.getElementById("tile-grid");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const dropzoneEmpty = document.getElementById("dropzone-empty");
  const dropzoneReady = document.getElementById("dropzone-ready");
  const fileNameEl = document.getElementById("file-name");
  const fileDimsEl = document.getElementById("file-dims");
  const clearBtn = document.getElementById("clear-btn");

  const alphaSlider = document.getElementById("alpha-slider");
  const alphaValue = document.getElementById("alpha-value");
  const overlayToggle = document.getElementById("overlay-toggle");
  const autoprepToggle = document.getElementById("autoprep-toggle");
  const warningPills = document.getElementById("warning-pills");
  const analyzeBtn = document.getElementById("analyze-btn");
  const analyzeSpinner = document.getElementById("analyze-spinner");
  const analyzeLabel = document.getElementById("analyze-label");
  const errorBanner = document.getElementById("error-banner");

  const origMeta = document.getElementById("orig-meta");
  const originalFrame = document.getElementById("original-frame");
  const originalImg = document.getElementById("original-img");
  const tileHighlightBox = document.getElementById("tile-highlight-box");
  const tileHighlightLabel = document.getElementById("tile-highlight-label");

  const camMeta = document.getElementById("cam-meta");
  const camPlaceholder = document.getElementById("cam-placeholder");
  const camBaseImg = document.getElementById("cam-base-img");
  const camOverlayImg = document.getElementById("cam-overlay-img");

  const predClass = document.getElementById("pred-class");
  const confBand = document.getElementById("conf-band");
  const predConf = document.getElementById("pred-conf");
  const predLatency = document.getElementById("pred-latency");
  const predArea = document.getElementById("pred-area");
  const probsList = document.getElementById("probs-list");
  const ckptNotice = document.getElementById("ckpt-notice");

  const historyBody = document.getElementById("history-body");
  const clearHistoryBtn = document.getElementById("clear-history-btn");

  let selectedFile = null;
  let objectUrl = null;
  let hasPrediction = false;
  let currentMode = "predict"; // "predict" | "scan"
  let selectedGridSize = 3;
  let lastScanPayload = null;
  let selectedTileKey = null;
  const tileCache = new Map();
  const sessionHistory = [];

  async function checkHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      healthDot.classList.remove("offline");
      healthDot.classList.add("online");
      healthStatus.textContent = "ONLINE";
      healthDevice.textContent = data.device;
      healthModel.textContent = data.model_name;
      healthCkpt.textContent = data.checkpoint_loaded ? "ckpt: loaded" : "ckpt: fallback";
      ckptNotice.hidden = Boolean(data.checkpoint_loaded);
    } catch {
      healthDot.classList.remove("online");
      healthDot.classList.add("offline");
      healthStatus.textContent = "OFFLINE";
      healthDevice.textContent = "—";
      healthModel.textContent = "—";
      healthCkpt.textContent = "—";
    }
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function syncOverlayOpacity() {
    const pct = Number(alphaSlider.value);
    alphaValue.textContent = `${pct}%`;
    if (!hasPrediction) return;
    camOverlayImg.style.opacity = overlayToggle.checked ? String(pct / 100) : "0";
  }

  function clearWarnings() {
    warningPills.innerHTML = "";
    warningPills.hidden = true;
  }

  function renderWarnings(warnings) {
    warningPills.innerHTML = "";
    if (!warnings || warnings.length === 0) {
      warningPills.hidden = true;
      return;
    }
    warnings.forEach((msg) => {
      const pill = document.createElement("span");
      pill.className = "warning-pill";
      pill.textContent = `⚠ ${msg}`;
      warningPills.appendChild(pill);
    });
    warningPills.hidden = false;
  }

  function resetPreview() {
    selectedFile = null;
    hasPrediction = false;
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    fileInput.value = "";
    dropzoneEmpty.hidden = false;
    dropzoneReady.hidden = true;
    clearBtn.hidden = true;
    analyzeBtn.disabled = true;

    originalImg.hidden = true;
    originalImg.removeAttribute("src");
    originalFrame.querySelector(".frame-placeholder").hidden = false;
    origMeta.textContent = "Awaiting image";

    camBaseImg.hidden = true;
    camOverlayImg.hidden = true;
    camPlaceholder.hidden = false;
    camMeta.textContent = "Peak: — | Area: —";

    predClass.textContent = "—";
    confBand.hidden = true;
    predConf.textContent = "—";
    predLatency.textContent = "—";
    predArea.textContent = "—";
    probsList.innerHTML =
      '<p class="empty-note">Top-3 class probabilities will appear here after inference.</p>';
    tileSummary.hidden = true;
    tileGrid.innerHTML = "";
    lastScanPayload = null;
    selectedTileKey = null;
    tileCache.clear();
    tileHighlightBox.hidden = true;
    clearWarnings();
    clearError();
  }

  function setMode(mode) {
    currentMode = mode;
    const isScan = mode === "scan";
    modePredictBtn.classList.toggle("active", !isScan);
    modePredictBtn.setAttribute("aria-selected", String(!isScan));
    modeScanBtn.classList.toggle("active", isScan);
    modeScanBtn.setAttribute("aria-selected", String(isScan));
    gridSelector.hidden = !isScan;
    leftPanelTitle.textContent = isScan ? "Full Photo (Highlighted Region)" : "Original Surface";
    rightPanelTitle.textContent = isScan ? "Selected Tile Grad-CAM" : "Grad-CAM Attention";
    analyzeLabel.textContent = isScan ? "Scan Full Photo" : "Analyze Defect";
    tileSummary.hidden = true;
    tileHighlightBox.hidden = true;
    clearWarnings();
    clearError();
  }

  function getRenderedImageRect(imgEl, containerEl) {
    const natW = imgEl.naturalWidth;
    const natH = imgEl.naturalHeight;
    const boxW = containerEl.clientWidth;
    const boxH = containerEl.clientHeight;
    if (!natW || !natH || !boxW || !boxH) return null;

    const scale = Math.min(boxW / natW, boxH / natH);
    const renderW = natW * scale;
    const renderH = natH * scale;
    const offsetX = (boxW - renderW) / 2;
    const offsetY = (boxH - renderH) / 2;
    return { offsetX, offsetY, renderW, renderH, scale };
  }

  function positionHighlightBox(tile) {
    if (!tile || currentMode !== "scan" || originalImg.hidden) {
      tileHighlightBox.hidden = true;
      return;
    }
    const rect = getRenderedImageRect(originalImg, originalFrame);
    if (!rect) return;
    const [x1, y1, x2, y2] = tile.bbox;
    tileHighlightBox.style.left = `${rect.offsetX + x1 * rect.scale}px`;
    tileHighlightBox.style.top = `${rect.offsetY + y1 * rect.scale}px`;
    tileHighlightBox.style.width = `${(x2 - x1) * rect.scale}px`;
    tileHighlightBox.style.height = `${(y2 - y1) * rect.scale}px`;
    tileHighlightLabel.textContent = tile.is_background
      ? `R${tile.row + 1}·C${tile.col + 1} (bg)`
      : `R${tile.row + 1}·C${tile.col + 1} · ${tile.predicted_class} ${(tile.confidence * 100).toFixed(0)}%`;
    tileHighlightLabel.style.top = y1 * rect.scale + rect.offsetY < 26 ? "4px" : "-22px";
    tileHighlightBox.hidden = false;
  }

  function cropTileToBlob(bbox) {
    return new Promise((resolve, reject) => {
      const source = new Image();
      source.onload = () => {
        const [x1, y1, x2, y2] = bbox;
        const w = Math.max(1, x2 - x1);
        const h = Math.max(1, y2 - y1);
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(source, x1, y1, w, h, 0, 0, w, h);
        canvas.toBlob(
          (blob) => (blob ? resolve(blob) : reject(new Error("Failed to crop tile."))),
          "image/png",
        );
      };
      source.onerror = () => reject(new Error("Failed to read source image for tile crop."));
      source.src = objectUrl;
    });
  }

  async function inspectSelectedTile(tile) {
    if (!selectedFile || !lastScanPayload) return;
    selectedTileKey = `${tile.row}:${tile.col}`;
    Array.from(tileGrid.querySelectorAll(".tile-cell")).forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.tileKey === selectedTileKey);
    });
    positionHighlightBox(tile);
    clearError();
    clearWarnings();

    const autoPrep = autoprepToggle.checked ? "true" : "false";
    const cacheKey = `${lastScanPayload.grid_size}:${tile.row}:${tile.col}:${autoPrep}`;

    try {
      let data = tileCache.get(cacheKey);
      if (!data) {
        camMeta.textContent = `Loading R${tile.row + 1}·C${tile.col + 1} Grad-CAM…`;
        const blob = await cropTileToBlob(tile.bbox);
        const formData = new FormData();
        formData.append("file", blob, `tile_r${tile.row + 1}_c${tile.col + 1}.png`);
        formData.append("alpha", "1.0");
        formData.append("auto_crop", "false");
        formData.append("to_grayscale", autoPrep);
        formData.append("normalize_lighting", autoPrep);

        const res = await fetch("/predict", { method: "POST", body: formData });
        data = await res.json();
        if (!res.ok) throw new Error(data.detail || `Tile inspection failed (${res.status})`);
        tileCache.set(cacheKey, data);
      }

      hasPrediction = true;
      camBaseImg.src = `data:image/png;base64,${data.processed_image_base64}`;
      camBaseImg.hidden = false;
      camOverlayImg.src = `data:image/png;base64,${data.gradcam_overlay_base64}`;
      camOverlayImg.hidden = false;
      camPlaceholder.hidden = true;
      syncOverlayOpacity();

      const stats = data.gradcam_stats;
      camMeta.textContent = `R${tile.row + 1}·C${tile.col + 1} | Peak (${stats.peak_x}, ${stats.peak_y}) | Area ${stats.activated_area_pct}%`;

      predClass.textContent = data.predicted_class;
      confBand.textContent = tile.is_background
        ? "BACKGROUND TILE"
        : data.confidence_band;
      confBand.className = `band-badge mono ${tile.is_background ? "NEUTRAL" : data.confidence_band}`;
      confBand.hidden = false;
      predConf.textContent = `${(data.confidence * 100).toFixed(1)}%`;
      predLatency.textContent = `${data.latency_ms.toFixed(1)} ms`;
      predArea.textContent = `${stats.activated_area_pct.toFixed(1)}%`;
      renderProbs(data.top_3);
      renderWarnings(data.warnings);
    } catch (err) {
      showError(err.message || "Failed to inspect selected tile.");
    }
  }

  function renderTileSummary(tiles, gridSize, winningBbox) {
    tileGrid.innerHTML = "";
    tileGrid.style.gridTemplateColumns = `repeat(${gridSize}, minmax(0, 1fr))`;
    const winKey = winningBbox ? winningBbox.join(",") : null;

    let hint = tileSummary.querySelector(".tile-hint");
    if (!hint) {
      hint = document.createElement("p");
      hint.className = "tile-hint";
      hint.textContent = "Click any tile below (or on the photo) to inspect its Grad-CAM heatmap.";
      tileSummary.appendChild(hint);
    }

    tiles.forEach((t) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const tKey = `${t.row}:${t.col}`;
      btn.dataset.tileKey = tKey;
      const isWinner = winKey !== null && t.bbox.join(",") === winKey;
      btn.className = "tile-cell";
      if (t.is_background) btn.classList.add("background");
      if (isWinner) btn.classList.add("winner");
      if (selectedTileKey === tKey || (selectedTileKey === null && isWinner)) {
        btn.classList.add("selected");
      }

      const coords = document.createElement("span");
      coords.className = "tile-coords mono";
      coords.innerHTML = isWinner
        ? `<span>R${t.row + 1}·C${t.col + 1}</span><span class="tile-tag">TOP</span>`
        : `<span>R${t.row + 1}·C${t.col + 1}</span>`;

      const status = document.createElement("span");
      status.className = "tile-status mono";
      if (t.is_background) {
        status.textContent = "skipped (background)";
      } else {
        status.textContent = `${t.predicted_class} (${(t.confidence * 100).toFixed(0)}%)`;
      }

      btn.append(coords, status);
      btn.addEventListener("click", () => inspectSelectedTile(t));
      tileGrid.appendChild(btn);
    });
    tileSummary.hidden = false;
  }

  function handleFile(file) {
    if (!file) return;
    clearError();
    if (!file.type.startsWith("image/")) {
      showError("Please upload a valid image file (PNG, JPG, or WebP).");
      return;
    }

    selectedFile = file;
    hasPrediction = false;
    clearWarnings();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);

    dropzoneEmpty.hidden = true;
    dropzoneReady.hidden = false;
    clearBtn.hidden = false;
    fileNameEl.textContent = file.name;
    fileDimsEl.textContent = `${(file.size / 1024).toFixed(1)} KB`;
    analyzeBtn.disabled = false;

    originalImg.src = objectUrl;
    originalImg.hidden = false;
    originalFrame.querySelector(".frame-placeholder").hidden = true;
    originalImg.onload = () => {
      const dims = `${originalImg.naturalWidth}×${originalImg.naturalHeight}px`;
      fileDimsEl.textContent = `${dims} · ${(file.size / 1024).toFixed(1)} KB`;
      origMeta.textContent = dims;
    };

    camBaseImg.src = objectUrl;
    camBaseImg.hidden = false;
    camOverlayImg.hidden = true;
    camPlaceholder.hidden = true;
    camMeta.textContent = "Ready to analyze";
  }

  function renderProbs(top3) {
    probsList.innerHTML = "";
    top3.forEach((item, index) => {
      const pct = (item.probability * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "prob-row";

      const label = document.createElement("span");
      label.className = "prob-label mono";
      label.textContent = item.label;

      const track = document.createElement("div");
      track.className = "prob-track";

      const fill = document.createElement("div");
      fill.className = index === 0 ? "prob-fill primary" : "prob-fill";
      fill.style.width = `${pct}%`;
      track.appendChild(fill);

      const pctEl = document.createElement("span");
      pctEl.className = "prob-pct mono";
      pctEl.textContent = `${pct}%`;

      row.append(label, track, pctEl);
      probsList.appendChild(row);
    });
  }

  function renderHistory() {
    historyBody.innerHTML = "";
    if (sessionHistory.length === 0) {
      historyBody.innerHTML =
        '<tr class="history-empty-row"><td colspan="7">No inspections run in this session yet.</td></tr>';
      clearHistoryBtn.hidden = true;
      return;
    }

    clearHistoryBtn.hidden = false;
    sessionHistory.forEach((entry) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${entry.time}</td>
        <td class="mono">${entry.file}</td>
        <td class="mono">${entry.predicted_class}</td>
        <td class="mono">${(entry.confidence * 100).toFixed(1)}%</td>
        <td><span class="band-badge mono ${entry.confidence_band}">${entry.confidence_band}</span></td>
        <td class="mono">${entry.activated_area_pct.toFixed(1)}%</td>
        <td class="mono">${entry.latency_ms.toFixed(1)} ms</td>
      `;
      historyBody.appendChild(tr);
    });
  }

  async function runAnalysis() {
    if (!selectedFile) return;
    clearError();
    clearWarnings();
    analyzeBtn.disabled = true;
    analyzeSpinner.hidden = false;
    analyzeLabel.textContent = currentMode === "scan" ? "Scanning Tiles…" : "Running Grad-CAM…";

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("alpha", "1.0");
      const autoPrep = autoprepToggle.checked ? "true" : "false";
      formData.append("to_grayscale", autoPrep);
      formData.append("normalize_lighting", autoPrep);

      if (currentMode === "scan") {
        formData.append("grid_size", String(selectedGridSize));
        formData.append("overlap", "0.2");
        const res = await fetch("/scan", { method: "POST", body: formData });
        const payload = await res.json();
        if (!res.ok) throw new Error(payload.detail || `Scan failed (${res.status})`);

        hasPrediction = true;
        lastScanPayload = payload;
        tileCache.clear();
        const winKey = payload.winning_bbox ? payload.winning_bbox.join(",") : null;
        const winTile =
          winKey !== null ? payload.tiles.find((t) => t.bbox.join(",") === winKey) : null;
        selectedTileKey = winTile ? `${winTile.row}:${winTile.col}` : null;

        originalImg.src = `data:image/png;base64,${payload.annotated_full_image_base64}`;
        originalImg.hidden = false;
        originalImg.onload = () => positionHighlightBox(winTile);
        if (originalImg.complete) positionHighlightBox(winTile);
        const skipped = payload.tiles.filter((t) => t.is_background).length;
        origMeta.textContent = `${payload.grid_size}×${payload.grid_size} grid · ${skipped} skipped`;

        if (payload.winning_crop_base64 && payload.winning_gradcam_base64) {
          camBaseImg.src = `data:image/png;base64,${payload.winning_crop_base64}`;
          camBaseImg.hidden = false;
          camOverlayImg.src = `data:image/png;base64,${payload.winning_gradcam_base64}`;
          camOverlayImg.hidden = false;
          camPlaceholder.hidden = true;
          syncOverlayOpacity();
          camMeta.textContent = `Box: [${payload.winning_bbox.join(", ")}]`;
        } else {
          camBaseImg.hidden = true;
          camOverlayImg.hidden = true;
          camPlaceholder.textContent = "No high-confidence defect tile found";
          camPlaceholder.hidden = false;
          camMeta.textContent = "No clear defect";
        }

        const detected = payload.status === "defect_detected";
        predClass.textContent = detected ? payload.predicted_class : "no_clear_defect";
        confBand.textContent = detected ? "DEFECT DETECTED" : "NO CLEAR DEFECT";
        confBand.className = `band-badge mono ${detected ? "HIGH" : "NEUTRAL"}`;
        confBand.hidden = false;
        predConf.textContent = `${(payload.confidence * 100).toFixed(1)}%`;
        predLatency.textContent = `${payload.latency_ms.toFixed(1)} ms`;
        predArea.textContent = `${payload.tiles.length - skipped}/${payload.tiles.length} tiles`;
        ckptNotice.hidden = Boolean(payload.checkpoint_loaded);

        probsList.innerHTML = detected
          ? `<p class="empty-note">Highlighted tile flagged as <strong class="mono">${payload.predicted_class}</strong> at ${(payload.confidence * 100).toFixed(1)}% confidence.</p>`
          : `<p class="empty-note">No non-background tile exceeded the ${(payload.min_confidence * 100).toFixed(0)}% confidence threshold.</p>`;
        renderWarnings(payload.warnings);
        renderTileSummary(payload.tiles, payload.grid_size, payload.winning_bbox);

        sessionHistory.unshift({
          time: new Date().toLocaleTimeString([], { hour12: false }),
          file: `${selectedFile.name} (${payload.grid_size}×${payload.grid_size})`,
          predicted_class: detected ? payload.predicted_class : "no_clear_defect",
          confidence: payload.confidence,
          confidence_band: detected ? "HIGH" : "NEUTRAL",
          activated_area_pct: ((payload.tiles.length - skipped) / payload.tiles.length) * 100,
          latency_ms: payload.latency_ms,
        });
        if (sessionHistory.length > 20) sessionHistory.pop();
        renderHistory();
        return;
      }

      // Single Patch (/predict)
      formData.append("auto_crop", autoPrep);
      const res = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || `Request failed (${res.status})`);
      }

      hasPrediction = true;
      tileSummary.hidden = true;
      const processedSrc = `data:image/png;base64,${payload.processed_image_base64}`;
      originalImg.src = processedSrc;
      originalImg.hidden = false;
      const steps = payload.applied_steps || [];
      origMeta.textContent =
        steps.length > 0 ? `Processed (${steps.join(", ")})` : "Raw (no auto-prep)";

      camBaseImg.src = processedSrc;
      camBaseImg.hidden = false;
      camOverlayImg.src = `data:image/png;base64,${payload.gradcam_overlay_base64}`;
      camOverlayImg.hidden = false;
      camPlaceholder.hidden = true;
      syncOverlayOpacity();
      renderWarnings(payload.warnings);

      const stats = payload.gradcam_stats;
      camMeta.textContent = `Peak: (${stats.peak_x}, ${stats.peak_y}) | Area: ${stats.activated_area_pct}%`;

      predClass.textContent = payload.predicted_class;
      confBand.textContent = payload.confidence_band;
      confBand.className = `band-badge mono ${payload.confidence_band}`;
      confBand.hidden = false;
      predConf.textContent = `${(payload.confidence * 100).toFixed(1)}%`;
      predLatency.textContent = `${payload.latency_ms.toFixed(1)} ms`;
      predArea.textContent = `${stats.activated_area_pct.toFixed(1)}%`;
      ckptNotice.hidden = Boolean(payload.checkpoint_loaded);

      renderProbs(payload.top_3);

      sessionHistory.unshift({
        time: new Date().toLocaleTimeString([], { hour12: false }),
        file: selectedFile.name,
        predicted_class: payload.predicted_class,
        confidence: payload.confidence,
        confidence_band: payload.confidence_band,
        activated_area_pct: stats.activated_area_pct,
        latency_ms: payload.latency_ms,
      });
      if (sessionHistory.length > 20) sessionHistory.pop();
      renderHistory();
    } catch (err) {
      showError(err.message || "Failed to analyze image.");
    } finally {
      analyzeBtn.disabled = !selectedFile;
      analyzeSpinner.hidden = true;
      analyzeLabel.textContent = currentMode === "scan" ? "Scan Full Photo" : "Analyze Defect";
    }
  }

  // Event wiring
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  modePredictBtn.addEventListener("click", () => setMode("predict"));
  modeScanBtn.addEventListener("click", () => setMode("scan"));
  gridPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      selectedGridSize = Number(pill.dataset.grid);
      gridPills.forEach((p) => p.classList.toggle("active", p === pill));
    });
  });

  // Allow clicking directly on the full photo in Scan mode to pick the tile underneath
  originalFrame.addEventListener("click", (e) => {
    if (currentMode !== "scan" || !lastScanPayload || originalImg.hidden) return;
    const rect = getRenderedImageRect(originalImg, originalFrame);
    if (!rect) return;
    const frameRect = originalFrame.getBoundingClientRect();
    const imgX = (e.clientX - frameRect.left - rect.offsetX) / rect.scale;
    const imgY = (e.clientY - frameRect.top - rect.offsetY) / rect.scale;

    const hits = lastScanPayload.tiles.filter(
      (t) => imgX >= t.bbox[0] && imgX <= t.bbox[2] && imgY >= t.bbox[1] && imgY <= t.bbox[3],
    );
    if (hits.length === 0) return;
    // If overlapping tiles match, pick the one whose center is closest to the click
    hits.sort((a, b) => {
      const da = Math.hypot((a.bbox[0] + a.bbox[2]) / 2 - imgX, (a.bbox[1] + a.bbox[3]) / 2 - imgY);
      const db = Math.hypot((b.bbox[0] + b.bbox[2]) / 2 - imgX, (b.bbox[1] + b.bbox[3]) / 2 - imgY);
      return da - db;
    });
    inspectSelectedTile(hits[0]);
  });

  window.addEventListener("resize", () => {
    if (!lastScanPayload || !selectedTileKey) return;
    const tile = lastScanPayload.tiles.find((t) => `${t.row}:${t.col}` === selectedTileKey);
    if (tile) positionHighlightBox(tile);
  });

  clearBtn.addEventListener("click", resetPreview);
  alphaSlider.addEventListener("input", syncOverlayOpacity);
  overlayToggle.addEventListener("change", syncOverlayOpacity);
  analyzeBtn.addEventListener("click", runAnalysis);
  clearHistoryBtn.addEventListener("click", () => {
    sessionHistory.length = 0;
    renderHistory();
  });

  checkHealth();
})();
