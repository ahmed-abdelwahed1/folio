(() => {
  "use strict";

  const state = {
    activeTab: "scanner",
    uploadedFile: null,
    imageSize: 384,
    enhanceMode: "original",
    bufferPx: 10,
    viewMode: "compare",
    info: null,
    lastScan: null,
    sourceData: null,
    activeSourcePath: null,
    isScanning: false,
  };

  const els = {
    tabs: document.querySelectorAll(".nav-tab"),
    panels: {
      scanner: document.getElementById("panel-scanner"),
      pipeline: document.getElementById("panel-pipeline"),
      architecture: document.getElementById("panel-architecture"),
    },
    globalError: document.getElementById("global-error"),
    globalErrorText: document.getElementById("global-error-text"),
    headerRuntimeMeta: document.getElementById("header-runtime-meta"),
    topDownloadBtn: document.getElementById("top-download-btn"),

    kpiModelName: document.getElementById("kpi-model-name"),
    kpiModelMeta: document.getElementById("kpi-model-meta"),
    kpiLatency: document.getElementById("kpi-latency"),
    kpiLatencySub: document.getElementById("kpi-latency-sub"),
    kpiCoverage: document.getElementById("kpi-coverage"),
    kpiDimsSub: document.getElementById("kpi-dims-sub"),
    kpiGeometry: document.getElementById("kpi-geometry"),
    kpiGeometrySub: document.getElementById("kpi-geometry-sub"),

    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    selectFileBtn: document.getElementById("select-file-btn"),
    clearImageBtn: document.getElementById("clear-image-btn"),
    activeFileName: document.getElementById("active-file-name"),
    activeFileMeta: document.getElementById("active-file-meta"),

    resolutionSelector: document.getElementById("resolution-selector"),
    enhanceSelector: document.getElementById("enhance-selector"),
    bufferSelector: document.getElementById("buffer-selector"),
    viewModeSelector: document.getElementById("view-mode-selector"),
    rerunBtn: document.getElementById("rerun-btn"),
    scanViewportCard: document.getElementById("scan-viewport-card"),
    inspectionSubtitle: document.getElementById("inspection-subtitle"),
    visualStageContainer: document.getElementById("visual-stage-container"),

    auditSummaryLine: document.getElementById("audit-summary-line"),
    cornersTbody: document.getElementById("corners-tbody"),
    homographyPre: document.getElementById("homography-pre"),
    copyMatrixBtn: document.getElementById("copy-matrix-btn"),
    copyMatrixLabel: document.getElementById("copy-matrix-label"),

    pipelineActiveCaption: document.getElementById("pipeline-active-caption"),
    pipelineStepsContainer: document.getElementById("pipeline-steps-container"),

    layerSearch: document.getElementById("layer-search"),
    layersTbody: document.getElementById("layers-tbody"),
    sourceMetaLine: document.getElementById("source-meta-line"),
    sourceFileTree: document.getElementById("source-file-tree"),
    sourceCodeViewer: document.getElementById("source-code-viewer"),
    copySourceBtn: document.getElementById("copy-source-btn"),
    copySourceLabel: document.getElementById("copy-source-label"),
  };

  function showError(message) {
    if (!message) {
      els.globalError.hidden = true;
      els.globalErrorText.textContent = "";
      return;
    }
    els.globalErrorText.textContent = message;
    els.globalError.hidden = false;
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setPressedGroup(container, attrName, activeValue) {
    if (!container) return;
    container.querySelectorAll("button").forEach((btn) => {
      const val = btn.getAttribute(attrName);
      btn.setAttribute("aria-pressed", String(val === String(activeValue)));
    });
  }

  function switchTab(tabName) {
    if (!els.panels[tabName]) tabName = "scanner";
    state.activeTab = tabName;
    els.tabs.forEach((tab) => {
      tab.setAttribute("aria-selected", String(tab.dataset.tab === tabName));
    });
    Object.entries(els.panels).forEach(([key, panel]) => {
      panel.hidden = key !== tabName;
    });
  }

  function updateSelectedModelKpi() {
    const modelStat = state.info?.model || state.info?.models?.[0];
    els.kpiModelName.textContent = modelStat?.short_label || "MobileNetV3-Large";
    if (modelStat) {
      els.kpiModelMeta.textContent = `${modelStat.total_params_millions}M params · ${modelStat.weight_size_mb} MB checkpoint`;
    }
    const deviceStr = (state.info?.device || "cpu").toUpperCase();
    els.headerRuntimeMeta.textContent = `Device: ${deviceStr} · Input ${state.imageSize}×${state.imageSize} · In-Memory Processing`;
  }

  function renderEmptyState() {
    updateSelectedModelKpi();
    els.kpiLatency.textContent = "-- ms";
    els.kpiLatencySub.textContent = "Awaiting image upload";
    els.kpiCoverage.textContent = "-- %";
    els.kpiDimsSub.textContent = "Output: -- × -- px";
    els.kpiGeometry.textContent = "No Image Loaded";
    els.kpiGeometry.classList.remove("status-ok");
    els.kpiGeometrySub.textContent = "approxPolyDP · TL TR BR BL";

    els.activeFileName.textContent = "No image loaded";
    els.activeFileMeta.textContent = "Select or drop an image to inspect";
    els.auditSummaryLine.textContent = "Method: -- · Interpolation: INTER_LANCZOS4";
    els.inspectionSubtitle.textContent = "Upload a document photograph to inspect segmentation and rectified output.";

    els.cornersTbody.innerHTML =
      '<tr><td colspan="5" style="color: var(--zinc-500);">Upload a document image to compute corner coordinates.</td></tr>';
    els.homographyPre.textContent = "[ Awaiting scan ]";

    els.topDownloadBtn.disabled = true;
    els.rerunBtn.disabled = true;
    els.clearImageBtn.disabled = true;
    els.copyMatrixBtn.disabled = true;

    els.visualStageContainer.innerHTML = `
      <div class="empty-viewport">
        <svg class="icon-lg" style="color: var(--zinc-400); width: 28px; height: 28px;" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
          <polyline points="14 2 14 8 20 8"></polyline>
          <line x1="12" y1="18" x2="12" y2="12"></line>
          <line x1="9" y1="15" x2="15" y2="15"></line>
        </svg>
        <h3 class="empty-title">No document image loaded</h3>
        <p class="empty-desc">
          Select or drop a photograph to segment the page boundary and rectify its perspective.
          Images are processed strictly in memory and are never saved on the server.
        </p>
        <button type="button" id="empty-select-btn" class="btn btn-primary">Select Document Image</button>
      </div>
    `;
    const emptyBtn = document.getElementById("empty-select-btn");
    if (emptyBtn) {
      emptyBtn.addEventListener("click", () => els.fileInput.click());
    }

    els.pipelineActiveCaption.textContent = "Upload an image in the Scanner tab to inspect live intermediate pipeline stages.";
    els.pipelineStepsContainer.innerHTML = `
      <div class="card">
        <div class="card-body" style="padding: 36px 20px; text-align: center; color: var(--zinc-500); font-size: 12px;">
          No active document scan. Upload an image in the Scanner tab to populate the 5-stage Computer Vision pipeline.
        </div>
      </div>
    `;
  }

  function renderVisualStage() {
    const scan = state.lastScan;
    if (!scan) {
      renderEmptyState();
      return;
    }

    const inDims = `${scan.input_dims[0]} × ${scan.input_dims[1]} px`;
    const outDims = `${scan.output_dims[0]} × ${scan.output_dims[1]} px`;

    if (state.viewMode === "compare") {
      els.inspectionSubtitle.textContent = "Current input photograph alongside perspective-rectified document output.";
      els.visualStageContainer.innerHTML = `
        <div class="compare-grid">
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">Input Document</span>
              <span class="stage-panel-dims">${inDims}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.original}" alt="Original input document">
            </div>
          </div>
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">Scanned Output (${escapeHtml(scan.enhance_mode)})</span>
              <span class="stage-panel-dims">${outDims}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.scanned}" alt="Perspective-rectified scanned document">
            </div>
          </div>
        </div>
      `;
    } else if (state.viewMode === "mask") {
      els.inspectionSubtitle.textContent = "Binary foreground mask and emerald segmentation overlay for the current image.";
      els.visualStageContainer.innerHTML = `
        <div class="compare-grid">
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">Binary Foreground Mask</span>
              <span class="stage-panel-dims">${scan.coverage_pct.toFixed(2)}% foreground</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.mask_binary}" alt="Binary semantic segmentation mask">
            </div>
          </div>
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">Semantic Mask Overlay</span>
              <span class="stage-panel-dims">${escapeHtml(scan.short_label)}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.mask_overlay}" alt="Document mask overlay">
            </div>
          </div>
        </div>
      `;
    } else if (state.viewMode === "corners") {
      els.inspectionSubtitle.textContent = "Detected quadrilateral contour and ordered corner vertices (TL, TR, BR, BL).";
      els.visualStageContainer.innerHTML = `
        <div class="stage-panel">
          <div class="stage-panel-head">
            <span class="stage-panel-title">Quadrilateral Corner Detection (${escapeHtml(scan.corner_method)})</span>
            <span class="stage-panel-dims">${scan.out_of_frame_padded ? "Out-of-frame padded" : "In-frame corners"}</span>
          </div>
          <div class="stage-image-wrap single-view">
            <img src="${scan.images.contour_overlay}" alt="Detected document corners and edges">
          </div>
        </div>
      `;
    } else {
      els.inspectionSubtitle.textContent = "Four-stage Computer Vision progression: input, semantic mask, corners, and rectified scan.";
      els.visualStageContainer.innerHTML = `
        <div class="compare-grid">
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">1. Original Input</span>
              <span class="stage-panel-dims">${inDims}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.original}" alt="Stage 1 Original Input">
            </div>
          </div>
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">2. Semantic Mask Overlay</span>
              <span class="stage-panel-dims">${scan.coverage_pct.toFixed(2)}% coverage</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.mask_overlay}" alt="Stage 2 Semantic Mask Overlay">
            </div>
          </div>
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">3. Corner Localization</span>
              <span class="stage-panel-dims">${escapeHtml(scan.corner_method)}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.contour_overlay}" alt="Stage 3 Corner Localization">
            </div>
          </div>
          <div class="stage-panel">
            <div class="stage-panel-head">
              <span class="stage-panel-title">4. Rectified Document</span>
              <span class="stage-panel-dims">${outDims}</span>
            </div>
            <div class="stage-image-wrap">
              <img src="${scan.images.scanned}" alt="Stage 4 Rectified Document">
            </div>
          </div>
        </div>
      `;
    }
  }

  function renderTelemetryAndAudit() {
    const scan = state.lastScan;
    if (!scan) return;

    updateSelectedModelKpi();
    els.kpiLatency.textContent = `${scan.inference_ms.toFixed(1)} ms`;
    els.kpiLatencySub.textContent = `Post: ${scan.postprocess_ms.toFixed(1)} ms · Total: ${scan.total_ms.toFixed(1)} ms`;

    els.kpiCoverage.textContent = `${scan.coverage_pct.toFixed(2)} %`;
    els.kpiDimsSub.textContent = `Output: ${scan.output_dims[0]} × ${scan.output_dims[1]} px`;

    els.kpiGeometry.classList.add("status-ok");
    els.kpiGeometry.textContent = scan.out_of_frame_padded
      ? "Extended Frame · Rectified"
      : "4 Corners · Rectified";
    els.kpiGeometrySub.textContent = `${scan.corner_method} · Buffer ${scan.buffer_px} px`;

    els.activeFileName.textContent = scan.source_name;
    els.activeFileMeta.textContent = `${scan.input_dims[0]} × ${scan.input_dims[1]} px · ${scan.source_size_kb} KB`;

    els.headerRuntimeMeta.textContent = `Device: ${scan.device.toUpperCase()} · Input ${scan.image_size}×${scan.image_size} · In-Memory Processing`;
    els.auditSummaryLine.textContent = `Method: ${scan.corner_method} · Out-of-Frame Pad: ${scan.out_of_frame_padded ? "Active" : "None"} · Interpolation: INTER_LANCZOS4`;

    const labels = ["TL (Top-Left)", "TR (Top-Right)", "BR (Bottom-Right)", "BL (Bottom-Left)"];
    els.cornersTbody.innerHTML = labels
      .map((lbl, idx) => {
        const s = scan.src_corners[idx];
        const d = scan.dst_corners[idx];
        return `
          <tr>
            <td><span class="font-mono">${lbl}</span></td>
            <td class="num">${s[0]}</td>
            <td class="num">${s[1]}</td>
            <td class="num">${d[0]}</td>
            <td class="num">${d[1]}</td>
          </tr>
        `;
      })
      .join("");

    const matrixText = scan.homography_matrix
      .map((row) => "[ " + row.map((v) => v.toFixed(5).padStart(11, " ")).join(", ") + " ]")
      .join("\n");
    els.homographyPre.textContent = matrixText;

    els.topDownloadBtn.disabled = false;
    els.rerunBtn.disabled = false;
    els.clearImageBtn.disabled = false;
    els.copyMatrixBtn.disabled = false;
  }

  function renderPipelineTab() {
    const scan = state.lastScan;
    if (!scan) return;

    els.pipelineActiveCaption.textContent = `Live intermediate outputs for ${scan.source_name} using ${scan.model_label} (${scan.image_size}×${scan.image_size}).`;

    const stages = [
      {
        idx: "STAGE 01 · PREPROCESSING",
        title: "RGB Decoding & Dataset-Calibrated Normalization",
        desc: "The uploaded photograph is EXIF-transposed into RGB channel order in memory, resized to square model resolution using nearest-neighbor sampling, converted to a float tensor, and standardized with dataset channel statistics.",
        params: `mean = (0.4611, 0.4359, 0.3905) · std = (0.2193, 0.2150, 0.2109) · tensor = (1, 3, ${scan.image_size}, ${scan.image_size})`,
        img: scan.images.original,
        alt: "Original preprocessed image",
      },
      {
        idx: "STAGE 02 · SEMANTIC SEGMENTATION",
        title: "DeepLabV3 Atrous Spatial Pyramid Pooling (ASPP)",
        desc: "The backbone encoder extracts multi-scale features processed by parallel dilated convolutions in the ASPP head, outputting dense 2-channel logits (class 0: background, class 1: document). Argmax yields the binary document region.",
        params: `backbone = ${scan.short_label} · inference_time = ${scan.inference_ms.toFixed(2)} ms · foreground_coverage = ${scan.coverage_pct.toFixed(2)}%`,
        img: scan.images.mask_binary,
        alt: "Binary semantic mask",
      },
      {
        idx: "STAGE 03 · BOUNDARY & EDGE EXTRACTION",
        title: "Extended-Canvas Padding & Canny Contour Isolation",
        desc: "To preserve closed edges when a document touches or exits image boundaries, the predicted mask is placed inside a 2× padded zero canvas before running Canny edge detection (225, 255), elliptical dilation (5×5), and largest-area contour selection.",
        params: `canvas = ${scan.image_size * 2}×${scan.image_size * 2} · Canny(225, 255) · dilate(MORPH_ELLIPSE, 5×5)`,
        img: scan.images.mask_overlay,
        alt: "Mask overlay with extracted boundary",
      },
      {
        idx: "STAGE 04 · CORNER LOCALIZATION",
        title: "Quadrilateral Approximation & Out-of-Frame Recovery",
        desc: "Douglas–Peucker polygon approximation (approxPolyDP) isolates four vertices ordered deterministically as TL, TR, BR, BL. When any vertex lies outside [0, W]×[0, H], minAreaRect computes padding offsets so clipped corners remain intact.",
        params: `corner_method = ${scan.corner_method} · out_of_frame_padded = ${scan.out_of_frame_padded} · buffer = ${scan.buffer_px} px`,
        img: scan.images.contour_overlay,
        alt: "Detected quadrilateral corners",
      },
      {
        idx: "STAGE 05 · PERSPECTIVE RECTIFICATION",
        title: "3×3 Homography & Lanczos-4 Geometric Warping",
        desc: "Ordered source vertices map onto a computed rectangular target canvas preserving maximum edge lengths. OpenCV solves the projective transform H and resamples pixels with Lanczos-4 interpolation, followed by optional readability filtering.",
        params: `output_dims = ${scan.output_dims[0]}×${scan.output_dims[1]} px · flags = INTER_LANCZOS4 · filter = ${scan.enhance_mode}`,
        img: scan.images.scanned,
        alt: "Final rectified document",
      },
    ];

    els.pipelineStepsContainer.innerHTML = stages
      .map(
        (st) => `
        <article class="pipeline-step">
          <div class="pipeline-step-copy">
            <div>
              <div class="pipeline-step-index">${st.idx}</div>
              <h3 class="pipeline-step-title">${st.title}</h3>
              <p class="pipeline-step-desc">${st.desc}</p>
            </div>
            <div class="pipeline-step-params">${st.params}</div>
          </div>
          <div class="pipeline-step-visual">
            <img src="${st.img}" alt="${st.alt}">
          </div>
        </article>
      `
      )
      .join("");
  }

  function renderArchitectureTable(filterQuery = "") {
    const layers = state.info?.system?.pipeline_layers || [];
    const q = filterQuery.trim().toLowerCase();
    const filtered = q
      ? layers.filter(
          (item) =>
            item.layer.toLowerCase().includes(q) ||
            item.module.toLowerCase().includes(q) ||
            item.responsibility.toLowerCase().includes(q)
        )
      : layers;

    if (filtered.length === 0) {
      els.layersTbody.innerHTML = `<tr><td colspan="4" style="color:var(--zinc-500);">No architecture layers match "${escapeHtml(filterQuery)}".</td></tr>`;
      return;
    }

    els.layersTbody.innerHTML = filtered
      .map(
        (item, idx) => `
        <tr>
          <td class="num">${idx + 1}</td>
          <td style="font-weight:600; color:var(--zinc-950);">${escapeHtml(item.layer)}</td>
          <td><span class="font-mono" style="font-weight:500;">${escapeHtml(item.module)}</span></td>
          <td style="color:var(--zinc-700);">${escapeHtml(item.responsibility)}</td>
        </tr>
      `
      )
      .join("");
  }

  function renderSourceExplorer() {
    if (!state.sourceData || !state.sourceData.files.length) return;
    const files = state.sourceData.files;
    if (!state.activeSourcePath) {
      state.activeSourcePath = files[0].path;
    }

    els.sourceMetaLine.textContent = `${state.sourceData.file_count} files · ${state.sourceData.total_lines} lines · Python / PyTorch / FastAPI`;

    els.sourceFileTree.innerHTML = "";
    files.forEach((f) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "explorer-file-btn";
      btn.setAttribute("aria-pressed", String(f.path === state.activeSourcePath));
      btn.innerHTML = `<span class="explorer-file-path">${escapeHtml(f.path)}</span><span class="explorer-file-lines">${f.lines}</span>`;
      btn.addEventListener("click", () => {
        state.activeSourcePath = f.path;
        renderSourceExplorer();
      });
      els.sourceFileTree.appendChild(btn);
    });

    const activeFile = files.find((f) => f.path === state.activeSourcePath) || files[0];
    const lines = activeFile.content.split(/\r?\n/);
    els.sourceCodeViewer.innerHTML = lines
      .map(
        (line, idx) =>
          `<div class="code-line"><span class="code-ln">${idx + 1}</span><span class="code-txt">${escapeHtml(line)}</span></div>`
      )
      .join("");
  }

  async function runScan() {
    if (!state.uploadedFile || state.isScanning) return;
    state.isScanning = true;
    showError(null);
    els.scanViewportCard.classList.add("is-loading");
    els.rerunBtn.disabled = true;
    els.rerunBtn.textContent = "Scanning...";

    try {
      const fd = new FormData();
      fd.append("file", state.uploadedFile);
      fd.append("image_size", String(state.imageSize));
      fd.append("enhance_mode", state.enhanceMode);
      fd.append("buffer_px", String(state.bufferPx));

      const resp = await fetch("/api/scan", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Segmentation request failed.");
      }

      state.lastScan = data;
      renderTelemetryAndAudit();
      renderVisualStage();
      renderPipelineTab();
    } catch (err) {
      showError(err.message || "Unexpected error during scan.");
    } finally {
      state.isScanning = false;
      els.scanViewportCard.classList.remove("is-loading");
      els.rerunBtn.disabled = !state.lastScan;
      els.rerunBtn.textContent = "Run Scan";
    }
  }

  function clearCurrentImage() {
    state.uploadedFile = null;
    state.lastScan = null;
    els.fileInput.value = "";
    showError(null);
    renderEmptyState();
  }

  function downloadActiveScan() {
    if (!state.lastScan) return;
    const link = document.createElement("a");
    const stem = state.lastScan.source_name.replace(/\.[^.]+$/, "");
    link.href = state.lastScan.images.scanned;
    link.download = `${stem}_${state.lastScan.backbone}_${state.lastScan.enhance_mode}.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function setupListeners() {
    els.tabs.forEach((tab) => {
      tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    });

    els.selectFileBtn.addEventListener("click", () => els.fileInput.click());
    els.fileInput.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) {
        state.uploadedFile = f;
        runScan();
      }
    });

    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
    els.dropzone.addEventListener("dragleave", () => {
      els.dropzone.classList.remove("is-dragover");
    });
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("is-dragover");
      const f = e.dataTransfer?.files?.[0];
      if (f) {
        state.uploadedFile = f;
        runScan();
      }
    });

    els.clearImageBtn.addEventListener("click", clearCurrentImage);

    els.resolutionSelector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.imageSize = Number(btn.dataset.size);
        setPressedGroup(els.resolutionSelector, "data-size", state.imageSize);
        updateSelectedModelKpi();
        if (state.uploadedFile) runScan();
      });
    });

    els.enhanceSelector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.enhanceMode = btn.dataset.enhance;
        setPressedGroup(els.enhanceSelector, "data-enhance", state.enhanceMode);
        if (state.uploadedFile) runScan();
      });
    });

    els.bufferSelector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.bufferPx = Number(btn.dataset.buffer);
        setPressedGroup(els.bufferSelector, "data-buffer", state.bufferPx);
        if (state.uploadedFile) runScan();
      });
    });

    els.viewModeSelector.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.viewMode = btn.dataset.view;
        setPressedGroup(els.viewModeSelector, "data-view", state.viewMode);
        if (state.lastScan) renderVisualStage();
      });
    });

    els.rerunBtn.addEventListener("click", runScan);
    els.topDownloadBtn.addEventListener("click", downloadActiveScan);
    els.layerSearch.addEventListener("input", (e) => renderArchitectureTable(e.target.value));

    els.copyMatrixBtn.addEventListener("click", async () => {
      if (!state.lastScan) return;
      try {
        await navigator.clipboard.writeText(els.homographyPre.textContent);
        els.copyMatrixLabel.textContent = "Copied";
        setTimeout(() => {
          els.copyMatrixLabel.textContent = "Copy Matrix";
        }, 1800);
      } catch (_) {}
    });

    els.copySourceBtn.addEventListener("click", async () => {
      const activeFile = state.sourceData?.files?.find((f) => f.path === state.activeSourcePath);
      if (!activeFile) return;
      try {
        await navigator.clipboard.writeText(activeFile.content);
        els.copySourceLabel.textContent = "Copied";
        setTimeout(() => {
          els.copySourceLabel.textContent = "Copy Source";
        }, 1800);
      } catch (_) {}
    });
  }

  async function init() {
    const params = new URLSearchParams(window.location.search);
    const tabParam = params.get("tab");
    const viewParam = params.get("view");
    const enhanceParam = params.get("enhance");

    if (viewParam && ["compare", "mask", "corners", "grid"].includes(viewParam)) {
      state.viewMode = viewParam;
    }
    if (enhanceParam && ["original", "clahe", "bw_adaptive"].includes(enhanceParam)) {
      state.enhanceMode = enhanceParam;
    }

    setPressedGroup(els.viewModeSelector, "data-view", state.viewMode);
    setPressedGroup(els.enhanceSelector, "data-enhance", state.enhanceMode);
    setupListeners();
    renderEmptyState();

    if (tabParam && els.panels[tabParam]) {
      switchTab(tabParam);
    }

    try {
      const [infoResp, sourceResp] = await Promise.all([
        fetch("/api/info"),
        fetch("/api/source"),
      ]);
      state.info = await infoResp.json();
      state.sourceData = await sourceResp.json();

      updateSelectedModelKpi();
      renderArchitectureTable();
      renderSourceExplorer();
    } catch (err) {
      showError("Failed to initialize application metadata: " + err.message);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
