document.addEventListener("DOMContentLoaded", () => {
  // Navbar user dropdown
  const menuBtn = document.getElementById("userMenuBtn");
  const menuList = document.getElementById("userDropdown");
  if (menuBtn && menuList) {
    menuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      menuList.classList.toggle("open");
    });
    document.addEventListener("click", () => menuList.classList.remove("open"));
  }

  // Auth tab switching (Login / Register)
  const tabs = document.querySelectorAll(".auth-tab");
  const panes = document.querySelectorAll(".auth-pane");
  const switchLinks = document.querySelectorAll("[data-switch-tab]");

  const activateTab = (name) => {
    tabs.forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    panes.forEach((p) => p.classList.toggle("active", p.dataset.pane === name));
  };

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab));
  });
  switchLinks.forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      activateTab(link.dataset.switchTab);
    });
  });

  // Show/hide password toggles
  document.querySelectorAll(".pw-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = btn.previousElementSibling;
      if (!input) return;
      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      btn.textContent = showing ? "Show" : "Hide";
    });
  });

  // Drag & drop upload
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("audio_file");
  const fileLabel = document.getElementById("selectedFile");
  const preview = document.getElementById("audioPreview");
  const submitBtn = document.getElementById("analyzeBtn");

  if (dropzone && fileInput) {
    const updateSelection = (file) => {
      if (!file) {
        if (fileLabel) fileLabel.textContent = "";
        if (preview) {
          preview.hidden = true;
          preview.removeAttribute("src");
        }
        return;
      }
      const mb = (file.size / (1024 * 1024)).toFixed(2);
      if (fileLabel) fileLabel.textContent = `${file.name} (${mb} MB)`;
      if (preview) {
        preview.src = URL.createObjectURL(file);
        preview.hidden = false;
      }
      if (submitBtn) submitBtn.disabled = false;
    };

    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("label") || e.target === fileInput) return;
      fileInput.click();
    });

    fileInput.addEventListener("change", () => {
      updateSelection(fileInput.files[0]);
    });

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
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        updateSelection(files[0]);
      }
    });
  }

  // Dashboard Detection Overview line chart (offline canvas renderer)
  const canvas = document.getElementById("overviewChart");
  if (canvas && canvas.dataset.chart) {
    drawOverviewChart(canvas, JSON.parse(canvas.dataset.chart));
    window.addEventListener("resize", () =>
      drawOverviewChart(canvas, JSON.parse(canvas.dataset.chart))
    );
  }
});

function drawOverviewChart(canvas, data) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(rect.width, 280);
  const height = Math.max(rect.height, 190);

  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 18, right: 18, bottom: 32, left: 36 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxData = Math.max(...data.real, ...data.fake, 4);
  const yMax = Math.ceil(maxData / 5) * 5 || 5;
  const steps = 4;

  // Grid lines & Y labels
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#8ea3c3";
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;

  for (let i = 0; i <= steps; i++) {
    const val = Math.round((yMax / steps) * i);
    const y = pad.top + plotH - (i / steps) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(String(val), pad.left - 8, y + 4);
  }

  // X labels
  const count = data.labels.length;
  const getX = (i) =>
    count <= 1 ? pad.left + plotW / 2 : pad.left + (i / (count - 1)) * plotW;
  const getY = (val) => pad.top + plotH - (val / yMax) * plotH;

  ctx.textAlign = "center";
  data.labels.forEach((lbl, i) => {
    ctx.fillText(lbl, getX(i), height - 10);
  });

  const drawLine = (values, color, fill) => {
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = getX(i);
      const y = getY(v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Soft area fill
    ctx.lineTo(getX(values.length - 1), pad.top + plotH);
    ctx.lineTo(getX(0), pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();

    // Data dots
    values.forEach((v, i) => {
      ctx.beginPath();
      ctx.arc(getX(i), getY(v), 3.6, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    });
  };

  drawLine(data.real, "#16c76d", "rgba(22, 199, 109, 0.10)");
  drawLine(data.fake, "#f04438", "rgba(240, 68, 56, 0.08)");
}
