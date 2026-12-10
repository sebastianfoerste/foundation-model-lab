/* Application router, theme toggle, native modal dialog management, and view orchestration. */

import { announceStatus, escapeHtml, loadRuntimeState, renderMarkdown } from "./api.js";
import { renderDataPipeline } from "./views/data-pipeline.js";
import { renderSafetyAndQuant } from "./views/evals-safety.js";
import { renderLifecycle } from "./views/lifecycle.js";
import { renderOverview } from "./views/overview.js";
import { renderPlayground } from "./views/playground.js";
import { renderPolicyWorkbench } from "./views/policy-engagement.js";

const ROUTES = {
  overview: { title: "Overview & Fit", render: renderOverview },
  data: { title: "Data & Tokenizer", render: renderDataPipeline },
  lifecycle: { title: "Pretrain, SFT & DPO", render: renderLifecycle },
  safety: { title: "Evals, Safety & Scaling", render: renderSafetyAndQuant },
  playground: { title: "Live Checkpoint Lab", render: renderPlayground },
  policy: { title: "Global Policy & Playbooks", render: renderPolicyWorkbench },
};

function setupThemeToggle() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const btn = document.getElementById("theme-toggle");
  const label = document.getElementById("theme-label");
  const mql = window.matchMedia("(prefers-color-scheme: dark)");

  function getStored() {
    try {
      const val = localStorage.getItem("color-scheme");
      return val === "light" || val === "dark" ? val : null;
    } catch {
      return null;
    }
  }

  function applyTheme() {
    const stored = getStored();
    meta.content = stored || "light dark";
    if (stored) {
      document.documentElement.dataset.theme = stored;
    } else {
      delete document.documentElement.dataset.theme;
    }
    const resolved = stored || (mql.matches ? "dark" : "light");
    label.textContent = stored ? `Theme: ${stored === "dark" ? "Dark" : "Light"}` : `Theme: System (${resolved})`;
    btn.setAttribute("aria-label", `Switch to ${resolved === "dark" ? "light" : "dark"} theme`);
  }

  btn.addEventListener("click", () => {
    const stored = getStored();
    const systemScheme = mql.matches ? "dark" : "light";
    const currentRendered = stored || systemScheme;
    const target = currentRendered === "dark" ? "light" : "dark";
    try {
      if (target === systemScheme) {
        localStorage.removeItem("color-scheme");
      } else {
        localStorage.setItem("color-scheme", target);
      }
    } catch {
      // Still apply DOM state even when storage is blocked
      meta.content = target;
      label.textContent = `Theme: ${target === "dark" ? "Dark" : "Light"}`;
      return;
    }
    applyTheme();
  });

  mql.addEventListener("change", applyTheme);
  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") applyTheme();
  });
  applyTheme();
}

function setupArtifactDialog() {
  const dialog = document.getElementById("artifact-dialog");
  const titleEl = document.getElementById("dialog-title");
  const bodyEl = document.getElementById("dialog-body");
  const closeBtn = document.getElementById("dialog-close");
  const printBtn = document.getElementById("dialog-print");
  const dlBtn = document.getElementById("dialog-download");

  let activeFilename = "artifact.md";
  let activeContent = "";

  closeBtn.addEventListener("click", () => dialog.close("close"));
  dialog.addEventListener("close", () => {
    dialog.returnValue = "";
  });

  printBtn.addEventListener("click", () => window.print());
  dlBtn.addEventListener("click", () => {
    const blob = new Blob([activeContent], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = activeFilename;
    a.click();
    URL.revokeObjectURL(url);
    announceStatus(`Download requested for ${activeFilename}`);
  });

  // Fallback for browsers without native dialog closedby="any"
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e)) dialog.close();
    });
  }

  return function openArtifactDialog(title, markdownText, filename) {
    activeFilename = filename;
    activeContent = markdownText;
    titleEl.textContent = title;
    bodyEl.innerHTML = renderMarkdown(markdownText);
    dialog.showModal();
  };
}

function parseHashRoute() {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [pathPart, queryPart = ""] = raw.split("?");
  const cleaned = pathPart.trim();
  return {
    route: ROUTES[cleaned] ? cleaned : "overview",
    query: new URLSearchParams(queryPart),
  };
}

async function init() {
  setupThemeToggle();
  const openArtifactDialog = setupArtifactDialog();
  const root = document.getElementById("view-root");
  const badge = document.getElementById("engine-badge");
  const badgeText = document.getElementById("engine-badge-text");
  const navLinks = Array.from(document.querySelectorAll(".nav-link[data-route]"));

  let state;
  try {
    state = await loadRuntimeState();
  } catch (err) {
    root.innerHTML = `<div class="card"><h1 id="main-heading" tabindex="-1">Failed to load model bundle</h1><p class="muted">${escapeHtml(err.message)}</p></div>`;
    return;
  }

  if (state.live) {
    badge.dataset.tone = "live";
    const pyTag = state.health?.pythonVersion ? `Py ${state.health.pythonVersion.split(".").slice(0, 2).join(".")}` : "";
    const torchTag = state.health?.torchVersion ? `PyTorch ${state.health.torchVersion.split("+")[0]}` : "PyTorch";
    const devTag = (state.health?.device || "cpu").toUpperCase();
    badgeText.textContent = `Live ${torchTag}${pyTag ? ` · ${pyTag}` : ""} · ${devTag} · 5 Checkpoints`;
  } else {
    badge.dataset.tone = "snapshot";
    badgeText.textContent = "Static Snapshot Mode (Start `fm-lab serve` for live inference)";
  }

  const ctx = {
    ...state,
    openArtifactDialog,
    navigateTo: (route) => {
      window.location.hash = `#/${route}`;
    },
  };

  function renderCurrentRoute(focusHeading = false) {
    const { route: key, query } = parseHashRoute();
    const spec = ROUTES[key];
    document.title = `${spec.title} | Frontier Lifecycle Lab`;
    navLinks.forEach((link) => {
      if (link.dataset.route === key) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    });
    spec.render(root, { ...ctx, routeQuery: query });
    if (focusHeading) {
      document.getElementById("main-heading")?.focus();
    }
  }

  window.addEventListener("hashchange", () => renderCurrentRoute(true));
  renderCurrentRoute(false);
}

init();
