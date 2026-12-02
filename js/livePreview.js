import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// Floating live preview: shows the sampler preview frames of whichever node is currently sending them, in a
// window docked under the Run toolbar. It only reads the frontend's b_preview_with_metadata event, so the nodes'
// own previews are untouched. Frames are decoded straight onto a canvas: no object URLs are created or revoked.

const LOG_PREFIX = "[LivePreview]";
const SETTING_ENABLED = "Slowargo.LivePreview.Enabled";
const SETTING_AUTO_COLLAPSE = "Slowargo.LivePreview.AutoCollapse";
const LAYOUT_KEY = "slowargo.livePreview.layout";
const DEFAULT_SIZE = { width: 320, height: 320 };
const MIN_SIZE = 120;
const ANCHOR_GAP = 6;
const ANCHOR_POLL_MS = 500;
const VIEWPORT_MARGIN = 4;
const MAX_REMEMBERED_PROMPTS = 20;

const getSetting = (id, fallback) => {
    try {
        const value = app.extensionManager?.setting?.get?.(id) ?? app.ui?.settings?.getSettingValue?.(id);
        return value ?? fallback;
    } catch {
        return fallback;
    }
};

const loadLayout = () => {
    try {
        const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) ?? "null");
        if (saved && typeof saved === "object") return { snapped: true, ...DEFAULT_SIZE, ...saved };
    } catch { /* fall through to the default */ }
    return { snapped: true, ...DEFAULT_SIZE };
};

const state = {
    layout: loadLayout(),
    collapsed: false,
    userCollapsed: false,   // collapsed by hand during the current run session: don't auto-expand again
    idle: true,             // no prompt running and the queue is empty
    activePromptId: null,
    hasFrame: false,
    source: null,           // { nodeId, displayNodeId, promptId } of the latest frame
    progress: new Map(),    // raw node id -> { value, max } for the active prompt
    latestBlob: null,
    dirty: false,           // latestBlob not drawn yet
    decoding: false,
    pendingBlob: null,
    prompts: new Map(),     // prompt id -> api prompt (output), for node titles
};

let root, header, titleEl, collapseBtn, canvas, ctx;

// Titles come from the queued API prompt: its ids are the same execution ids the frames carry, subgraphs
// flattened, and it stays right even if the user switches workflow tab during the run.
const wrapQueuePrompt = () => {
    const original = api.queuePrompt;
    if (typeof original !== "function" || original.__slowargoLivePreview) return;
    const wrapped = async function (number, data, ...rest) {
        const result = await original.call(this, number, data, ...rest);
        try {
            if (result?.prompt_id && data?.output) {
                state.prompts.set(result.prompt_id, data.output);
                while (state.prompts.size > MAX_REMEMBERED_PROMPTS) {
                    state.prompts.delete(state.prompts.keys().next().value);
                }
            }
        } catch { /* titles are cosmetic */ }
        return result;
    };
    wrapped.__slowargoLivePreview = true;
    api.queuePrompt = wrapped;
};

// Container titles for a subgraph path such as "12:5", resolved on the open workflow. Only used when the open
// workflow's leaf node matches the prompt's class, so a different tab never yields a wrong chain.
const containerChain = (displayId, classType) => {
    const parts = String(displayId).split(":");
    if (parts.length < 2) return "";
    try {
        let graph = app.rootGraph;
        const names = [];
        for (let i = 0; i < parts.length; i++) {
            const node = graph?.getNodeById?.(parts[i]) ?? graph?.getNodeById?.(Number(parts[i]));
            if (!node) return "";
            if (i === parts.length - 1) return node.type === classType ? names.join(" ▸ ") : "";
            names.push(node.title || node.type);
            graph = node.subgraph;
        }
    } catch { /* fall through */ }
    return "";
};

const describeSource = () => {
    const src = state.source;
    if (!src) return "Live Preview";
    const displayId = src.displayNodeId ?? src.nodeId;
    const entry = state.prompts.get(src.promptId)?.[displayId] ?? state.prompts.get(src.promptId)?.[src.nodeId];
    let title = entry?._meta?.title || entry?.class_type;
    if (!title) {
        // Not queued from this page load: fall back to the open workflow
        try {
            title = app.rootGraph?.getNodeById?.(Number(displayId))?.title;
        } catch { /* ignore */ }
    }
    const chain = containerChain(displayId, entry?.class_type);
    let text = `${chain ? chain + " ▸ " : ""}${title ?? "Node"} #${displayId}`;
    const progress = state.progress.get(String(src.nodeId));
    if (progress?.max) text += ` · ${progress.value}/${progress.max}`;
    return text;
};

const updateHeader = () => {
    if (!titleEl) return;
    const text = describeSource();
    titleEl.textContent = text;
    titleEl.title = text;
};

// ---- layout ----

const saveLayout = () => {
    try {
        localStorage.setItem(LAYOUT_KEY, JSON.stringify(state.layout));
    } catch { /* ignore quota errors */ }
};

const findAnchor = () => {
    const bar = document.querySelector(".actionbar-container");
    if (!bar) return null;
    const card = bar.closest('[data-testid="action-bar-card"]') ?? bar;
    const rect = card.getBoundingClientRect();
    if (!(rect.width > 0 && rect.height > 0)) return null;
    // The queue progress overlay drops down right under the toolbar while a run is active: sit below it
    let bottom = rect.bottom;
    const overlay = document.querySelector('[data-testid="queue-progress-overlay"]');
    const o = overlay?.getBoundingClientRect();
    if (o && o.width > 0 && o.height > 0 && o.top >= rect.top && o.top - rect.bottom < 40) bottom = o.bottom;
    return { right: rect.right, bottom };
};

const clamp = (value, min, max) => Math.max(min, Math.min(value, Math.max(min, max)));

const applyLayout = () => {
    if (!root) return;
    const width = Math.max(MIN_SIZE, state.layout.width);
    const height = Math.max(MIN_SIZE, state.layout.height);
    if (!state.collapsed) {
        root.style.width = `${width}px`;
        root.style.height = `${height}px`;
    }
    const boxWidth = root.offsetWidth || width;
    const boxHeight = root.offsetHeight || height;
    let left, top;
    if (state.layout.snapped) {
        const anchor = findAnchor();
        if (anchor) {
            left = anchor.right - boxWidth;
            top = anchor.bottom + ANCHOR_GAP;
        } else {
            left = window.innerWidth - boxWidth - 16;
            top = 56;
        }
    } else {
        left = state.layout.left ?? 0;
        top = state.layout.top ?? 0;
    }
    left = clamp(left, VIEWPORT_MARGIN, window.innerWidth - boxWidth - VIEWPORT_MARGIN);
    // Keep at least the header on screen so it can always be dragged back
    const headerHeight = Math.min(boxHeight, header?.offsetHeight ?? 24);
    top = clamp(top, VIEWPORT_MARGIN, window.innerHeight - headerHeight - VIEWPORT_MARGIN);
    root.style.left = `${left}px`;
    root.style.top = `${top}px`;
};

// ---- rendering ----

const drawLatest = async () => {
    if (state.decoding || !state.latestBlob || state.collapsed || document.hidden || root?.hidden) return;
    state.decoding = true;
    try {
        while (state.dirty && state.latestBlob) {
            const blob = state.latestBlob;
            state.dirty = false;
            let bitmap;
            try {
                bitmap = await createImageBitmap(blob);
            } catch (e) {
                // Not every packet is an image this browser can decode; keep the previous frame
                continue;
            }
            try {
                if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
                    canvas.width = bitmap.width;
                    canvas.height = bitmap.height;
                }
                ctx.drawImage(bitmap, 0, 0);
            } finally {
                bitmap.close();
            }
        }
    } finally {
        state.decoding = false;
    }
};

const setCollapsed = (collapsed) => {
    state.collapsed = collapsed;
    root.classList.toggle("slowargo-live-preview--collapsed", collapsed);
    collapseBtn.textContent = collapsed ? "▸" : "▾";
    collapseBtn.title = collapsed ? "Expand" : "Collapse";
    if (collapsed) {
        root.style.width = "";
        root.style.height = "";
    }
    applyLayout();
    if (!collapsed) drawLatest();
};

const updateVisibility = () => {
    if (!root) return;
    const wasHidden = root.hidden;
    root.hidden = !getSetting(SETTING_ENABLED, true) || !state.hasFrame;
    if (root.hidden) return;
    // Reopening shows the last frame rather than the collapsed bar
    if (wasHidden && state.collapsed) setCollapsed(false);
    applyLayout();
    drawLatest();
};

const setEnabled = (enabled) => app.extensionManager.setting.set(SETTING_ENABLED, enabled);

// ---- events ----

const onPreview = (event) => {
    const detail = event.detail;
    if (!detail?.blob) return;
    if (!getSetting(SETTING_ENABLED, true)) return;
    state.source = {
        nodeId: detail.nodeId,
        displayNodeId: detail.displayNodeId ?? detail.nodeId,
        promptId: detail.jobId,
    };
    if (detail.jobId && !state.activePromptId) state.activePromptId = detail.jobId;
    state.latestBlob = detail.blob;
    state.dirty = true;
    if (!state.hasFrame) {
        state.hasFrame = true;
        updateVisibility();
    }
    if (state.collapsed && !state.userCollapsed) setCollapsed(false);
    updateHeader();
    drawLatest();
};

const onProgress = (event) => {
    const { value, max, node, prompt_id } = event.detail ?? {};
    if (node == null) return;
    if (prompt_id && state.activePromptId && prompt_id !== state.activePromptId) return;
    state.progress.set(String(node), { value, max });
    if (state.source && String(state.source.nodeId) === String(node)) updateHeader();
};

const onExecutionStart = (event) => {
    state.idle = false;
    state.activePromptId = event.detail?.prompt_id ?? null;
    state.progress.clear();
};

const onExecutionEnd = () => {
    state.activePromptId = null;
};

// status is the source of truth for the end of a run session: it still arrives after a dropped socket or a server
// restart that loses execution_success. queue_remaining counts the running prompt, so 0 means nothing runs.
const onStatus = (event) => {
    const remaining = event.detail?.exec_info?.queue_remaining;
    if (typeof remaining !== "number") return;
    state.idle = remaining === 0;
    if (state.idle) {
        state.activePromptId = null;
        state.userCollapsed = false;
    }
};

// Auto-collapse: any click outside the window (canvas, workflow tabs, panels...) or key press while nothing is running
const MODIFIER_KEYS = new Set(["Shift", "Control", "Alt", "Meta"]);

const onDocumentInput = (event) => {
    if (event.type === "keydown" && MODIFIER_KEYS.has(event.key)) return;
    if (!root || root.hidden || state.collapsed) return;
    if (!getSetting(SETTING_AUTO_COLLAPSE, true)) return;
    if (!state.idle || state.activePromptId) return;
    if (root.contains(event.target)) return;
    setCollapsed(true);
};

// ---- DOM ----

const makeButton = (text, title, onClick) => {
    const btn = document.createElement("span");
    btn.className = "slowargo-live-preview__btn";
    btn.textContent = text;
    btn.title = title;
    btn.addEventListener("pointerdown", (e) => e.stopPropagation());
    btn.addEventListener("click", (e) => {
        e.stopPropagation();
        onClick();
    });
    return btn;
};

const injectStyle = () => {
    const style = document.createElement("style");
    style.textContent = `
.slowargo-live-preview {
    position: fixed; z-index: 900; display: flex; flex-direction: column; box-sizing: border-box;
    min-width: ${MIN_SIZE}px; min-height: ${MIN_SIZE}px; resize: both; overflow: hidden;
    background: var(--comfy-menu-bg, #202020); color: var(--fg-color, #ddd);
    border: 1px solid var(--border-color, #444); border-radius: 8px; box-shadow: 0 4px 16px rgba(0,0,0,.4);
    font: 12px sans-serif; user-select: none;
}
.slowargo-live-preview[hidden] { display: none; }
.slowargo-live-preview--collapsed { resize: none; min-height: 0; height: auto; width: auto; max-width: 320px; }
.slowargo-live-preview--collapsed .slowargo-live-preview__body { display: none; }
.slowargo-live-preview__header {
    display: flex; align-items: center; gap: 4px; padding: 3px 6px; cursor: move; flex: none;
    border-bottom: 1px solid var(--border-color, #444);
}
.slowargo-live-preview--collapsed .slowargo-live-preview__header { border-bottom: none; }
.slowargo-live-preview__title { flex: 1; min-width: 0; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.slowargo-live-preview__btn { cursor: pointer; padding: 0 4px; border-radius: 4px; opacity: .75; }
.slowargo-live-preview__btn:hover { opacity: 1; background: rgba(127,127,127,.25); }
.slowargo-live-preview__body { flex: 1; min-height: 0; display: flex; padding: 4px; }
.slowargo-live-preview__body canvas { width: 100%; height: 100%; object-fit: contain; display: block; }
`;
    document.head.appendChild(style);
};

const buildDom = () => {
    injectStyle();
    root = document.createElement("div");
    root.className = "slowargo-live-preview";
    root.hidden = true;

    header = document.createElement("div");
    header.className = "slowargo-live-preview__header";
    titleEl = document.createElement("span");
    titleEl.className = "slowargo-live-preview__title";
    titleEl.textContent = "Live Preview";
    const resetBtn = makeButton("⌖", "Dock under the Run toolbar", () => {
        state.layout = { snapped: true, width: state.layout.width, height: state.layout.height };
        saveLayout();
        applyLayout();
    });
    collapseBtn = makeButton("▾", "Collapse", () => {
        const collapsed = !state.collapsed;
        state.userCollapsed = collapsed && !state.idle;
        setCollapsed(collapsed);
    });
    const closeBtn = makeButton("✕", "Close (reopen from the canvas right-click menu)", () => setEnabled(false));
    header.append(titleEl, resetBtn, collapseBtn, closeBtn);

    const body = document.createElement("div");
    body.className = "slowargo-live-preview__body";
    canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 1;
    ctx = canvas.getContext("2d");
    body.append(canvas);
    root.append(header, body);

    // Header drag (pointer capture, so the canvas below never sees it); a header click toggles when collapsed
    let drag = null;
    header.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        const rect = root.getBoundingClientRect();
        drag = { dx: e.clientX - rect.left, dy: e.clientY - rect.top, x: e.clientX, y: e.clientY, moved: false };
        try {
            header.setPointerCapture(e.pointerId);
        } catch { /* synthetic events carry no active pointer */ }
        e.preventDefault();
    });
    header.addEventListener("pointermove", (e) => {
        if (!drag) return;
        if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 3) return;
        drag.moved = true;
        state.layout.snapped = false;
        state.layout.left = e.clientX - drag.dx;
        state.layout.top = e.clientY - drag.dy;
        applyLayout();
    });
    const endDrag = (e) => {
        if (!drag) return;
        const { moved } = drag;
        drag = null;
        if (header.hasPointerCapture?.(e.pointerId)) header.releasePointerCapture(e.pointerId);
        if (moved) {
            const rect = root.getBoundingClientRect();
            state.layout.left = rect.left;
            state.layout.top = rect.top;
            saveLayout();
        } else if (state.collapsed && e.type === "pointerup") {
            state.userCollapsed = false;
            setCollapsed(false);
        }
    };
    header.addEventListener("pointerup", endDrag);
    header.addEventListener("pointercancel", endDrag);

    // Keep wheel and menus off the graph; pointerdown still bubbles so "click outside" handlers close menus
    for (const type of ["wheel", "contextmenu", "dblclick"]) {
        root.addEventListener(type, (e) => e.stopPropagation());
    }

    // Persist the size the user drags with the CSS resize handle. A resize undocks first: docked, the right edge is
    // pinned to the toolbar and the bottom-right grip could only shrink the window.
    let lastSize = `${state.layout.width}x${state.layout.height}`;
    let saveTimer = 0;
    new ResizeObserver(() => {
        if (root.hidden || state.collapsed) return;
        const width = Math.round(root.offsetWidth);
        const height = Math.round(root.offsetHeight);
        const size = `${width}x${height}`;
        if (size === lastSize || !width || !height) return;
        lastSize = size;
        if (state.layout.snapped) {
            const rect = root.getBoundingClientRect();
            Object.assign(state.layout, { snapped: false, left: rect.left, top: rect.top });
        }
        state.layout.width = width;
        state.layout.height = height;
        clearTimeout(saveTimer);
        saveTimer = setTimeout(saveLayout, 300);
    }).observe(root);

    document.body.append(root);
};

let setupDone = false;
const setup = () => {
    if (setupDone) return;
    setupDone = true;
    buildDom();
    wrapQueuePrompt();
    api.addEventListener("b_preview_with_metadata", onPreview);
    api.addEventListener("progress", onProgress);
    api.addEventListener("execution_start", onExecutionStart);
    for (const type of ["execution_success", "execution_error", "execution_interrupted"]) {
        api.addEventListener(type, onExecutionEnd);
    }
    api.addEventListener("status", onStatus);
    document.addEventListener("pointerdown", onDocumentInput, true);
    document.addEventListener("keydown", onDocumentInput, true);
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden) drawLatest();
    });
    window.addEventListener("resize", () => applyLayout());
    // The toolbar moves when side panels open or it is dragged; a cheap poll follows it while docked
    setInterval(() => {
        if (root && !root.hidden && state.layout.snapped) applyLayout();
    }, ANCHOR_POLL_MS);
    console.log(`${LOG_PREFIX} ready`);
};

app.registerExtension({
    name: "Slowargo.LivePreview",
    settings: [
        {
            id: SETTING_ENABLED,
            category: ["Slowargo", "Live Preview", "Enabled"],
            name: "Floating live preview of the running sampler",
            type: "boolean",
            defaultValue: true,
            onChange: () => updateVisibility(),
        },
        {
            id: SETTING_AUTO_COLLAPSE,
            category: ["Slowargo", "Live Preview", "AutoCollapse"],
            name: "Collapse the live preview on a click outside it or a key press once nothing is running",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup,
    getCanvasMenuItems() {
        const enabled = getSetting(SETTING_ENABLED, true);
        const content = enabled ? "Hide Live Preview" : "Show Live Preview";
        return [null, { content, callback: () => setEnabled(!enabled) }];
    },
});
