// Fast full-text tooltip for remembered strings. The native `title` delay is browser-controlled, so use our own.
// Two targets: (1) rows of the RememberStrings View History popup in clamped mode (`.slowargo-history-text.clamped`),
// (2) the `string` textarea of a RememberStrings node, only while its text is cut off (scrolls).
// The popup is a plain fixed DOM element (`pointer-events: none`). Legacy (non-Vue) canvas only. Self-registers.
import { app } from "../../scripts/app.js";
import { getSetting, MODE_NEVER, MODE_BYPASS, SETTING_SKIP_INACTIVE } from "./hoverToFront.js";

const LOG_PREFIX = "[string-tooltip]";
const SETTING_DELAY = "Slowargo.StringTooltip.DelayMs";
const DEFAULT_DELAY_MS = 150;
const DWELL_SLOP_PX = 4;
const POINTER_GAP = 16;
const MARGIN = 8;
const HISTORY_ROW = ".slowargo-history-text.clamped";

// textarea -> RememberStrings node, filled in nodeCreated so subgraph nodes work and moves need no graph scan.
const textareaNodes = new WeakMap();

const tagNode = (node) => {
    const widget = node.widgets?.find((w) => w.name === "string");
    const root = widget?.element ?? widget?.inputEl;
    const el = root?.tagName === "TEXTAREA" ? root : root?.querySelector?.("textarea");
    if (!el) return console.warn(`${LOG_PREFIX} no textarea found for node ${node.id}`);
    textareaNodes.set(el, node);
    console.log(`${LOG_PREFIX} tagged textarea of node ${node.id}`);
};

// Text to show for the hovered element, or null when it should not pop up.
const tipTextOf = (el) => {
    const row = el.closest?.(HISTORY_ROW);
    if (row) return { key: row, text: row.textContent };
    if (el.tagName !== "TEXTAREA") return null;
    const node = textareaNodes.get(el);
    if (!node || document.activeElement === el) return null; // not while editing
    if (el.scrollHeight <= el.clientHeight + 1) return null;
    const inactive = node.mode === MODE_NEVER || node.mode === MODE_BYPASS;
    if (inactive && getSetting(SETTING_SKIP_INACTIVE, true)) return null;
    return { key: el, text: el.value };
};

const setup = () => {
    const popup = document.createElement("div");
    Object.assign(popup.style, {
        position: "fixed", zIndex: "2147483000", pointerEvents: "none", display: "none",
        background: "#222", border: "1px solid #666", borderRadius: "4px", padding: "6px 8px",
        boxShadow: "0 4px 16px rgba(0,0,0,0.6)", color: "#ddd", font: "12px/1.4 sans-serif",
        whiteSpace: "pre-wrap", overflowWrap: "anywhere", overflow: "hidden",
        maxWidth: "min(640px, 60vw)", maxHeight: "70vh",
    });
    document.body.appendChild(popup);

    let timer = null;
    let pending = null; // { key, text }
    let startXY = null;
    let lastEvent = null;
    let shownKey = null;

    const hide = () => {
        popup.style.display = "none";
        shownKey = null;
    };
    const cancel = () => {
        clearTimeout(timer);
        timer = null;
        pending = null;
    };
    const reset = () => {
        cancel();
        hide();
    };

    const fire = () => {
        const tip = pending;
        cancel();
        if (!tip || !tip.key.isConnected || !tip.text) return;
        popup.textContent = tip.text;
        popup.style.display = "block";
        const { width, height } = popup.getBoundingClientRect();
        const e = lastEvent;
        let left = e.clientX + POINTER_GAP;
        if (left + width > window.innerWidth - MARGIN) left = e.clientX - POINTER_GAP - width;
        left = Math.max(MARGIN, left);
        const top = Math.max(MARGIN, Math.min(e.clientY + POINTER_GAP, window.innerHeight - height - MARGIN));
        popup.style.left = `${left}px`;
        popup.style.top = `${top}px`;
        shownKey = tip.key;
    };

    document.addEventListener(
        "mousemove",
        (e) => {
            const delay = getSetting(SETTING_DELAY, DEFAULT_DELAY_MS);
            if (delay < 0 || e.buttons) return reset();
            const tip = tipTextOf(e.target);
            if (!tip) return reset();
            lastEvent = e;
            if (shownKey === tip.key) return; // already showing; stays where it first appeared
            if (shownKey) hide();
            const moved = pending && Math.hypot(e.clientX - startXY[0], e.clientY - startXY[1]);
            if (pending?.key === tip.key && moved <= DWELL_SLOP_PX) return;
            cancel();
            pending = tip;
            startXY = [e.clientX, e.clientY];
            timer = setTimeout(fire, delay);
        },
        { passive: true },
    );
    document.addEventListener("mousedown", reset, true);
    document.addEventListener("wheel", reset, { passive: true, capture: true });
    document.addEventListener("scroll", reset, { passive: true, capture: true });
    document.addEventListener("keydown", reset, true);
    document.addEventListener("mouseleave", reset);
    window.addEventListener("blur", reset);
    console.log(`${LOG_PREFIX} ready`);
};

app.registerExtension({
    name: "Slowargo.StringTooltip",
    settings: [
        {
            id: SETTING_DELAY,
            category: ["Slowargo", "String Tooltip", "DelayMs"],
            name: "Hover delay before showing the full remembered string (ms; 0 = immediate, negative = disabled)",
            type: "number",
            defaultValue: DEFAULT_DELAY_MS,
        },
    ],
    nodeCreated(node) {
        if (node.comfyClass === "RememberStrings") tagNode(node);
    },
    setup,
});
