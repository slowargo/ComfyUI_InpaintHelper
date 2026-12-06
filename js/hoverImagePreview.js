// Hover a node's image preview area to pop a large copy of the image beside the pointer.
// Image lookup matches the Ctrl+X "Open Image" command: the node's ImagePreviewWidget -> node.imgs[0].currentSrc.
// The popup is a plain DOM element above everything, so it always sits over a node raised by hoverToFront.js.
// Legacy (non-Vue) canvas only. Self-registers its own extension.
import { app } from "../../scripts/app.js";
import {
    getSetting, isGraphTarget, nodeUnderPointer, busy, MODE_NEVER, MODE_BYPASS, SETTING_SKIP_INACTIVE,
} from "./hoverToFront.js";

const LOG_PREFIX = "[hover-image-preview]";
const SETTING_ENABLED = "Slowargo.HoverImagePreview.Enabled";
const SETTING_DELAY = "Slowargo.HoverImagePreview.DelayMs";
const SETTING_MAX_PCT = "Slowargo.HoverImagePreview.MaxViewportPercent";
// Later than hoverToFront's default (200 ms) so the node is raised before the popup appears.
const DEFAULT_DELAY_MS = 300;
const DEFAULT_MAX_PCT = 80;
const DWELL_SLOP_PX = 4;
const POINTER_GAP = 16;
const MARGIN = 8;

// The node's image preview widget, when the canvas point lies inside its area.
const previewWidgetAt = (node, x, y) => {
    const widget = node.widgets?.find((w) => w.constructor.name === "ImagePreviewWidget");
    if (!widget || !node.imgs?.length) return null;
    const lx = x - node.pos[0];
    const ly = y - node.pos[1];
    const top = widget.y ?? 0;
    const height = widget.computedHeight ?? widget.height ?? 0;
    return lx >= 0 && lx <= node.size[0] && ly >= top && ly <= top + height ? widget : null;
};

const imageUrlOf = (node) => node.imgs?.[0]?.currentSrc || null;

const setup = () => {
    const popup = document.createElement("div");
    const img = document.createElement("img");
    Object.assign(popup.style, {
        position: "fixed", zIndex: "2147483000", pointerEvents: "none", display: "none",
        background: "#222", border: "1px solid #666", borderRadius: "4px", padding: "4px",
        boxShadow: "0 4px 16px rgba(0,0,0,0.6)",
    });
    Object.assign(img.style, { display: "block", objectFit: "contain" });
    popup.appendChild(img);
    document.body.appendChild(popup);

    let timer = null;
    let pendingNode = null;
    let startXY = null;
    let lastEvent = null;
    let shownNode = null;

    const hide = () => {
        popup.style.display = "none";
        img.removeAttribute("src");
        shownNode = null;
    };
    const cancel = () => {
        clearTimeout(timer);
        timer = null;
        pendingNode = null;
    };
    const reset = () => {
        cancel();
        hide();
    };

    // Fit the image into the viewport share and park the popup beside the pointer; fixed once shown.
    const place = (x, y) => {
        const pct = Math.min(100, Math.max(10, getSetting(SETTING_MAX_PCT, DEFAULT_MAX_PCT))) / 100;
        const maxW = window.innerWidth * pct;
        const maxH = window.innerHeight * pct;
        const scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight);
        const w = Math.round(img.naturalWidth * scale);
        const h = Math.round(img.naturalHeight * scale);
        img.style.width = `${w}px`;
        img.style.height = `${h}px`;
        const boxW = w + 10;
        const boxH = h + 10;
        // Prefer the right of the pointer, else the left; clamp vertically.
        let left = x + POINTER_GAP;
        if (left + boxW > window.innerWidth - MARGIN) left = x - POINTER_GAP - boxW;
        left = Math.max(MARGIN, left);
        const top = Math.max(MARGIN, Math.min(y - boxH / 2, window.innerHeight - boxH - MARGIN));
        popup.style.left = `${left}px`;
        popup.style.top = `${top}px`;
    };

    const fire = () => {
        const canvas = app.canvas;
        const node = pendingNode;
        cancel();
        if (!canvas?.graph || !node || busy(canvas)) return;
        const e = lastEvent;
        const [x, y] = canvas.convertEventToCanvasOffset(e);
        if (nodeUnderPointer(canvas, e) !== node || !previewWidgetAt(node, x, y)) return;
        const url = imageUrlOf(node);
        if (!url) return;
        shownNode = node;
        img.onload = () => {
            if (shownNode !== node) return;
            place(e.clientX, e.clientY);
            popup.style.display = "block";
        };
        img.src = url;
    };

    document.addEventListener(
        "mousemove",
        (e) => {
            const canvas = app.canvas;
            if (!canvas?.graph || !getSetting(SETTING_ENABLED, true)) return reset();
            if (e.buttons || !isGraphTarget(canvas, e.target) || busy(canvas)) return reset();
            const delay = getSetting(SETTING_DELAY, DEFAULT_DELAY_MS);
            if (delay < 0) return reset();
            lastEvent = e;
            const node = nodeUnderPointer(canvas, e);
            const inactive = node && (node.mode === MODE_NEVER || node.mode === MODE_BYPASS);
            const skip = inactive && getSetting(SETTING_SKIP_INACTIVE, true);
            const [x, y] = canvas.convertEventToCanvasOffset(e);
            if (!node || skip || !previewWidgetAt(node, x, y)) return reset();
            if (shownNode && shownNode !== node) hide();
            if (shownNode === node) return; // already showing; popup stays where it first appeared
            const moved = pendingNode && Math.hypot(e.clientX - startXY[0], e.clientY - startXY[1]);
            if (node === pendingNode && moved <= DWELL_SLOP_PX) return;
            cancel();
            pendingNode = node;
            startXY = [e.clientX, e.clientY];
            timer = setTimeout(fire, delay);
        },
        { passive: true },
    );
    document.addEventListener("mousedown", reset, true);
    document.addEventListener("wheel", reset, { passive: true, capture: true });
    document.addEventListener("keydown", reset, true);
    document.addEventListener("mouseleave", reset);
    console.log(`${LOG_PREFIX} ready`);
};

app.registerExtension({
    name: "Slowargo.HoverImagePreview",
    settings: [
        {
            id: SETTING_ENABLED,
            category: ["Slowargo", "Hover Image Preview", "Enabled"],
            name: "Show a large image popup when hovering a node's image preview",
            type: "boolean",
            defaultValue: true,
        },
        {
            id: SETTING_DELAY,
            category: ["Slowargo", "Hover Image Preview", "DelayMs"],
            name: "Hover delay before showing the image popup (ms; 0 = immediate, negative = disabled)",
            type: "number",
            defaultValue: DEFAULT_DELAY_MS,
        },
        {
            id: SETTING_MAX_PCT,
            category: ["Slowargo", "Hover Image Preview", "MaxViewportPercent"],
            name: "Largest image popup size as a percentage of the window (10-100)",
            type: "number",
            defaultValue: DEFAULT_MAX_PCT,
        },
    ],
    setup,
});
