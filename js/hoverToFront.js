// Hover a partly covered node's visible part to bring it to the front.
// Legacy (non-Vue) canvas only. Reordering does not mark the workflow modified: ChangeTracker.graphEqual
// compares `nodes` as a set. Self-registers its own extension.
import { app } from "../../scripts/app.js";

const LOG_PREFIX = "[hover-to-front]";
const SETTING_ENABLED = "Slowargo.HoverToFront.Enabled";
const SETTING_DELAY = "Slowargo.HoverToFront.DelayMs";
export const SETTING_SKIP_INACTIVE = "Slowargo.HoverToFront.SkipMutedBypassed";
const DEFAULT_DELAY_MS = 200;
export const MODE_NEVER = 2; // muted
export const MODE_BYPASS = 4;

export const getSetting = (id, fallback) => app.extensionManager?.setting?.get(id) ?? fallback;

const overlaps = (a, b) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];

const contains = (outer, inner) =>
    inner[0] >= outer[0] && inner[1] >= outer[1] &&
    inner[0] + inner[2] <= outer[0] + outer[2] && inner[1] + inner[3] <= outer[1] + outer[3];

const DWELL_SLOP_PX = 4;

// Mouse events over the canvas itself or over a DOM widget (textarea etc.) belong to the graph;
// anything else (menus, sidebar, dialogs, toolbar) must not trigger a reorder.
export const isGraphTarget = (canvas, target) =>
    target === canvas.canvas || !!target?.closest?.(".dom-widget, .comfy-multiline-input");

export const nodeUnderPointer = (canvas, e) => {
    const [x, y] = canvas.convertEventToCanvasOffset(e);
    return canvas.graph?.getNodeOnPos(x, y) ?? null;
};

// True when a node later in render order (drawn above) overlaps `node`'s bounds, title bar included.
const isCovered = (canvas, node) => {
    const ordered = canvas.computeVisibleNodes(null, []);
    const idx = ordered.indexOf(node);
    if (idx < 0 || idx === ordered.length - 1) return false;
    const box = node.getBounding();
    let covered = false;
    for (let i = idx + 1; i < ordered.length; i++) {
        const other = ordered[i].getBounding();
        if (!overlaps(box, other)) continue;
        // A node lying fully inside this one would vanish if we raised it, and then could never be hovered.
        if (contains(box, other)) return false;
        covered = true;
    }
    return covered;
};

export const busy = (canvas) =>
    canvas.pointer?.isDown || canvas.dragging_canvas || canvas.node_dragged || canvas.resizing_node ||
    canvas.connecting_links?.length || canvas.dragging_rectangle || canvas.read_only;

const setup = () => {
    let timer = null;
    let pending = null;
    let lastEvent = null;
    let startXY = null;
    let raised = null; // node we just raised; skipped until the pointer leaves it

    const cancel = () => {
        clearTimeout(timer);
        timer = null;
        pending = null;
    };

    const fire = () => {
        const canvas = app.canvas;
        const node = pending;
        cancel();
        if (!canvas?.graph || !node || busy(canvas)) return;
        // Re-check: the pointer may have moved onto another node while the timer ran.
        if (nodeUnderPointer(canvas, lastEvent) !== node || !isCovered(canvas, node)) return;
        raised = node;
        canvas.bringToFront(node);
        canvas.setDirty(true, true);
    };

    document.addEventListener(
        "mousemove",
        (e) => {
            const canvas = app.canvas;
            if (!canvas?.graph || !getSetting(SETTING_ENABLED, true)) return;
            if (e.buttons || !isGraphTarget(canvas, e.target) || busy(canvas)) return cancel();
            const delay = getSetting(SETTING_DELAY, DEFAULT_DELAY_MS);
            if (delay < 0) return cancel();
            lastEvent = e;
            let node = nodeUnderPointer(canvas, e);
            const inactive = node && (node.mode === MODE_NEVER || node.mode === MODE_BYPASS);
            if (inactive && getSetting(SETTING_SKIP_INACTIVE, true)) node = null;
            if (node !== raised) raised = null;
            if (!node || node === raised) return cancel();
            // Real dwell: restart the timer whenever the pointer drifts away from where it started.
            const moved = pending && Math.hypot(e.clientX - startXY[0], e.clientY - startXY[1]);
            if (node === pending && moved <= DWELL_SLOP_PX) return;
            cancel();
            pending = node;
            startXY = [e.clientX, e.clientY];
            timer = setTimeout(fire, delay);
        },
        { passive: true },
    );
    console.log(`${LOG_PREFIX} ready`);
};

app.registerExtension({
    name: "Slowargo.HoverToFront",
    settings: [
        {
            id: SETTING_ENABLED,
            category: ["Slowargo", "Hover To Front", "Enabled"],
            name: "Bring a partly covered node to the front when hovering its visible part",
            type: "boolean",
            defaultValue: true,
        },
        {
            id: SETTING_SKIP_INACTIVE,
            category: ["Slowargo", "Hover To Front", "SkipMutedBypassed"],
            name: "Do not bring muted or bypassed nodes to the front or show their image popup",
            type: "boolean",
            defaultValue: true,
        },
        {
            id: SETTING_DELAY,
            category: ["Slowargo", "Hover To Front", "DelayMs"],
            name: "Hover delay before bringing a node to the front (ms; 0 = immediate, negative = disabled)",
            type: "number",
            defaultValue: DEFAULT_DELAY_MS,
        },
    ],
    setup,
});
