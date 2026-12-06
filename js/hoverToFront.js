// Hover a partly covered node's visible part to bring it to the front.
// Legacy (non-Vue) canvas only. Reordering does not mark the workflow modified: ChangeTracker.graphEqual
// compares `nodes` as a set. Self-registers its own extension.
import { app } from "../../scripts/app.js";

const LOG_PREFIX = "[hover-to-front]";
const SETTING_ENABLED = "Slowargo.HoverToFront.Enabled";
const SETTING_DELAY = "Slowargo.HoverToFront.DelayMs";
const DEFAULT_DELAY_MS = 200;

const getSetting = (id, fallback) => app.extensionManager?.setting?.get(id) ?? fallback;

const overlaps = (a, b) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];

// Mouse events over the canvas itself or over a DOM widget (textarea etc.) belong to the graph;
// anything else (menus, sidebar, dialogs, toolbar) must not trigger a reorder.
const isGraphTarget = (canvas, target) =>
    target === canvas.canvas || !!target?.closest?.(".dom-widget, .comfy-multiline-input");

const nodeUnderPointer = (canvas, e) => {
    const [x, y] = canvas.convertEventToCanvasOffset(e);
    return canvas.graph?.getNodeOnPos(x, y) ?? null;
};

// True when a node later in render order (drawn above) overlaps `node`'s bounds, title bar included.
const isCovered = (canvas, node) => {
    const ordered = canvas.computeVisibleNodes(null, []);
    const idx = ordered.indexOf(node);
    if (idx < 0 || idx === ordered.length - 1) return false;
    const box = node.getBounding();
    for (let i = idx + 1; i < ordered.length; i++) {
        if (overlaps(box, ordered[i].getBounding())) return true;
    }
    return false;
};

const busy = (canvas) =>
    canvas.pointer?.isDown || canvas.dragging_canvas || canvas.node_dragged || canvas.resizing_node ||
    canvas.connecting_links?.length || canvas.dragging_rectangle || canvas.read_only;

const setup = () => {
    let timer = null;
    let pending = null;
    let lastEvent = null;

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
        canvas.bringToFront(node);
        canvas.setDirty(true, true);
    };

    document.addEventListener(
        "mousemove",
        (e) => {
            const canvas = app.canvas;
            if (!canvas?.graph || !getSetting(SETTING_ENABLED, true)) return;
            if (e.buttons || !isGraphTarget(canvas, e.target) || busy(canvas)) return cancel();
            lastEvent = e;
            const node = nodeUnderPointer(canvas, e);
            if (!node) return cancel();
            if (node === pending) return;
            cancel();
            pending = node;
            timer = setTimeout(fire, Math.max(0, getSetting(SETTING_DELAY, DEFAULT_DELAY_MS)));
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
            id: SETTING_DELAY,
            category: ["Slowargo", "Hover To Front", "DelayMs"],
            name: "Hover delay before bringing a node to the front (ms)",
            type: "number",
            defaultValue: DEFAULT_DELAY_MS,
        },
    ],
    setup,
});
