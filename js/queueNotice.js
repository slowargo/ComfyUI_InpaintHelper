// Shorter display time and a position offset for the queue notification banner under the Run toolbar
// ("任务添加到队列" / queueing / completed / failed share one banner).
// The frontend hard-codes 4000 ms with `window.setTimeout(dismissActiveNotification, 4000)`; there is no setting.
// We wrap window.setTimeout and shorten only that call (matched by callback name AND delay, so nothing else is
// touched), which also keeps the frontend's notification queue advancing at the shorter pace.
// If a frontend update renames the callback the wrapper simply stops matching. Self-registers its own extension.
import { app } from "../../scripts/app.js";

const LOG_PREFIX = "[queue-notice]";
const SETTING_DURATION = "Slowargo.QueueNotice.DurationMs";
const SETTING_OFFSET_X = "Slowargo.QueueNotice.OffsetX";
const SETTING_OFFSET_Y = "Slowargo.QueueNotice.OffsetY";
const FRONTEND_DURATION_MS = 4000;
const FRONTEND_CALLBACK_NAME = "dismissActiveNotification";
const BANNER_SELECTOR = '[data-testid="queue-notification-banner"]';
const STYLE_ID = "slowargo-queue-notice-style";

const getSetting = (id, fallback) => app.extensionManager?.setting?.get(id) ?? fallback;

const applyOffset = () => {
    let style = document.getElementById(STYLE_ID);
    if (!style) {
        style = document.createElement("style");
        style.id = STYLE_ID;
        document.head.appendChild(style);
    }
    const x = Number(getSetting(SETTING_OFFSET_X, 0)) || 0;
    const y = Number(getSetting(SETTING_OFFSET_Y, 0)) || 0;
    style.textContent = x || y ? `${BANNER_SELECTOR} { transform: translate(${x}px, ${y}px); }` : "";
};

const wrapSetTimeout = () => {
    const original = window.setTimeout;
    let logged = false;
    window.setTimeout = function (handler, delay, ...rest) {
        if (delay === FRONTEND_DURATION_MS && handler?.name === FRONTEND_CALLBACK_NAME) {
            const wanted = Number(getSetting(SETTING_DURATION, 1500));
            if (wanted > 0 && wanted < FRONTEND_DURATION_MS) {
                delay = wanted;
                if (!logged) {
                    logged = true;
                    console.log(`${LOG_PREFIX} banner dismiss shortened ${FRONTEND_DURATION_MS} -> ${wanted} ms`);
                }
            }
        }
        return original.apply(window, [handler, delay, ...rest]);
    };
};

app.registerExtension({
    name: "Slowargo.QueueNotice",
    settings: [
        {
            id: SETTING_DURATION,
            category: ["Slowargo", "Queue Notice", "DurationMs"],
            name: "Queue notification display time (ms; the default frontend value is 4000, 0 = unchanged)",
            type: "number",
            defaultValue: 1500,
        },
        {
            id: SETTING_OFFSET_X,
            category: ["Slowargo", "Queue Notice", "OffsetX"],
            name: "Queue notification horizontal offset (px; positive = right)",
            type: "number",
            defaultValue: 0,
            onChange: () => applyOffset(),
        },
        {
            id: SETTING_OFFSET_Y,
            category: ["Slowargo", "Queue Notice", "OffsetY"],
            name: "Queue notification vertical offset (px; positive = down)",
            type: "number",
            defaultValue: 0,
            onChange: () => applyOffset(),
        },
    ],
    setup() {
        wrapSetTimeout();
        applyOffset();
        console.log(`${LOG_PREFIX} ready`);
    },
});
