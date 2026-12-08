import { ComfyApp } from "../../scripts/app.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { $el } from "../../scripts/ui.js";
import { initFastForwardMode, performMaskSave } from "./maskEditorTurbo.js";
import { setupWidgetPreset, askName, withUndoTransaction } from "./widgetPreset.js";
import {
    loadCSS, updateNodePreview, getComfyFilePathFromViewUrl, parseFilePath, getWorkflowStore, getToastStore,
} from "./utils.js";

loadCSS(import.meta.url, "./slowargo.css");

// Pinyin search support via pinyin-pro
// pinyinLibPromise stores the in-flight or completed Promise, null = not started yet
let pinyinLibPromise = null;

function initPinyinLib() {
    if (pinyinLibPromise) return; // already loading or loaded, don't start again
    pinyinLibPromise = import("https://esm.sh/pinyin-pro@3.26.0")
        .then(module => {
            const matchFn = module.match ?? module.default?.match;
            if (typeof matchFn !== 'function') {
                console.warn("[slowargo.js] pinyin-pro loaded but match function not found");
                return null;
            }
            console.log("[slowargo.js] pinyin-pro loaded successfully");
            return { match: matchFn };
        })
        .catch(e => {
            console.warn("[slowargo.js] Failed to load pinyin-pro, falling back to normal search:", e);
            return null;
        });
}

async function getPinyinLib() {
    return pinyinLibPromise ? await pinyinLibPromise : null;
}

const HAS_CHINESE = /[\u4e00-\u9fa5]/;

// View History 的「置顶优先」视图开关，只影响列表显示顺序，不写回 store_file
const PIN_TO_TOP_KEY = "slowargo.stringHistory.pinToTop";

// View History 的「截断长条目」视图开关，同样只影响显示
const CLAMP_TEXT_KEY = "slowargo.stringHistory.clampText";

// Per-node shortcuts (RefreshTriggerV1, RememberStrings): one window listener for all nodes, so clones that never
// join a graph can't leak. A node opts in with `node.shortcutAction = { run(e), shiftTolerant?, exclusive? }` and a
// `shortcut` property. shiftTolerant: extra Shift still matches (RefreshTrigger uses it to open the mask editor);
// exclusive: at most one such node fires per press (selected one first), for modal UI like the history popup.
const SHORTCUT_MODS = ["ctrl", "alt", "shift", "meta"];
let capturingNode = null;
// True from the moment a history popup is requested until it closes; the listener then leaves every key alone
let historyPopupActive = false;
const shortcutKeyOf = (e) => /^(Key|Digit)./.test(e.code) ? e.code.slice(-1).toLowerCase()
    : e.key === " " ? "space" : (e.key ?? "").toLowerCase();
const parseShortcut = (node) => {
    const parts = String(node.properties?.shortcut ?? "").toLowerCase().split("+").map(p => p.trim()).filter(Boolean);
    return parts.length ? { key: parts.pop(), mods: parts } : null;
};
const setCapturingNode = (node) => {
    const prev = capturingNode;
    capturingNode = node;
    prev?.updateShortcutLabel?.();
    node?.updateShortcutLabel?.();
};
window.addEventListener("keydown", (e) => {
    const t = e.composedPath?.()[0] ?? e.target;
    const editable = t?.isContentEditable || t?.tagName === "INPUT" || t?.tagName === "TEXTAREA";
    if (capturingNode) {
        if (editable || e.isComposing || e.key === "Process") return setCapturingNode(null);
        e.preventDefault();
        e.stopImmediatePropagation();
        if (["Control", "Alt", "Shift", "Meta"].includes(e.key)) return;
        const node = capturingNode;
        setCapturingNode(null);
        if (e.key === "Backspace" || e.key === "Delete") node.setProperty("shortcut", "");
        else if (e.key !== "Escape") {
            node.setProperty("shortcut", [...SHORTCUT_MODS.filter(m => e[m + "Key"]), shortcutKeyOf(e)].join("+"));
        }
        return;
    }
    // Registered before the mask editor's capture listener, so stopping here would starve its own keys
    // While the history popup is up nothing is intercepted, so the search box types normally
    if (e.repeat || editable || historyPopupActive || ComfyApp.maskeditor_is_opended?.()) return;
    const matched = (app.canvas?.graph?.nodes ?? []).filter(n => {
        const act = n.shortcutAction;
        const sc = act && n.mode !== 2 && n.mode !== 4 && parseShortcut(n);
        return sc && shortcutKeyOf(e) === sc.key
            && (act.shiftTolerant ? e.shiftKey || !sc.mods.includes("shift") : e.shiftKey === sc.mods.includes("shift"))
            && ["ctrl", "alt", "meta"].every(m => e[m + "Key"] === sc.mods.includes(m));
    });
    if (!matched.length) return;
    const exclusive = matched.filter(n => n.shortcutAction.exclusive);
    const firing = matched.filter(n => !n.shortcutAction.exclusive);
    if (exclusive.length) firing.push(exclusive.find(n => app.canvas?.selected_nodes?.[n.id]) ?? exclusive[0]);
    e.preventDefault();
    e.stopImmediatePropagation();
    for (const n of firing) n.shortcutAction.run(e);
}, true);
// The menu item that starts capture fires on click, i.e. after its own pointerdown
window.addEventListener("pointerdown", () => capturingNode && setCapturingNode(null), true);
window.addEventListener("blur", () => capturingNode && setCapturingNode(null));

// RememberStrings replace 模式：后端入队钩子用发出去的 string 覆盖了 replace_target 那条，于是把节点的目标跟到
// 新内容，"改、跑、再改、再跑"始终覆盖同一条。入队钩子在校验之前，校验失败（400）时也已经覆盖过，同样要跟；
// 网络错误等没到达服务器的情况不动。按实际发出的 prompt 更新：静音/旁路的节点不在里面，连线的 string 不是字符串。
const followReplaceTargets = (output) => {
    try {
        followReplaceTargetsUnsafe(output);
    } catch (error) {
        console.error("[slowargo.js] RememberStrings replace target update failed:", error);
    }
};
const followReplaceTargetsUnsafe = (output) => {
    for (const [id, item] of Object.entries(output ?? {})) {
        const inputs = item?.inputs;
        if (item?.class_type !== "RememberStrings" || inputs?.mode !== "replace") continue;
        if (typeof inputs.string !== "string" || !inputs.string.trim()) continue;
        // 子图里的节点 id 是 "12:5" 这样的路径
        const parts = id.split(":");
        let graph = app.rootGraph ?? app.graph;
        let node = null;
        for (const [i, part] of parts.entries()) {
            node = graph?.getNodeById?.(part) ?? graph?.getNodeById?.(Number(part));
            if (i < parts.length - 1) graph = node?.subgraph;
        }
        const targetWidget = node?.comfyClass === "RememberStrings"
            && node.widgets?.find(w => w.name === "replace_target");
        // 目标没变才跟：排除排队期间切了标签页或又从 History 选了别的条目
        if (targetWidget && targetWidget.value === inputs.replace_target) {
            targetWidget.value = inputs.string.trim();
        }
    }
};
(() => {
    const original = api.queuePrompt;
    if (typeof original !== "function" || original.__slowargoReplaceTarget) return;
    const wrapped = async function (number, data, ...rest) {
        try {
            const result = await original.call(this, number, data, ...rest);
            followReplaceTargets(data?.output);
            return result;
        } catch (error) {
            if (error?.status === 400) followReplaceTargets(data?.output);
            throw error;
        }
    };
    wrapped.__slowargoReplaceTarget = true;
    api.queuePrompt = wrapped;
})();

app.registerExtension({
    name: "slowargo.js.extension",
    async setup() {
        // console.log("Hi from slowargo.js!");
        if (ComfyApp.maskeditor_is_opended == null || ComfyApp.maskeditor_is_opended == undefined) {
            // monkey patch ComfyApp.maskeditor_is_opended
            ComfyApp.maskeditor_is_opended = function() {
                if (document.querySelector("div.maskEditor_sidePanel")) {
                    return true;
                }
                return false;
            }
        }
        // Update: Make this feature mask-editor-turbo only. The handler is moved to mask-editor-turbo.js to enable
        //   ctrl+z/ctrl+y works in blur mode.
        // Prevent accidentally undoing canvas textarea when pressing Ctrl+Z in mask editor
        // window.addEventListener('keydown', function(e) {
        //     // Check if Ctrl+Z (Cmd+Z on Mac) is pressed in mask editor
        //     if ((e.ctrlKey || e.metaKey) && e.key === 'z' && document.querySelector("div.maskEditor_sidePanel")) {
        //         e.preventDefault(); // Prevent browser's default undo behavior (textarea undo)
        //         // Don't to this. It will break undoing in the mask editor
        //         //e.stopImmediatePropagation(); // Prevent other possible script handling.
        //         // console.log('[slowargo.js] preventDefault for Ctrl+Z ');
        //     }
        // }, true); // true to ensure interception at the capture phase

        // Initialize Fast Forward Mode
        initFastForwardMode();

        // api.removeEventListener("executed", this._handleHotReload);
        // api.addEventListener("executed", async (event) => {
        //     console.log("executed", event)
        // })
        // api.addEventListener("slowargo.js.extension.FloatSwitch", async (event) => {
        //     console.log("slowargo.js.extension.FloatSwitch executed", event)
        // })

        // Auto open saved image in new tab
        api.addEventListener("slowargo.js.extension.SaveImageToFileName", async (event) => {
            // console.log("slowargo.js.extension.SaveImageToFileName executed", event)
            if (event?.detail?.results) {
                for (const result of event.detail.results) {
                    const subfolder = result.subfolder;
                    const imageName = result.filename;
                    const type = result.type;

                    const params = `${app.getPreviewFormatParam?.() || ""}${app.getRandParam?.() || ""}`;
                    const imgUrl = api.apiURL(`/view?filename=${encodeURIComponent(imageName)}${subfolder ? `&subfolder=${encodeURIComponent(subfolder)}` : ''}&type=output${params}`);
                    console.log("[slowargo.js] SaveImageToFileName executed", result, imgUrl);
                    window.open(imgUrl, '_blank');
                }
            }
        })

    },
    // async nodeCreated(node) {
    //     console.log("[slowargo.js] nodeCreated", node.id);
    // },
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        if (nodeData?.python_module != "custom_nodes.Slowargo") return
        if (nodeType?.comfyClass == "FloatSwitch" ) {
            // console.log("[slowargo.js]", nodeType.prototype.onExecuted)
            //
            // const origOnExecuted = nodeType.prototype.onExecuted;
            // nodeType.prototype.onExecuted = function(output) {
            //     console.log("[slowargo.js] onExecuted", this, "output:", output);
            //     result = origOnExecuted?.apply(this, arguments);
            //     return result;
            // };
            //
            // const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            // nodeType.prototype.onNodeCreated = function() {
            //     const result = origOnNodeCreated?.apply(this, arguments);
            //     console.log("[slowargo.js] onNodeCreated", this);
            //     console.log("[slowargo.js] onNodeCreated onExecuted", this.onExecuted);
            //     return result;
            // }
            //

            // 目前切换 toggle 也会因 cached 没有实际执行，没有事件触发更新
            // const origonConfigure = nodeType.prototype.onConfigure;
            // // console.log("[slowargo.js]", origonConfigure)
            // nodeType.prototype.onConfigure = function(data) {
            //     const result = origonConfigure?.apply(this, arguments);
            //     // console.log("[slowargo.js] onConfigure", this.id);
            //     // console.log("[slowargo.js] onConfigure data", data.id);
            //     let myId = this.id;
            //     // api.addEventListener("executed", async (event) => {
            //     api.addEventListener("slowargo.js.extension.FloatSwitch", async (event) => {
            //         // console.log("event?.detail?.node", event?.detail?.node_id, myId);
            //         if (event?.detail?.node_id == myId) {
            //             // console.log("executed", event);
            //             let value = event.detail.selected_value;
            //             this.outputs[0].localized_name = value;
            //             console.log("executed", value, this);
            //             app.graph.setDirtyCanvas(true);
            //         }
            //     })
            //     return result;
            // }

            // Visual alert for active FloatSwitch source input.
            // float_ovr keeps the existing amber style; float_a/float_b use green.
            const ALERT_OVR_OUTLINE_COLOR = "#ffaa00";
            const ALERT_OVR_BG_COLOR = "#554400";
            const ALERT_MAIN_OUTLINE_COLOR = "#4caf50";
            const ALERT_MAIN_BG_COLOR = "#1f3d1f";

            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = origOnNodeCreated?.apply(this, arguments);

                const floatAWidget = this.widgets?.find(w => w.name === "float_a");
                const floatBWidget = this.widgets?.find(w => w.name === "float_b");
                const floatOvrWidget = this.widgets?.find(w => w.name === "float_ovr");
                const toggleWidget = this.widgets?.find(w => w.name === "toggle");

                const getActiveInputName = () => {
                    const floatOvrValue = parseFloat(floatOvrWidget?.value);
                    if (Number.isFinite(floatOvrValue) && floatOvrValue > 0) {
                        return "float_ovr";
                    }
                    return toggleWidget?.value ? "float_a" : "float_b";
                };

                const wrapWidgetDrawWithHighlight = (widget, getHighlightColor) => {
                    if (!widget?.drawWidget) return;
                    const origDrawWidget = widget.drawWidget;
                    widget.drawWidget = function(ctx, options) {
                        const color = getHighlightColor();
                        if (color) {
                            Object.defineProperty(this, "outline_color", { value: color.outline, configurable: true });
                            Object.defineProperty(this, "background_color", { value: color.background, configurable: true });
                        }
                        const drawResult = origDrawWidget.apply(this, arguments);
                        delete this.outline_color;
                        delete this.background_color;
                        return drawResult;
                    };
                };

                wrapWidgetDrawWithHighlight(floatOvrWidget, () => {
                    if (getActiveInputName() !== "float_ovr") return null;
                    return {
                        outline: ALERT_OVR_OUTLINE_COLOR,
                        background: ALERT_OVR_BG_COLOR,
                    };
                });

                wrapWidgetDrawWithHighlight(floatAWidget, () => {
                    if (getActiveInputName() !== "float_a") return null;
                    return {
                        outline: ALERT_MAIN_OUTLINE_COLOR,
                        background: ALERT_MAIN_BG_COLOR,
                    };
                });

                wrapWidgetDrawWithHighlight(floatBWidget, () => {
                    if (getActiveInputName() !== "float_b") return null;
                    return {
                        outline: ALERT_MAIN_OUTLINE_COLOR,
                        background: ALERT_MAIN_BG_COLOR,
                    };
                });

                const origOnConfigure = this.onConfigure;
                this.onConfigure = function(info) {
                    const result = origOnConfigure?.apply(this, arguments);
                    app.graph.setDirtyCanvas(true, true);
                    return result;
                };

                return result;
            };

        } else if (nodeType?.comfyClass == "FloatSelector") {
            const SELECT_ICON_ACTIVE_OUTLINE = "#ffaa00";
            const SELECT_ICON_ACTIVE_BG = "#554400";
            const SELECT_ICON_SIZE = 20;
            const SELECT_ICON_GAP_FROM_WIDGET = 8;
            const SELECT_ICON_RIGHT_PADDING = 16;
            const SELECT_ICON_GUTTER_WIDTH =
                SELECT_ICON_SIZE + SELECT_ICON_GAP_FROM_WIDGET + SELECT_ICON_RIGHT_PADDING;
            const SELECT_ICON_IDLE_OUTLINE = "#777777";
            const SELECT_ICON_IDLE_BG = "#2f2f2f";

            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = origOnNodeCreated?.apply(this, arguments);

                const valuesWidget = this.widgets?.find(w => w.name === "values_string");
                const indexWidget = this.widgets?.find(w => w.name === "selected_index");
                const slotCountWidget = this.widgets?.find(w => w.name === "slot_count");
                const minWidget = this.widgets?.find(w => w.name === "min_value");
                const maxWidget = this.widgets?.find(w => w.name === "max_value");
                const stepWidget = this.widgets?.find(w => w.name === "step_value");

                if (!valuesWidget || !indexWidget || !slotCountWidget || !minWidget || !maxWidget || !stepWidget) {
                    return result;
                }

                valuesWidget.hidden = true;
                indexWidget.hidden = true;

                // min/max/step/slot_count are one-off setup knobs, so let the user fold them
                // away through the node's context menu.
                //
                // Hand-rolled rather than tagging them with the frontend's `advanced` flag.
                // That flag is honoured when drawing, hit-testing and measuring, but LGraphNode
                // re-runs its widget layout on every repaint selecting widgets with a bare
                // `!widget.hidden`, so an advanced-only widget still gets stacked there and the
                // node is setSize()'d back to full height on the very next frame. `hidden` has
                // to be driven by hand either way, which leaves the built-in mechanism supplying
                // only its menu entry and its own serialized flag — neither worth the coupling,
                // and doing it here keeps the menu wording ours and drops the advanced outline.
                // 1.45.x renamed that layout pass' selection to getLayoutWidgets(), which filters
                // on `hidden` just the same, so this works there too.
                const HIDE_CONFIG_PROPERTY = "slowargoHideConfigWidgets";
                const configWidgets = [minWidget, maxWidget, stepWidget, slotCountWidget];

                // Stored on `properties`, which LGraphNode serializes and restores for us.
                // Absent means shown, so workflows saved before this change are unaffected.
                const isConfigHidden = () => this.properties[HIDE_CONFIG_PROPERTY] === true;

                // Every widget reads as invisible while the node is LiteGraph-collapsed, so
                // computeSize() there returns a bare slot row and re-fitting would shrink the
                // stored size to that, then serialize the ruined height out.
                const refitToContent = () => {
                    if (this.flags?.collapsed) return;
                    this.setSize([this.size[0], this.computeSize()[1]]);
                };

                const applyConfigVisibility = () => {
                    const shouldHide = isConfigHidden();
                    for (const configWidget of configWidgets) {
                        configWidget.hidden = shouldHide;
                    }
                    refitToContent();
                };

                const origGetExtraMenuOptions = this.getExtraMenuOptions;
                this.getExtraMenuOptions = (canvas, options) => {
                    // Core's own implementation unshifts into `options` and returns undefined,
                    // so pass the same array straight through.
                    const extraOptions = origGetExtraMenuOptions?.call(this, canvas, options);
                    // Collapsed nodes still get a context menu, but refitToContent() has to sit
                    // out while collapsed, so a toggle there would leave the node stuck at its
                    // old height once expanded. Offer nothing rather than something broken.
                    if (this.flags?.collapsed) return extraOptions;

                    const toggleEntry = {
                        content: isConfigHidden() ? "🎛️ Show config widgets" : "🎛️ Hide config widgets",
                        callback: () => {
                            this.properties[HIDE_CONFIG_PROPERTY] = !isConfigHidden();
                            applyConfigVisibility();
                            app.graph.setDirtyCanvas(true, true);
                        },
                    };
                    // The legacy canvas menu prepends whatever we return, ahead of Title/Mode/…;
                    // 1.45.x's Vue menu instead files unrecognised labels under "Extensions" at
                    // the bottom. Either way a returned array beats pushing onto `options`,
                    // which would bury the entry down by Clone/Remove.
                    return Array.isArray(extraOptions) ? [...extraOptions, toggleEntry] : [toggleEntry];
                };

                const parseSlotCount = () => {
                    const slotCount = Number.parseInt(slotCountWidget.value, 10);
                    return Number.isFinite(slotCount) ? Math.max(slotCount, 0) : 0;
                };

                const normalizeFloatValue = (value) => {
                    const parsed = Number.parseFloat(value);
                    return Number.isFinite(parsed) ? parsed : 0;
                };

                const getWidgetFloatValue = (widget, fallbackValue) => {
                    const parsed = Number.parseFloat(widget?.value);
                    return Number.isFinite(parsed) ? parsed : fallbackValue;
                };

                const quantizeValue = (value, minValue, maxValue, stepValue) => {
                    const lowerBound = Math.min(minValue, maxValue);
                    const upperBound = Math.max(minValue, maxValue);
                    const parsedValue = normalizeFloatValue(value);
                    const clampedValue = Math.min(Math.max(parsedValue, lowerBound), upperBound);

                    if (!Number.isFinite(stepValue) || stepValue <= 0) {
                        return clampedValue;
                    }

                    const steps = Math.round((clampedValue - lowerBound) / stepValue);
                    const snappedValue = lowerBound + steps * stepValue;
                    return snappedValue;
                };

                const getFloatConfig = () => {
                    const minValue = getWidgetFloatValue(minWidget, 0.0);
                    const maxValue = getWidgetFloatValue(maxWidget, 0.9);
                    const lowerBound = Math.min(minValue, maxValue);
                    const upperBound = Math.max(minValue, maxValue);
                    const stepValue = Math.max(getWidgetFloatValue(stepWidget, 0.02), 0.001);

                    return {
                        min: lowerBound,
                        max: upperBound,
                        // Keep legacy step for compatibility, but ensure actual increment uses step2.
                        step: stepValue * 10,
                        step2: stepValue,
                    };
                };

                const parseValues = () => {
                    const slotCount = parseSlotCount();
                    if (slotCount <= 0) {
                        return [];
                    }

                    const { min, max, step2 } = getFloatConfig();
                    const parts = String(valuesWidget.value ?? "").split(";");
                    const normalizedValues = [];

                    for (let i = 0; i < slotCount; i += 1) {
                        normalizedValues.push(quantizeValue(parts[i], min, max, step2));
                    }

                    return normalizedValues;
                };

                const formatValues = (values) => {
                    return values.map(value => `${normalizeFloatValue(value)}`).join(";");
                };

                const setValuesString = (values) => {
                    valuesWidget.value = formatValues(values);
                };

                const clampSelectedIndex = () => {
                    const slotCount = parseSlotCount();
                    if (slotCount <= 0) {
                        indexWidget.value = 0;
                        return 0;
                    }

                    const selectedIndex = Number.parseInt(indexWidget.value, 10);
                    const clampedIndex = Number.isFinite(selectedIndex)
                        ? Math.min(Math.max(selectedIndex, 0), slotCount - 1)
                        : 0;
                    indexWidget.value = clampedIndex;
                    return clampedIndex;
                };

                const syncHiddenWidgets = () => {
                    const values = parseValues();
                    setValuesString(values);
                    clampSelectedIndex();
                    return values;
                };

                const setSelectedIndex = (nextIndex) => {
                    const slotCount = parseSlotCount();
                    const clampedIndex = slotCount <= 0
                        ? 0
                        : Math.min(Math.max(Number.parseInt(nextIndex, 10) || 0, 0), slotCount - 1);

                    if (indexWidget.value !== clampedIndex) {
                        indexWidget.value = clampedIndex;
                    }
                    app.graph.setDirtyCanvas(true, true);
                };

                const removeSelectorWidgets = () => {
                    const selectorWidgets = [...(this.widgets || [])].filter(widget => widget?.slowargoFloatSelectorSlot === true);
                    for (const widget of selectorWidgets) {
                        if (typeof this.removeWidget === "function") {
                            this.removeWidget(widget);
                        } else {
                            const widgetIndex = this.widgets.indexOf(widget);
                            if (widgetIndex >= 0) {
                                this.widgets.splice(widgetIndex, 1);
                            }
                        }
                    }
                };

                const getSelectorWidgets = () => {
                    return [...(this.widgets || [])].filter(widget => widget?.slowargoFloatSelectorSlot === true);
                };

                const getSelectorWidgetWidth = () => {
                    const nodeWidth = Number.isFinite(this.size?.[0]) ? this.size[0] : 0;
                    return Math.max(0, nodeWidth - SELECT_ICON_GUTTER_WIDTH);
                };

                const updateSelectorWidgetWidths = () => {
                    const selectorWidgetWidth = getSelectorWidgetWidth();
                    for (const widget of getSelectorWidgets()) {
                        widget.width = selectorWidgetWidth;
                    }
                };

                const drawSelectIcon = (widget, ctx, width, slotIndex) => {
                    if (!ctx || !Number.isFinite(width)) return;
                    const widgetY = Number.isFinite(widget?.y) ? widget.y : widget?.last_y;
                    const widgetHeight = globalThis.LiteGraph?.NODE_WIDGET_HEIGHT ?? 20;
                    if (!Number.isFinite(widgetY)) return;

                    const widgetWidth = Number.isFinite(widget?.width) ? widget.width : getSelectorWidgetWidth();
                    const rightAlignedX = width - SELECT_ICON_RIGHT_PADDING - SELECT_ICON_SIZE;
                    const iconX = Math.min(
                        rightAlignedX,
                        Math.max(20, widgetWidth + SELECT_ICON_GAP_FROM_WIDGET)
                    );
                    const iconY = widgetY + Math.max(0, (widgetHeight - SELECT_ICON_SIZE) * 0.5);
                    const iconRadius = SELECT_ICON_SIZE * 0.5;
                    const centerX = iconX + iconRadius;
                    const centerY = iconY + iconRadius;
                    const isSelected = clampSelectedIndex() === slotIndex;

                    widget.slowargoFloatSelectorIconRect = {
                        x: iconX,
                        y: iconY,
                        width: SELECT_ICON_SIZE,
                        height: SELECT_ICON_SIZE,
                    };

                    const origFillStyle = ctx.fillStyle;
                    const origStrokeStyle = ctx.strokeStyle;
                    const origLineWidth = ctx.lineWidth;

                    ctx.lineWidth = 1.2;
                    ctx.beginPath();
                    ctx.arc(centerX, centerY, iconRadius - 1, 0, Math.PI * 2);
                    ctx.fillStyle = isSelected ? SELECT_ICON_ACTIVE_BG : SELECT_ICON_IDLE_BG;
                    ctx.strokeStyle = isSelected ? SELECT_ICON_ACTIVE_OUTLINE : SELECT_ICON_IDLE_OUTLINE;
                    ctx.fill();
                    ctx.stroke();

                    if (isSelected) {
                        ctx.beginPath();
                        ctx.arc(centerX, centerY, Math.max(2, iconRadius - 4), 0, Math.PI * 2);
                        ctx.fillStyle = SELECT_ICON_ACTIVE_OUTLINE;
                        ctx.fill();
                    }

                    ctx.fillStyle = origFillStyle;
                    ctx.strokeStyle = origStrokeStyle;
                    ctx.lineWidth = origLineWidth;
                };

                const isPointInRect = (x, y, rect) => {
                    if (!Number.isFinite(x) || !Number.isFinite(y) || !rect) return false;
                    return (
                        x >= rect.x &&
                        x <= rect.x + rect.width &&
                        y >= rect.y &&
                        y <= rect.y + rect.height
                    );
                };

                const wrapWidgetDraw = (widget, slotIndex) => {
                    if (!widget?.drawWidget) return;
                    const origDrawWidget = widget.drawWidget;
                    widget.drawWidget = function(ctx, options) {
                        const selectorWidgetWidth = getSelectorWidgetWidth();
                        const nodeWidth = Number.isFinite(this?.node?.size?.[0])
                            ? this.node.size[0]
                            : (Number.isFinite(options?.width) ? options.width : selectorWidgetWidth);
                        this.width = selectorWidgetWidth;
                        const drawResult = origDrawWidget.call(this, ctx, {
                            ...options,
                            width: selectorWidgetWidth,
                        });
                        drawSelectIcon(this, ctx, nodeWidth, slotIndex);
                        return drawResult;
                    };
                };

                const wrapWidgetPointerDown = (widget, slotIndex) => {
                    const origPointerDown = widget.onPointerDown;
                    widget.onPointerDown = function(pointer, node, canvas) {
                        setSelectedIndex(slotIndex);
                        if (typeof origPointerDown === "function") {
                            return origPointerDown.call(this, pointer, node, canvas);
                        }
                        return false;
                    };
                };

                const origOnMouseDown = this.onMouseDown;
                this.onMouseDown = function(event, pos, graphCanvas) {
                    const localX = pos?.[0];
                    const localY = pos?.[1];
                    if (Number.isFinite(localX) && Number.isFinite(localY)) {
                        const iconHitWidget = getSelectorWidgets().find(widget =>
                            isPointInRect(localX, localY, widget?.slowargoFloatSelectorIconRect)
                        );
                        if (iconHitWidget && Number.isInteger(iconHitWidget.slowargoFloatSelectorIndex)) {
                            setSelectedIndex(iconHitWidget.slowargoFloatSelectorIndex);
                            return true;
                        }
                    }
                    return origOnMouseDown?.apply(this, arguments);
                };

                const rebuildSelectorWidgets = () => {
                    const values = syncHiddenWidgets();
                    removeSelectorWidgets();

                    values.forEach((value, slotIndex) => {
                        const selectorWidget = this.addWidget(
                            "number",
                            `float_${slotIndex + 1}`,
                            value,
                            (nextValue) => {
                                const nextValues = parseValues();
                                const { min, max, step2 } = getFloatConfig();
                                nextValues[slotIndex] = quantizeValue(nextValue, min, max, step2);
                                setValuesString(nextValues);
                                setSelectedIndex(slotIndex);
                            },
                            {
                                ...getFloatConfig(),
                            }
                        );

                        selectorWidget.options = {
                            ...(selectorWidget.options || {}),
                            serialize: false,
                        };
                        selectorWidget.slowargoFloatSelectorSlot = true;
                        selectorWidget.slowargoFloatSelectorIndex = slotIndex;

                        wrapWidgetDraw(selectorWidget, slotIndex);
                        wrapWidgetPointerDown(selectorWidget, slotIndex);
                    });

                    applyConfigVisibility();
                    updateSelectorWidgetWidths();
                    app.graph.setDirtyCanvas(true, true);
                };

                const origSlotCountCallback = slotCountWidget.callback;
                slotCountWidget.callback = function(value) {
                    const callbackResult = origSlotCountCallback?.apply(this, arguments);
                    rebuildSelectorWidgets();
                    return callbackResult;
                };

                const wrapConfigWidgetCallback = (widget) => {
                    const origCallback = widget.callback;
                    widget.callback = function(value) {
                        const callbackResult = origCallback?.apply(this, arguments);
                        rebuildSelectorWidgets();
                        return callbackResult;
                    };
                };

                wrapConfigWidgetCallback(minWidget);
                wrapConfigWidgetCallback(maxWidget);
                wrapConfigWidgetCallback(stepWidget);

                const origOnConfigure = this.onConfigure;
                this.onConfigure = function(info) {
                    const configureResult = origOnConfigure?.apply(this, arguments);
                    rebuildSelectorWidgets();
                    return configureResult;
                };

                rebuildSelectorWidgets();
                return result;
            };

        } else if (nodeType?.comfyClass == "LoadImageFromOutputsPlus") { // deprecated V3 extension
            console.log("[slowargo.js]", nodeData)
            console.log("[slowargo.js]", nodeType)

            const origOnNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                console.log("[slowargo.js] LoadImageFromOutputsPlus onNodeCreated")
                const result = origOnNodeCreated?.apply(this, arguments);
                // Image widget setup
                const imageWidget = this.widgets?.find(w => w.name === "image");
                if (imageWidget) {
                    // Store original methods
                    const origSetValue = imageWidget.setValue;
                    const origCallback = imageWidget.callback;

                    imageWidget.setValue = function(v, skip_callback) {
                        const result = origSetValue?.call(this, v, skip_callback);
                        if (v && !skip_callback) {
                            updateNodePreview(this.node, v);
                        }
                        return result;
                    };

                    // Update preview on value change
                    imageWidget.callback = function(value) {
                        if (origCallback) {
                            origCallback.call(this, value);
                        }
                        updateNodePreview(this.node, this.value);
                    };

                    imageWidget.callback.call(imageWidget);
                }

                // I borrow the idea from https://github.com/if-ai/ComfyUI_IF_AI_LoadImages/blob/main/web/js/IFLoadImagesNodeS.js
                // In the refresh button callback
                const refreshBtn = this.addWidget("button", "refresh_preview", "Refresh Previews 🔄", async () => {
                    try {
                        const inputPath = this.widgets.find(w => w.name === "image_folder")?.value;

                        const options = {
                            input_path: inputPath,
                        };

                        const response = await api.fetchApi("/slowargo_api/refresh_previews", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify(options)
                        });

                        if (!response.ok) throw new Error(await response.text());
                        const result = await response.json();

                        if (!result.success) throw new Error(result.error);

                        // Update widgets
                        const imageWidget = this.widgets?.find(w => w.name === "image");

                        if (imageWidget && result.image_name?.length) {
                            imageWidget.options.values = result.image_name;
                            imageWidget.value = result.image_name[0];
                            imageWidget.callback.call(imageWidget);
                        }
                    } catch (error) {
                        console.error("Error refreshing previews:", error);
                    }
                });

                // Arrange widgets - move refresh button below image widget
                if (refreshBtn) {
                    const widgets = this.widgets.splice(-1); // Only remove one widget (refreshBtn)
                    this.widgets.splice(imageWidget ? this.widgets.indexOf(imageWidget) + 1 : 0, 0, ...widgets);
                }

                // Handle execution results
                this.onExecuted = function(output) {
                    console.log("[slowargo.js] onExecuted")
                    // if (output?.ui?.values) {
                    //     const imageWidget = this.widgets?.find(w => w.name === "image_name");
                    //     // const availableCountWidget = this.widgets?.find(w => w.name === "available_image_count");
                    //     // const maxImagesWidget = this.widgets?.find(w => w.name === "max_images");
                    //
                    //     if (imageWidget) {
                    //         // Store path mapping and image order
                    //         this.pathMapping = output.ui.values.path_mapping || {};
                    //         this.imageOrder = output.ui.values.image_order || {};
                    //
                    //         // Update widget options
                    //         if (output.ui.values.images) {
                    //             imageWidget.options.values = output.ui.values.images;
                    //
                    //             // Update available count and limits
                    //             // const count = output.ui.values.available_image_count;
                    //             // if (availableCountWidget) {
                    //             //     availableCountWidget.value = count;
                    //             // }
                    //             // if (maxImagesWidget) {
                    //             //     maxImagesWidget.options.max = count;
                    //             //     if (maxImagesWidget.value > count) {
                    //             //         maxImagesWidget.value = count;
                    //             //     }
                    //             // }
                    //         }
                    //
                    //         // Handle current selection
                    //         if (output.ui.values.current_thumbnails?.length > 0) {
                    //             const currentValue = imageWidget.value;
                    //             if (!this.pathMapping[currentValue]) {
                    //                 imageWidget.value = output.ui.values.current_thumbnails[0];
                    //             }
                    //         }
                    //
                    //         // Update preview
                    //         if (imageWidget.value) {
                    //             updateNodePreview(this, imageWidget.value);
                    //         }
                    //     }
                    // }
                };

                // Handle widget changes
                const origOnWidgetChanged = nodeType.prototype.onWidgetChanged;
                nodeType.prototype.onWidgetChanged = function (name, value) {
                    if (origOnWidgetChanged) {
                        origOnWidgetChanged.apply(this, arguments);
                    }

                    console.log("[slowargo.js] onWidgetChanged", name, value)
                    // Auto-refresh on certain changes
                    // if (["include_subfolders", "filter_type", "sort_method"].includes(name)) {
                    //     this.refreshPreviews();
                    // }
                };

                return result;
            }
        } else if (nodeType?.comfyClass == "LoadImageFromOutputPlusV1") {
            // TODO add sub_folder to remote route
            // console.log("[slowargo.js] LoadImageFromOutputPlusV1", nodeData, nodeType.prototype.constructor)
            // console.log("[slodole.log("[slowargo.js] onWidgetChanged", name, value)

            // Handle widget changes
            const origOnWidgetChanged = nodeType.prototype.onWidgetChanged;
            nodeType.prototype.onWidgetChanged = function (name, value) {
                if (origOnWidgetChanged) {
                    origOnWidgetChanged.apply(this, arguments);
                }

                console.log("[slowargo.js] onWidgetChanged", name, value)
                // Auto-refresh on certain changes
                // if (["include_subfolders", "filter_type", "sort_method"].includes(name)) {
                //     this.refreshPreviews();
                // }
            };

            const origOnNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                // console.log("[slowargo.js] LoadImageFromOutputPlusV1 onNodeCreated", this.widgets)
                const result = origOnNodeCreated?.apply(this, arguments);

                // Image widget setup
                const imageWidget = this.widgets?.find(w => w.name === "image");
                if (imageWidget) {
                    // Store original methods
                    // const origSetValue = imageWidget.setValue;
                    // const origCallback = imageWidget.callback;
                    //
                    // imageWidget.setValue = function(v, skip_callback) {
                    //     console.log("[slowargo.js] LoadImageFromOutputPlusV1 setValue", v)
                    //     const result = origSetValue?.call(this, v, skip_callback);
                    //     if (v && !skip_callback) {
                    //         updateNodePreview(this.node, v);
                    //     }
                    //     return result;
                    // };

                    // Update preview on value change
                    // imageWidget.callback = function(value) {
                    //     console.log(this.node)
                    //     console.log(value)
                    //     // 这里替换没用。call里会走 useImageUploadWidget.transform
                    //     // 在 formatPath 覆盖回去
                    //     // let node = this.node;
                    //     // if (node?.images?.length) {
                    //     //     for (let i = 0; i < node.images.length; i++) {
                    //     //         const image = node.images[i];
                    //     //         if (image.subfolder === 'clipspace' && image.filename) {
                    //     //             // Replace [output] suffix with [input] in filename
                    //     //             if (image.filename && image.filename.includes('[output]')) {
                    //     //                 image.filename = image.filename.replace(/\[output\]$/, '[input]');
                    //     //             }
                    //     //         }
                    //     //     }
                    //     // }
                    //     // console.log(this.node)
                    //     if (origCallback) {
                    //         // 会走到 useImageUploadWidget，不会用 第二个参数
                    //         // origCallback.call(this, processedValue);
                    //         origCallback.call(this);
                    //     }
                    //     // updateNodePreview(this.node, value);
                    // };

                    // imageWidget.callback.call(imageWidget);
                }
            };
        } else if (nodeType?.comfyClass == "LoadRecentImagePlusV1") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                const node = this;

                const result = origOnNodeCreated?.apply(this, arguments);
                // console.log("[slowargo.js] LoadRecentImagePlusV1 onNodeCreated", this.widgets);
                // console.log("[slowargo.js] LoadRecentImagePlusV1 onNodeCreated", this);

                const imageWidget = this.widgets?.find(w => w.name === "image");
                if (imageWidget) {
                    const origCallback = imageWidget.callback;
                    imageWidget.callback = function(value) {
                        // console.log("[slowargo.js] LoadRecentImagePlusV1 callback", node);
                        // Make the node selected. Do what processSelect() does.
                        try {
                            // If another node has been selected, it becomes multiselection if we don't call this first.
                            app.canvas.deselectAll(node);
                            app.canvas.select(node);
                            // It's deprecated but we still need to call this to bring the toolbox up
                            app.canvas.onSelectionChange?.(app.canvas.selected_nodes)
                            app.canvas.setDirty(node);
                        } catch (e) {
                            console.error("Failed to select the node", e);
                        }
                        origCallback?.call(this);
                    };
                }

                // Shift+drop an image onto the node: upload it, then open the mask editor
                const origOnDragDrop = this.onDragDrop;
                if (origOnDragDrop) {
                    this.onDragDrop = async function(e) {
                        const shift = e?.shiftKey;
                        const handled = await origOnDragDrop.apply(this, arguments);
                        if (handled && shift) {
                            ComfyApp.clipspace_return_node = node;
                            ComfyApp.open_maskeditor?.();
                            ComfyApp.clipspace_return_node = null;
                        }
                        return handled;
                    };
                }
                // const refreshWidget = this.widgets?.find(w => w.name === "refresh");
                // if (refreshWidget) {
                //     refreshWidget.hidden = true;
                // }

                const refreshFn = async function(customWatchFolders, forceOpenEditor) {
                    try {
                        // console.log("[slowargo.js] LoadRecentImagePlusV1 refresh",this, node);

                        const options = {
                            watch_folders: customWatchFolders || node.widgets.find(w => w.name === "watch_folders")?.value || "",
                        };

                        const response = await api.fetchApi("/slowargo_api/refresh_previews_recent", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify(options)
                        });

                        if (!response.ok) throw new Error(await response.text());
                        const result = await response.json();

                        if (!result.success) throw new Error(result.error);

                        // Update widgets
                        const imageWidget = node.widgets?.find(w => w.name === "image");
                        // const availableCountWidget = this.widgets?.find(w => w.name === "available_image_count");

                        if (imageWidget && result.image_name?.length) {
                            // console.log("image_name", result.image_name)
                            imageWidget.options.values = result.image_name;
                            imageWidget.value = result.image_name[0];
                            imageWidget.callback.call(imageWidget);
                        }

                        if (forceOpenEditor) {
                            ComfyApp.clipspace_return_node = node;
                            ComfyApp.open_maskeditor?.();
                            ComfyApp.clipspace_return_node = null;
                        }

                    } catch (e) {
                        console.error("Error refreshing previews:", e);
                    }
                }

                // Expose refreshFn for external use
                node.refreshImageList = refreshFn;

                // In the refresh button callback
                // Read Shift at click time: app.shiftDown is stale once the fetch returns
                const refreshBtn = this.addWidget("button", "refresh", "", (value, canvas, n, pos, e) => {
                    refreshFn(undefined, e?.shiftKey ?? app.shiftDown);
                });

                // Arrange widgets - move refresh button below watch_folders widget
                if (refreshBtn) {
                    const targetWidget = this.widgets?.find(w => w.name === "watch_folders");
                    const widgets = this.widgets.splice(-1); // Only remove one widget (refreshBtn)
                    this.widgets.splice(targetWidget ? this.widgets.indexOf(targetWidget) + 1 : 0, 0, ...widgets);
                }

                this.handleAction = async function(action) {
                    // console.log("[slowargo.js] handleAction", action);
                    if (action === "Refresh") {
                        await refreshFn();
                    }
                }

                this.constructor.exposedActions = ["Refresh"];

                return result;
            }
        } else if (nodeType?.comfyClass === "RefreshTriggerV1") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                const node = this;
                const result = origOnNodeCreated?.apply(this, arguments);

                const refreshFn = async function(forceOpenEditor) {
                    try {
                        // Find connected LoadRecentImagePlusV1 node via trigger input
                        const triggerInput = node.inputs?.find(i => i.name === "trigger");
                        if (!triggerInput || triggerInput.link == null) {
                            console.warn("[RefreshTriggerV1] No connected node. Connect trigger to a LoadRecentImagePlusV1 output.");
                            return;
                        }

                        const link = node.graph?.getLink(triggerInput.link);
                        if (!link) return;

                        const targetNode = node.graph.getNodeById(link.origin_id);
                        if (!targetNode || targetNode.comfyClass !== "LoadRecentImagePlusV1") {
                            console.warn("[RefreshTriggerV1] Connected node is not LoadRecentImagePlusV1, got:", targetNode?.comfyClass);
                            return;
                        }

                        // Use this node's watch_folders value and call target's refreshFn
                        const watchFolders = node.widgets.find(w => w.name === "watch_folders")?.value ?? "";
                        await targetNode.refreshImageList?.(watchFolders, forceOpenEditor);

                    } catch (e) {
                        console.error("[RefreshTriggerV1] Error refreshing:", e);
                    }
                };

                const refreshBtn = this.addWidget("button", "refresh", "",
                    (value, canvas, n, pos, e) => refreshFn(e?.shiftKey ?? app.shiftDown));

                // Arrange widgets - move refresh button below watch_folders widget
                if (refreshBtn) {
                    const targetWidget = this.widgets?.find(w => w.name === "watch_folders");
                    const widgets = this.widgets.splice(-1);
                    this.widgets.splice(targetWidget ? this.widgets.indexOf(targetWidget) + 1 : 0, 0, ...widgets);
                }

                this.handleAction = async function(action) {
                    if (action === "Refresh") {
                        await refreshFn();
                    }
                };

                this.constructor.exposedActions = ["Refresh"];

                // The module-level keydown listener finds nodes through these two
                this.shortcutAction = { shiftTolerant: true, run: (e) => refreshFn(e.shiftKey) };
                this.updateShortcutLabel = () => {
                    const sc = parseShortcut(node);
                    const shown = sc && [...SHORTCUT_MODS.filter(m => sc.mods.includes(m)), sc.key]
                        .map(p => p[0].toUpperCase() + p.slice(1)).join("+");
                    // undefined rather than "": Vue nodes render `label ?? name`
                    refreshBtn.label = capturingNode === node ? "Press keys (Esc / Del)"
                        : shown ? `refresh (${shown})` : undefined;
                    app.graph?.setDirtyCanvas(true, true);
                };
                this.addProperty("shortcut", "", "string");

                const origOnPropertyChanged = this.onPropertyChanged;
                this.onPropertyChanged = function(name) {
                    const changed = origOnPropertyChanged?.apply(this, arguments);
                    if (name === "shortcut") node.updateShortcutLabel();
                    return changed;
                };
                const origOnConfigure = this.onConfigure;
                this.onConfigure = function() {
                    const configured = origOnConfigure?.apply(this, arguments);
                    node.updateShortcutLabel();
                    return configured;
                };
                const origGetExtraMenuOptions = this.getExtraMenuOptions;
                this.getExtraMenuOptions = (canvas, options) => {
                    const extraOptions = origGetExtraMenuOptions?.call(this, canvas, options);
                    const entries = [{ content: "Set Shortcut…", callback: () => setCapturingNode(node) }];
                    if (parseShortcut(node)) {
                        entries.push({ content: "Clear Shortcut", callback: () => node.setProperty("shortcut", "") });
                    }
                    return Array.isArray(extraOptions) ? [...extraOptions, ...entries] : entries;
                };

                return result;
            };
        } else if (nodeType?.comfyClass == "FolderCleaner") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = origOnNodeCreated?.apply(this, arguments);
                const node = this;
                let busy = false;

                const getWidgetValue = function(name) {
                    return node.widgets?.find((w) => w.name === name)?.value;
                };

                const postJson = async function(path, body) {
                    const response = await api.fetchApi(path, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(body)
                    });
                    const data = await response.json();
                    if (!response.ok || !data.success) {
                        throw new Error(data.error || response.statusText);
                    }
                    return data;
                };

                const withBusy = function(fn) {
                    return async function() {
                        if (busy) {
                            return;
                        }
                        busy = true;
                        try {
                            await fn();
                        } catch (error) {
                            console.error("[slowargo.js] FolderCleaner failed", error);
                            getToastStore()?.add({
                                severity: "error", summary: "Folder Cleaner failed",
                                detail: error.message, life: 8000,
                            });
                        } finally {
                            busy = false;
                        }
                    };
                };

                const previewFn = withBusy(async () => {
                    const rules = getWidgetValue("rules");
                    const plan = await postJson("/slowargo_api/folder_clean_preview", { rules });
                    getToastStore()?.add({
                        severity: "info", summary: `Folder Cleaner: ${plan.count} file(s) to clean`,
                        detail: plan.report, life: 10000,
                    });
                });

                // Results go on the button label instead of a toast; the full message stays in its tooltip
                let flashTimer = null;
                const flashCleanButton = function(label, message) {
                    const button = node.widgets?.find((w) => w.name === "Clean Now");
                    if (!button) {
                        return;
                    }
                    button.label = label;
                    button.tooltip = message;
                    app.graph.setDirtyCanvas(true, true);
                    clearTimeout(flashTimer);
                    flashTimer = setTimeout(() => {
                        button.label = undefined;
                        app.graph.setDirtyCanvas(true, true);
                    }, 4000);
                };

                // Clean always previews first: the run only touches files the user confirmed in this preview
                const cleanFn = withBusy(async () => {
                    const rules = getWidgetValue("rules");
                    const action = getWidgetValue("action");
                    const plan = await postJson("/slowargo_api/folder_clean_preview", { rules });
                    if (!plan.count) {
                        flashCleanButton("Nothing to clean");
                        return;
                    }
                    const verb = action === "delete" ? "Delete" : "Move to _trash";
                    if (!window.confirm(`${verb} ${plan.count} file(s)?\n\n${plan.report}`)) {
                        return;
                    }
                    const permanent = `Permanently delete ${plan.count} file(s)? This cannot be undone.`;
                    if (action === "delete" && !window.confirm(permanent)) {
                        return;
                    }
                    const res = await postJson("/slowargo_api/folder_clean_run", {
                        rules, action, trash_keep_days: getWidgetValue("trash_keep_days"), token: plan.token,
                    });
                    flashCleanButton(`Cleaned ${res.cleaned}`, res.message);
                    if (res.cleaned) {
                        // Same reload as pressing R, minus its own two toasts on top of ours
                        await app.reloadNodeDefs();
                    }
                });

                this.addWidget("button", "Preview Clean", null, previewFn);
                this.addWidget("button", "Clean Now", null, cleanFn);

                // No reloadNodeDefs here: auto clean runs at the start of every prompt, and /object_info costs the
                // server ~0.6s of CPU that lands on the sampler. Stale combo entries go away with R or Clean Now.
                const origOnExecuted = this.onExecuted;
                this.onExecuted = function(output) {
                    origOnExecuted?.apply(this, arguments);
                    const info = output?.folder_clean?.[0];
                    if (info?.cleaned) {
                        flashCleanButton(`Cleaned ${info.cleaned}`, info.report.split("\n")[0]);
                    }
                };

                return result;
            };
        } else if (nodeType?.comfyClass == "ServerFileTransfer") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = origOnNodeCreated?.apply(this, arguments);
                const node = this;

                const getInput = function(name) {
                    return node.inputs?.find((input) => input.name === name);
                };

                const inputHasLink = function(name) {
                    const input = getInput(name);
                    return input?.link != null;
                };

                const getWidgetValue = function(name, defaultValue = "") {
                    const widget = node.widgets?.find((w) => w.name === name);
                    if (!widget) {
                        return defaultValue;
                    }
                    return widget.value;
                };

                const syncSourcePathVisibility = function() {
                    const sourcePathWidget = node.widgets?.find((w) => w.name === "source_path");
                    if (sourcePathWidget) {
                        const shouldHide = inputHasLink("image_source");
                        if (sourcePathWidget.hidden !== shouldHide) {
                            sourcePathWidget.hidden = shouldHide;
                            app.graph.setDirtyCanvas(true, true);
                        }
                    }
                };

                const getImageSourceValue = function() {
                    const input = getInput("image_source");
                    if (!input || input.link == null) {
                        throw new Error("source_path or image_source is required.");
                    }

                    const link = app.graph.links[input.link];
                    const sourceNode = link ? app.graph.getNodeById(link.origin_id) : null;
                    const imageWidget = sourceNode?.widgets?.find((w) => w.name === "image");
                    const imageValue = imageWidget?.value;

                    if (!imageValue || !String(imageValue).trim()) {
                        throw new Error("Connected image_source node has no image widget value.");
                    }

                    return String(imageValue).trim();
                };

                // Connected values are only known after a run: in Manual mode the backend resolves the
                // source and target during execution and returns them as the transfer plan.
                let transferPlan = null;
                let planVersion = 0;
                let busy = false;
                const PATH_INPUTS = ["source_path", "target_dir", "target_filename"];

                const setTransferPlan = function(plan) {
                    transferPlan = plan;
                    planVersion++;
                    const button = node.widgets?.find((w) => w.name === "Run File Transfer");
                    if (button) {
                        // label, not name: renaming a widget moves its key in the v1.53 widget value store.
                        // Kept short so it fits the node; the full target goes to the tooltip and toasts.
                        button.label = plan ? "Run File Transfer (ready)" : "Run File Transfer";
                        button.tooltip = plan ? `→ ${plan.target_dir}\\${plan.target_filename}` : undefined;
                        app.graph.setDirtyCanvas(true, true);
                    }
                };

                const origOnExecutionStart = this.onExecutionStart;
                this.onExecutionStart = function() {
                    origOnExecutionStart?.apply(this, arguments);
                    setTransferPlan(null);
                };

                const origOnExecuted = this.onExecuted;
                this.onExecuted = function(output) {
                    origOnExecuted?.apply(this, arguments);
                    setTransferPlan(output?.transfer_plan?.[0] ?? null);
                };

                const transferFn = async function () {
                    if (busy) {
                        return;
                    }
                    busy = true;
                    const button = node.widgets?.find((w) => w.name === "Run File Transfer");
                    const originalLabel = button?.label;
                    const usePlan = PATH_INPUTS.some(inputHasLink);
                    // One plan, one transfer: taken now so it cannot be committed twice, restored on failure
                    const plan = usePlan ? transferPlan : null;
                    const version = planVersion;
                    transferPlan = null;

                    try {
                        if (button) {
                            button.label = "Running...";
                            app.graph.setDirtyCanvas(true, true);
                        }

                        syncSourcePathVisibility();

                        if (inputHasLink("move_file")) {
                            throw new Error("Run File Transfer does not support connected move_file.");
                        }

                        const options = { move_file: !!getWidgetValue("move_file") };
                        if (usePlan) {
                            if (!plan) {
                                throw new Error("Connected inputs are resolved by a Manual-mode run. Run first.");
                            }
                            Object.assign(options, plan);
                        } else {
                            options.target_dir = getWidgetValue("target_dir");
                            options.target_filename = getWidgetValue("target_filename");
                            if (inputHasLink("image_source")) {
                                options.image_source = getImageSourceValue();
                            } else {
                                options.source_path = getWidgetValue("source_path");
                            }
                        }

                        const response = await api.fetchApi("/slowargo_api/file_transfer", {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify(options)
                        });

                        const result = await response.json();
                        if (!response.ok || !result.success) {
                            throw new Error(result.error || result.message || await response.text());
                        }

                        console.log("[slowargo.js] ServerFileTransfer result", result);
                        getToastStore()?.add({
                            severity: "success", summary: "File Transfer", detail: result.message, life: 4000,
                        });
                        if (button) {
                            button.label = "Done";
                            app.graph.setDirtyCanvas(true, true);
                            setTimeout(() => {
                                if (usePlan) {
                                    setTransferPlan(transferPlan); // a newer run may have planned meanwhile
                                } else {
                                    button.label = originalLabel;
                                    app.graph.setDirtyCanvas(true, true);
                                }
                            }, 1500);
                        }
                    } catch (error) {
                        console.error("[slowargo.js] ServerFileTransfer failed", error);
                        if (planVersion === version) {
                            transferPlan = plan; // no run has replaced or cleared it meanwhile
                        }
                        getToastStore()?.add({
                            severity: "error", summary: "File Transfer failed", detail: error.message, life: 8000,
                        });
                        if (button) {
                            button.label = "Failed";
                            app.graph.setDirtyCanvas(true, true);
                            setTimeout(() => {
                                if (usePlan) {
                                    setTransferPlan(transferPlan);
                                } else {
                                    button.label = originalLabel;
                                    app.graph.setDirtyCanvas(true, true);
                                }
                            }, 4000);
                        }
                    } finally {
                        busy = false;
                    }
                };

                this.addWidget("button", "Run File Transfer", null, transferFn);

                const origOnConnectionsChange = this.onConnectionsChange;
                this.onConnectionsChange = function() {
                    const connectionResult = origOnConnectionsChange?.apply(this, arguments);
                    syncSourcePathVisibility();
                    return connectionResult;
                };

                syncSourcePathVisibility();

                this.handleAction = async function (action) {
                    if (action === "Transfer") {
                        await transferFn();
                    }
                };

                this.constructor.exposedActions = ["Transfer"];

                return result;
            };
        } else if (nodeType?.comfyClass == "RunButtonNode") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = origOnNodeCreated?.apply(this, arguments);

                // 找到我们定义的 trigger_count 挂件
                const widget = this.widgets.find((w) => w.name === "trigger_count");
                // widget.type = "hidden"; // 隐藏原始输入框
                widget.hidden = true;

                const runFn = async function () {
                    // 逻辑：增加计数器触发后端更新
                    widget.value += 1;

                    // 核心：手动触发整个工作流的执行
                    app.queuePrompt(0);
                }

                this.addWidget("button", "Run Prompt", null, runFn);

                this.handleAction = async function (action) {
                    if (action === "Run") {
                        await runFn();
                    }
                }

                this.constructor.exposedActions = ["Run"];

                return result;
            };
        } else if (nodeType?.comfyClass === "RememberStrings") {
            // Start loading pinyin-pro early so it's ready when the user opens the popup
            initPinyinLib();
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const result = origOnNodeCreated?.apply(this, arguments);
                const node = this;
                const historyBtn = this.addWidget("button", "View History 📂", null, () => {
                    this.showHistoryPopup();
                });

                // mode = replace：replace_target 是 View History 最后选中的条目原文（隐藏），运行时后端用 string
                // 覆盖它；入队后目标跟到新内容见 followReplaceTargets。mode = temp 只覆盖一条 🧪 草稿
                const modeWidget = this.widgets.find(w => w.name === "mode");
                // 非 append 模式加 emoji 醒目区分；只改显示，序列化和发给后端的仍是原值。
                // 画布控件和 Vue 节点（WidgetSelect）都认 options.getOptionLabel，画布可能传 null
                const MODE_LABELS = { replace: "🔁 replace", temp: "🧪 temp" };
                if (modeWidget) modeWidget.options.getOptionLabel = (v) => MODE_LABELS[v] ?? v ?? "";
                const replaceTargetWidget = this.widgets.find(w => w.name === "replace_target");
                if (replaceTargetWidget) replaceTargetWidget.hidden = true;

                // 弹出窗口逻辑；historyPopupActive 由 showHistoryPopup 置位，失败路径与 popup.close 负责复位
                const buildHistoryPopup = async () => {
                    const store_file = this.widgets.find(w => w.name === "store_file").value;

                    // 1. 请求后端获取数据
                    let entries = []; // Initialize entries outside try block
                    try {
                        const response = await api.fetchApi(`/slowargo_api/get_string_history?store_file=${encodeURIComponent(store_file)}`);
                        if (!response.ok) {
                            throw new Error(`HTTP error! status: ${response.status}`);
                        }
                        const data = await response.json();
                        entries = data.entries; // Directly assign as entries is guaranteed
                    } catch (error) {
                        console.error("[slowargo.js] Error fetching string history:", error);
                        alert("Error fetching history: " + error.message);
                        historyPopupActive = false;
                        return;
                    }
                    // console.log("[slowargo.js] get_string_history", entries);

                    // 2. 创建搜索框和列表容器
                    const searchInput = $el("input", {
                        type: "text",
                        id: "slowargo-history-search",
                        placeholder: "🔍 Search...",
                        className: "slowargo-history-search",
                        onkeydown: (e) => {
                            if (e.key === "Enter") searchInput.blur();
                        }
                    });

                    // 列表容器（独立滚动）
                    const listContainer = $el("div", {
                        className: "slowargo-history-list-container"
                    });

                    // 置顶开关（默认开启，仅改变显示顺序，不会重写 store_file）
                    const pinToTopCheckbox = $el("input", {
                        type: "checkbox",
                        checked: localStorage.getItem(PIN_TO_TOP_KEY) !== "false",
                        onchange: async () => {
                            localStorage.setItem(PIN_TO_TOP_KEY, pinToTopCheckbox.checked);
                            renderList(await getFilteredEntries());
                        }
                    });
                    const pinToTopLabel = $el("label", {
                        className: "slowargo-history-toggle",
                        title: "\ud83d\udccc Pinned entries float to the top of this list.\n"
                            + "Unchecked: everything stays in most-recently-used order.\n"
                            + "Ignored while searching \u2014 results are ranked by match score.\n"
                            + "Display only \u2014 never changes the order stored in the file."
                    }, [pinToTopCheckbox, $el("span", {
                        className: "slowargo-history-toggle-icon",
                        textContent: "\ud83d\udccc\u2b06"
                    })]);

                    // 截断开关（默认开启）；条目常是整段 prompt，不限高会撑满整个列表
                    const clampTextCheckbox = $el("input", {
                        type: "checkbox",
                        checked: localStorage.getItem(CLAMP_TEXT_KEY) !== "false",
                        onchange: async () => {
                            localStorage.setItem(CLAMP_TEXT_KEY, clampTextCheckbox.checked);
                            renderList(await getFilteredEntries());
                        }
                    });
                    const clampTextLabel = $el("label", {
                        className: "slowargo-history-toggle",
                        title: "\u2702\ufe0f Long entries are cut off after 5 lines.\n"
                            + "Unchecked: every entry is shown in full.\n"
                            + "Hover any entry to read it in full."
                    }, [clampTextCheckbox, $el("span", {
                        className: "slowargo-history-toggle-icon",
                        textContent: "\u2702\ufe0f"
                    })]);

                    // 工具栏：搜索框 + 两个视图开关
                    const toolbar = $el("div", {
                        className: "slowargo-history-toolbar"
                    }, [searchInput, pinToTopLabel, clampTextLabel]);

                    // 包装容器
                    const wrapper = $el("div", {
                        className: "slowargo-history-wrapper"
                    }, [toolbar, listContainer]);

                    // 置顶是纯视图变换：不改动 entries 本身，也不回写文件。
                    // Array.sort 是稳定的，所以置顶区和非置顶区内部都保持原来的最近使用顺序。
                    const applyPinToTop = (list) => {
                        if (!pinToTopCheckbox.checked) return list;
                        return [...list].sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0));
                    };

                    const getFilteredEntries = async () => {
                        const query = searchInput.value.toLowerCase().trim();
                        // 有搜索词时按匹配得分排序，置顶开关只作用于无搜索词的基础顺序
                        if (!query) return applyPinToTop(entries);

                        const lib = await getPinyinLib();

                        return entries.map(item => {
                            const content = item.content;
                            const contentLower = content.toLowerCase();
                            let score = 0;

                            // 精确匹配优先级最高
                            if (contentLower === query) {
                                score = 1000; // 完全匹配
                            } else if (contentLower.startsWith(query)) {
                                score = 900; // 开头匹配
                            } else if (contentLower.includes(query)) {
                                score = 800; // 包含匹配
                            }

                            // 拼音匹配（仅对含中文的内容，且直接字符串匹配不够高分时）
                            if (lib && score < 800 && HAS_CHINESE.test(content)) {
                                // 完整/前缀拼音匹配：如 "zhong"、"zhongwen" 匹配 "中文"
                                const fullMatch = lib.match(content, query, { precision: 'medium' });
                                if (fullMatch !== null) {
                                    // 从头匹配得分更高
                                    score = Math.max(score, fullMatch[0] === 0 ? 700 : 600);
                                }
                                // 首字母缩写匹配：如 "zw" 匹配 "中文"（fullMatch 已足够高时跳过）
                                if (score < 700) {
                                    const abbrMatch = lib.match(content, query, { precision: 'first' });
                                    if (abbrMatch !== null) {
                                        score = Math.max(score, abbrMatch[0] === 0 ? 550 : 500);
                                    }
                                }
                            }

                            return { ...item, score };
                        }).filter(item => item.score > 0)
                          .sort((a, b) => b.score - a.score)
                          .map(({ score, ...rest }) => rest);
                    };

                    const renderList = (data) => {
                        listContainer.innerHTML = ""; // Clear existing content
                        const fragment = document.createDocumentFragment(); // Create a document fragment
                        const clamped = clampTextCheckbox.checked;
                        data.forEach(item => {
                            const row = $el("div", {
                                className: "slowargo-history-row"
                            });

                            // 点击内容回填并关闭
                            const text = $el("div", {
                                textContent: item.content,
                                className: `slowargo-history-text ${clamped ? "clamped" : ""}`,
                                // 截断模式下的完整内容提示由 stringTooltip.js 接管（原生 title 延迟太长）
                                onclick: () => {
                                    this.widgets.find(w => w.name === "string").value = item.content;
                                    // 选中的这条成为 replace 的覆盖目标；每次换选都回到 append，防止误覆盖
                                    if (replaceTargetWidget) replaceTargetWidget.value = item.content;
                                    if (modeWidget) modeWidget.value = "append";
                                    app.graph?.setDirtyCanvas(true, true);
                                    popup.close(); // 选中后自动关闭
                                }
                            });

                            // temp 模式的草稿：每次 temp 运行都会被覆盖，pin 它即转为正式条目
                            const tempBadge = item.temp ? $el("span", {
                                textContent: "🧪",
                                className: "slowargo-history-temp-badge",
                                title: "Temp draft: the next run in temp mode overwrites it.\n"
                                    + "Pin it, or run it in append mode, to keep it."
                            }) : null;

                            const pinBtn = $el("button", {
                                textContent: item.pinned ? "📌" : "📍",
                                className: `slowargo-history-pin-btn ${item.pinned ? "pinned" : ""}`,
                                onclick: async (e) => {
                                    e.stopPropagation();
                                    try {
                                        const res = await api.fetchApi("/slowargo_api/toggle_string_history_pin", {
                                            method: "POST",
                                            body: JSON.stringify({content: item.content, store_file})
                                        });
                                        if (!res.ok) {
                                            throw new Error(`HTTP error! status: ${res.status}`);
                                        }
                                        entries = (await res.json()).entries; // 局部刷新，直接使用 nextData.entries
                                        renderList(await getFilteredEntries()); // 保持搜索状态重新渲染
                                    } catch (error) {
                                        console.error("[slowargo.js] Error toggling pin status:", error);
                                        alert("Error toggling pin status: " + error.message);
                                    }
                                }
                            });

                            const deleteBtn = $el("button", {
                                textContent: "🗑️",
                                className: "slowargo-history-delete-btn",
                                onclick: async (e) => {
                                    e.stopPropagation(); // 防止触发回填逻辑
                                    if (confirm("Delete entry " + item.content + " ?")) {
                                        try {
                                            const res = await api.fetchApi("/slowargo_api/delete_string_history", {
                                                method: "POST",
                                                body: JSON.stringify({content: item.content, store_file})
                                            });
                                            if (!res.ok) {
                                                throw new Error(`HTTP error! status: ${res.status}`);
                                            }
                                            entries = (await res.json()).entries; // 刷新列表，直接使用 nextData.entries
                                            renderList(await getFilteredEntries()); // 保持搜索状态重新渲染
                                        } catch (error) {
                                            console.error("[slowargo.js] Error deleting history entry:", error);
                                            alert("Error deleting entry: " + error.message);
                                        }
                                    }
                                }
                            });

                            if (tempBadge) row.appendChild(tempBadge);
                            row.appendChild(text);
                            row.appendChild(pinBtn);
                            row.appendChild(deleteBtn);
                            fragment.appendChild(row); // Append to fragment instead of direct content
                        });
                        listContainer.appendChild(fragment); // Append fragment to content once
                    };

                    // 搜索过滤
                    searchInput.oninput = async () => {
                        // 有搜索词时列表按匹配得分排，置顶开关不参与，置灰表示此刻不适用
                        pinToTopCheckbox.disabled = searchInput.value.trim() !== "";
                        renderList(await getFilteredEntries());
                    };

                    renderList(await getFilteredEntries());

                    // 3. 使用 ComfyUI 内部 Dialog 弹出
                    const popup = new (await import("../../../scripts/ui/dialog.js")).ComfyDialog();

                    // 手动 Esc 监听函数
                    const handleEsc = (e) => {
                        if (e.key === "Escape") {
                            popup.close();
                        }
                    };
                    window.addEventListener("keydown", handleEsc);

                    // 点击对话框外部区域关闭
                    const handleClickOutside = (e) => {
                        // popup.element 是整个弹窗的容器，包含遮罩层和内容
                        // 如果点击事件的目标不在 popup.element 内部，则关闭弹窗
                        if (!popup.element.contains(e.target)) {
                            popup.close();
                        }
                    };
                    // 延迟添加监听器，避免本次点击立即关闭
                    setTimeout(() => {
                        window.addEventListener("click", handleClickOutside);
                    }, 0);

                    // 修改 popup 的 close 方法，确保点击遮罩层关闭时也能移除监听
                    const originalClose = popup.close;
                    popup.close = () => {
                        window.removeEventListener("keydown", handleEsc);
                        window.removeEventListener("click", handleClickOutside); // 移除点击外部监听
                        historyPopupActive = false;
                        listContainer.innerHTML = ""; // Clear existing content
                        originalClose.apply(popup);
                    };

                    popup.show(wrapper);

                    // ComfyDialog.show() 没有焦点管理，需要手动处理
                    // 自动聚焦搜索框，防止键盘事件被 canvas 拦截
                    setTimeout(() => searchInput.focus(), 0);

                    // // 使 popup 容器可获焦，并将焦点移入，防止键盘事件被 canvas 拦截
                    // popup.element.tabIndex = -1;
                    // popup.element.focus();
                };

                // Shared by the button and the shortcut: one popup at a time (fixed element ids, modal)
                this.showHistoryPopup = async () => {
                    if (historyPopupActive) return;
                    historyPopupActive = true;
                    try {
                        await buildHistoryPopup();
                    } catch (error) {
                        historyPopupActive = false;
                        throw error;
                    }
                };

                this.shortcutAction = { exclusive: true, run: () => node.showHistoryPopup() };
                this.updateShortcutLabel = () => {
                    const sc = parseShortcut(node);
                    const shown = sc && [...SHORTCUT_MODS.filter(m => sc.mods.includes(m)), sc.key]
                        .map(p => p[0].toUpperCase() + p.slice(1)).join("+");
                    // undefined rather than "": Vue nodes render `label ?? name`
                    historyBtn.label = capturingNode === node ? "Press keys (Esc / Del)"
                        : shown ? `View History 📂 (${shown})` : undefined;
                    app.graph?.setDirtyCanvas(true, true);
                };
                this.addProperty("shortcut", "", "string");

                const origOnPropertyChanged = this.onPropertyChanged;
                this.onPropertyChanged = function(name) {
                    const changed = origOnPropertyChanged?.apply(this, arguments);
                    if (name === "shortcut") node.updateShortcutLabel();
                    return changed;
                };
                const origOnConfigure = this.onConfigure;
                this.onConfigure = function() {
                    const configured = origOnConfigure?.apply(this, arguments);
                    // 加载（含刷新、切换标签页、撤销）后一律回到 append；目标保留，重新切到 replace 仍覆盖原来那条。
                    // 旧工作流没有这两个控件，按位置会把 View History 按钮的 null 读进 mode，这里一并纠正。
                    if (modeWidget) modeWidget.value = "append";
                    if (replaceTargetWidget && typeof replaceTargetWidget.value !== "string") {
                        replaceTargetWidget.value = "";
                    }
                    // 尺寸不动：保存的尺寸本来就是按当时的显示状态来的
                    applyMiniMode(false);
                    node.updateShortcutLabel();
                    return configured;
                };

                // Mini Mode：隐藏 store_file / max_entries，改在右键菜单里编辑。只是 hidden，值照常序列化、
                // 照常发给后端，控件位置不变。默认 Full（属性缺省），状态存在节点 properties 里跟工作流走。
                const MINI_PROPERTY = "slowargoMiniMode";
                const CONFIG_FIELDS = [
                    { name: "store_file", label: "Store file" },
                    { name: "max_entries", label: "Max entries" },
                ];
                const isMini = () => node.properties?.[MINI_PROPERTY] === true;
                const applyMiniMode = (resize) => {
                    const before = node.computeSize()[1];
                    for (const { name } of CONFIG_FIELDS) {
                        const w = node.widgets?.find(w => w.name === name);
                        if (w) w.hidden = isMini();
                    }
                    // 只按控件高度差增减：文本框常被拉高，refit 到 computeSize 会把它缩回最小。
                    // 折叠时所有控件都量不出高度，不调整（菜单在折叠时也不给开关）
                    if (resize && !node.flags?.collapsed) {
                        const after = node.computeSize()[1];
                        let height = Math.max(after, node.size[1] + after - before);
                        // 开着对齐网格时，加载工作流会把尺寸向上取整到网格；高度差（48）不是网格的倍数，
                        // 不对齐的话每轮 Mini → 加载 → Full 都会被向上取整一次，节点越切越高。
                        // 四舍五入到网格后 400 → 350 → 400 可以原样往返。
                        const grid = LiteGraph.alwaysSnapToGrid ? LiteGraph.CANVAS_GRID_SIZE : 0;
                        if (grid > 0) {
                            height = Math.round(height / grid) * grid;
                            if (height < after) height = Math.ceil(after / grid) * grid;
                        }
                        node.setSize([node.size[0], height]);
                    }
                    app.graph?.setDirtyCanvas(true, true);
                };
                const isLinked = (name) =>
                    node.inputs?.some(i => (i.widget?.name ?? i.name) === name && i.link != null);
                const editConfigField = ({ name, label }, event) => {
                    const w = node.widgets?.find(w => w.name === name);
                    if (!w) return;
                    askName(app, label, String(w.value ?? ""), event, (text) => {
                        let value = text;
                        if (name === "max_entries") {
                            value = Number(text);
                            if (!Number.isInteger(value) || value < 1) {
                                alert("Max entries must be a positive integer.");
                                return;
                            }
                        } else if (!text) {
                            return; // 空文件名没有意义，当作取消
                        }
                        if (value === w.value) return;
                        withUndoTransaction(app, () => {
                            w.value = value;
                            w.callback?.(value, app.canvas, node);
                        });
                        app.graph?.setDirtyCanvas(true, true);
                    });
                };
                const shorten = (s, n = 40) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

                const origGetExtraMenuOptions = this.getExtraMenuOptions;
                this.getExtraMenuOptions = (canvas, options) => {
                    const extraOptions = origGetExtraMenuOptions?.call(this, canvas, options);
                    const entries = [{ content: "Set Shortcut…", callback: () => setCapturingNode(node) }];
                    if (parseShortcut(node)) {
                        entries.push({ content: "Clear Shortcut", callback: () => node.setProperty("shortcut", "") });
                    }
                    // 折叠时量不出控件高度，切换后展开会卡在旧高度，干脆不给开关（同 FloatSelector）
                    if (!node.flags?.collapsed) {
                        entries.push({
                            content: isMini() ? "Full Mode" : "Mini Mode",
                            callback: () => {
                                withUndoTransaction(app, () => {
                                    node.properties[MINI_PROPERTY] = !isMini();
                                    applyMiniMode(true);
                                });
                            },
                        });
                    }
                    if (isMini()) {
                        for (const field of CONFIG_FIELDS) {
                            const value = shorten(String(node.widgets?.find(w => w.name === field.name)?.value ?? ""));
                            entries.push(isLinked(field.name)
                                ? { content: `${field.label}: (linked)`, disabled: true }
                                : {
                                    content: `${field.label}: ${value}…`,
                                    callback: (_v, _opts, event) => editConfigField(field, event),
                                });
                        }
                    }
                    return Array.isArray(extraOptions) ? [...extraOptions, ...entries] : entries;
                };

                return result;
            }
        } else if (nodeType?.comfyClass === "ClearHistoryNode") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function() {
                const result = origOnNodeCreated?.apply(this, arguments);
                const node = this;

                // Helper function to clear history
                const doClearHistory = () => {
                    const tracker = getWorkflowStore()?.activeWorkflow?.changeTracker;
                    if (tracker) {
                        tracker.undoQueue.length = 0;
                        tracker.redoQueue.length = 0;
                        console.log("[ClearHistoryNode] History cleared");
                    } else {
                        console.warn("[ClearHistoryNode] changeTracker not found");
                    }
                };

                // Manual clear button
                this.addWidget("button", "clear_history", "Clear History", doClearHistory);

                // Register global auto-clear handler (only once)
                if (!window.slowargo_clear_history_handler_registered) {
                    window.slowargo_clear_history_handler_registered = true;

                    api.addEventListener("execution_success", (event) => {
                        // Find all ClearHistoryNode instances with auto_clear enabled
                        app.graph._nodes?.forEach((node) => {
                            if (node.comfyClass === "ClearHistoryNode") {
                                const autoClearWidget = node.widgets?.find(w => w.name === "auto_clear");
                                if (autoClearWidget?.value) {
                                    const tracker = getWorkflowStore()?.activeWorkflow?.changeTracker;
                                    if (tracker) {
                                        tracker.undoQueue.length = 0;
                                        tracker.redoQueue.length = 0;
                                        console.log(`[ClearHistoryNode] Auto-cleared on execution success (node ${node.id})`);
                                    }
                                }
                            }
                        });
                    });
                }

                return result;
            };
        } else if (nodeType?.comfyClass === "WidgetPreset") {
            setupWidgetPreset(nodeType, nodeData, app);
        }

        // console.log("[slowargo.js] init done", nodeType?.comfyClass)
    },
    // async afterConfigureGraph(graph) {
    //     console.log("[slowargo.js] afterConfigureGraph", graph)
    // }
    commands: [
        {
            id: "slowargo.js.extension.open-external-link",
            label: "Open Image",
            icon: "pi pi-external-link",
            function: async () => {
                const selectedItems = app.canvas.selectedItems;
                if (!selectedItems || selectedItems.size === 0) {
                    console.warn("[slowargo.js] 没有选中任何节点");
                    return;
                }
                // 遍历所有选中的节点（支持多选！）
                selectedItems.forEach(node => {
                    // 图片查找逻辑
                    let imgUrl = null;
                    for (const wid of node.widgets || []) {
                        if (wid.constructor.name === "ImagePreviewWidget") {
                            if (wid.node?.imgs?.length > 0) {
                                imgUrl = wid.node.imgs[0].currentSrc;
                                break;
                            }
                        }
                    }

                    if (imgUrl) {
                        // console.log("[slowargo.js] 找到图片，新标签打开：", imgUrl, getComfyFilePathFromViewUrl(imgUrl));
                        window.open(imgUrl, '_blank');
                    }
                });
            }
        },
        {
            id: "slowargo.js.extension.maskeditor.mask",
            label: "Switch to Mask",
            function: async () => {
                // Switch to the Mask tool in the Mask Editor
                let ind = document.querySelectorAll("div.maskEditor_toolPanelIndicator")
                if (ind.length > 1) {
                    ind[0].click();
                }
            }
        },
        {
            id: "slowargo.js.extension.maskeditor.eyedropper",
            label: "Switch to Eye Dropper",
            function: async () => {
                // Switch to the Pen tool and enter color picking in the Mask Editor
                const colorInput = document.querySelector("div.maskEditor_sidePanel input[type=color]");
                if (!colorInput) {
                    return
                }
                // 1. 检查浏览器是否支持 EyeDropper API (Chrome/Edge 支持)
                if ('EyeDropper' in window) {
                    const eyeDropper = new EyeDropper();

                    try {
                        // 打开屏幕拾色器
                        const result = await eyeDropper.open();

                        // 获取颜色并赋值给 input
                        const hexColor = result.sRGBHex;
                        colorInput.value = hexColor;

                        // 触发 input 事件（如果你的业务逻辑依赖 input 事件）
                        colorInput.dispatchEvent(new Event('input', { bubbles: true }));

                        // console.log('拾取到的颜色:', hexColor);
                        // document.body.style.backgroundColor = hexColor; // 示例效果
                    } catch (e) {
                        // 用户按了 ESC 取消，或者其他错误
                        console.log('Color picking cancelled, or other error occurred', e);
                    }
                }
                // 2. 如果不支持 EyeDropper (如 Firefox/Safari)，回退到普通面板
                else {
                    console.log('Current browser does not support EyeDropper API, falling back to regular panel');
                    colorInput.click();
                }

                // Switch to pen tool
                let ind = document.querySelectorAll("div.maskEditor_toolPanelIndicator")
                if (ind.length > 1) {
                    ind[1].click();
                }
            }
        },
        {
            id: "slowargo.js.extension.maskeditor.save",
            label: "Save Mask",
            function: async () => {
                await performMaskSave();
            }
        },
    ],
    keybindings: [
        {
            combo: { key: "x", ctrl: true },
            commandId: "slowargo.js.extension.open-external-link"
        },
        {
            combo: { key: "m", ctrl: true, alt: true },
            commandId: "slowargo.js.extension.maskeditor.mask"
        },
        {
            combo: { key: "c", ctrl:true, alt: true },
            commandId: "slowargo.js.extension.maskeditor.eyedropper"
        },
        {
            combo: { key: "s", ctrl:true, alt: true },
            commandId: "slowargo.js.extension.maskeditor.save"
        }
    ],
    getSelectionToolboxCommands: (selectedItem) => {
        if (selectedItem?.widgets?.some(w => w.constructor.name === "ImagePreviewWidget")) {
            return ["slowargo.js.extension.open-external-link"];
        }
        return [];
    }
})
