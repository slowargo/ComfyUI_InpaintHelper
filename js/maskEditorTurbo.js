import { ComfyApp } from "../../scripts/app.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    loadCSS, sleep, getMaskEditorStore, getMaskEditorDataStore, getDialogStore, getToastStore, eventMatchesCommand,
    getKeybindingForEvent, isMaskNonEmpty,
} from "./utils.js";
import {
    initBrushToolOverlay,
    updateCloneStyle,
    updateSmudgeStyle,
    updateTransformStyle,
    createCloneButton,
    createSmudgeButton,
    createTransformButton,
    createToolHint,
    handleBrushToolKeydown,
    handleBrushToolKeyup,
    initCloneToolEvents,
    initSmudgeToolEvents,
    cleanupAllBrushTools,
    deactivateAllCustomTools,
} from "./brushTools/maskEditorBrushTools.js";

loadCSS(import.meta.url, "./maskEditorTurbo.css");

// === Dual frontend support ===
// Works with BOTH the new Reka-based mask editor (frontend ~v1.4x+) and the old
// PrimeVue editor (<= v1.37.2), tested up to frontend v1.53.6. Version-specific
// touch points:
//   - getEditorOverlay(): old overlay is the dialog's `.p-dialog-mask` ancestor;
//     new overlay is `dialog.previousElementSibling`.
//   - toggleEditorBlur(): only the new Reka modal locks body{pointer-events:none};
//     a body `.mask-editor-blur-active` class (with !important) frees the main UI
//     on new and is a harmless no-op on old.
//   - canvas guard: new editor has 4 canvases (img/rgb/mask/gpu), old has 3.
//   - onEditorClose(): neither version frees canvases on teardown, so the manual
//     canvas cleanup always runs.
//   - maximize button: old uses .p-dialog-maximize-button, new the lucide icon.
//   - keybindings: v1.50.2+ skips all keybindings while a modal is open, so
//     runKeybinding() dispatches them from the editor's capture-phase handler.

// === Editor State ===
const editorState = {
    // Fast Forward Mode
    cycleInProgress: false, // cycle 是否在进行中（防止重入）
    fastForwardModeOn: true, // Fast Forward Mode 是否启用（通过 toggle 控制）
    sourceNodeId: null,     // 发起 Fast Forward 的节点 ID

    // Editor Blur
    isBlurred: false,       // 编辑器是否模糊化（默认清晰，可按 Esc 切到模糊态）
    savedDismissProps: null, // Reka 下 blur 期间保存的 dialog dismiss 选项，退出 blur 时恢复

    /**
     * Previous base-layer visibility captured at Alt-hold start in eraser mode.
     * `null` means Alt-hold override is inactive.
     * @type {boolean|null}
     */
    eraserAltBaseWasVisible: null,
};

// === Color Memory ===
const colorMemory = {
    key: "slowargo_fast_forward_color",
    save: function(hexColor) {
        localStorage.setItem(this.key, hexColor);
    },
    load: function() {
        return localStorage.getItem(this.key);
    }
};

function createClipspaceLayerRef(filename, subfolder) {
    return {
        filename,
        subfolder,
        type: "input",
    };
}

// The editor saves clipspace layers to input/clipspace/ up to v1.37.2 and to the input root
// since v1.47.3 (#12318). The backend's "clipspace [N][input]" covers both, newest first, e.g.
// "clipspace/clipspace-painted-masked-123.png [input]" or "clipspace-painted-masked-123.png [input]".
const CLIPSPACE_NAME_RE = /^(?:(clipspace)\/)?clipspace-painted-masked-(\d+)\.png/;

async function getLatestClipspaceFilename() {
    try {
        const response = await api.fetchApi('/slowargo_api/refresh_previews_recent', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({watch_folders: 'clipspace [4][input]'})
        });
        const data = await response.json();
        return data.image_name?.find(name => CLIPSPACE_NAME_RE.test(name)) || null;
    } catch (error) {
        console.error("[slowargo.js] Failed to get latest clipspace filename:", error);
        return null;
    }
}

function syncReloadedClipspaceState({
    reloadMaskOnly,
    timestamp,
    subfolder,
    baseImg,
    baseUrl,
    maskImg,
    maskUrl,
    paintImg,
    paintUrl,
}) {
    const maskEditorStore = getMaskEditorStore();
    const dataStore = getMaskEditorDataStore();
    const inputData = dataStore?.inputData;

    if (!inputData) {
        return;
    }

    inputData.maskLayer = {
        image: maskImg,
        url: maskUrl,
    };

    if (!reloadMaskOnly && baseImg && baseUrl) {
        inputData.baseLayer = {
            image: baseImg,
            url: baseUrl,
        };
        inputData.sourceRef = createClipspaceLayerRef(`clipspace-mask-${timestamp}.png`, subfolder);
        if (maskEditorStore) {
            maskEditorStore.image = baseImg;
        }
    }

    if (!reloadMaskOnly) {
        inputData.paintLayer = paintImg && paintUrl ? {
            image: paintImg,
            url: paintUrl,
        } : undefined;
        if (dataStore.outputData) {
            dataStore.outputData = null;
        }
    }
}

// === Load Clipspace Content to Current Editor ===
async function loadClipspaceToEditor(reloadMaskOnly = false) {
    try {
        const clipspaceFilename = await getLatestClipspaceFilename();
        if (!clipspaceFilename) {
            console.warn("[slowargo.js] No clipspace files found");
            return;
        }

        const [, subfolder = "", timestamp] = clipspaceFilename.match(CLIPSPACE_NAME_RE) || [];
        if (!timestamp) {
            console.warn("[slowargo.js] Invalid clipspace filename");
            return;
        }

        const canvases = document.querySelectorAll("#maskEditorCanvasContainer canvas");
        if (canvases.length < 3) return; // 3 (old: img/rgb/mask) or 4 (new: +gpu); only [0..2] used

        console.log("[slowargo.js] Loading clipspace, timestamp:", timestamp, "maskOnly:", reloadMaskOnly);

        // Click Clear button to reset mask and GPU state
        // const clearBtn = document.querySelector("#global-mask-editor > div.flex.items-center > div > button:nth-child(4)");
        // if (clearBtn) {
        //     clearBtn.click();
        //     await new Promise(resolve => setTimeout(resolve, 200));
        // } else {
        //     console.warn("[slowargo.js] Clear button not found");
        // }

        const params = `${app.getPreviewFormatParam?.() || ""}${app.getRandParam?.() || ""}`;
        const loadImg = (url) => new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.onload = () => resolve(img);
            img.onerror = reject;
            img.src = url;
        });

        const query = `subfolder=${subfolder}&type=input`;
        const maskUrl = api.apiURL(`/view?filename=clipspace-mask-${timestamp}.png&${query}&channel=a${params}`);
        const baseUrl = api.apiURL(`/view?filename=clipspace-mask-${timestamp}.png&${query}&channel=rgb${params}`);
        const paintUrl = api.apiURL(`/view?filename=clipspace-paint-${timestamp}.png&${query}${params}`);

        // Load mask layer
        const maskImg = await loadImg(maskUrl);
        const maskCtx = canvases[2].getContext('2d', {willReadFrequently: true});
        maskCtx.clearRect(0, 0, canvases[2].width, canvases[2].height);
        maskCtx.drawImage(maskImg, 0, 0, canvases[2].width, canvases[2].height);
        maskImg.src = '';

        // Invert alpha channel
        const maskData = maskCtx.getImageData(0, 0, canvases[2].width, canvases[2].height);
        for (let i = 3; i < maskData.data.length; i += 4) {
            maskData.data[i] = 255 - maskData.data[i];
        }
        maskCtx.putImageData(maskData, 0, 0);

        let baseImg = null;
        let paintImg = null;

        // Load base layer if not mask-only
        if (!reloadMaskOnly) {
            baseImg = await loadImg(baseUrl);
            const baseCtx = canvases[0].getContext('2d', {willReadFrequently: true});
            baseCtx.clearRect(0, 0, canvases[0].width, canvases[0].height);
            baseCtx.drawImage(baseImg, 0, 0, canvases[0].width, canvases[0].height);
            // Keep baseImg.src: it becomes store.image, whose width/height drive the size label and pan/zoom

            // Load paint layer (optional)
            try {
                paintImg = await loadImg(paintUrl);
                const paintCtx = canvases[1].getContext('2d', {willReadFrequently: true});
                paintCtx.clearRect(0, 0, canvases[1].width, canvases[1].height);
                paintCtx.drawImage(paintImg, 0, 0, canvases[1].width, canvases[1].height);
                paintImg.src = '';
            } catch (e) {
                // Paint layer is optional
                paintImg = null;
            }
        }

        syncReloadedClipspaceState({
            reloadMaskOnly,
            timestamp,
            subfolder,
            baseImg,
            baseUrl,
            maskImg,
            maskUrl,
            paintImg,
            paintUrl,
        });

        // Sync GPU textures via Pinia store's canvasHistory.
        // saveState() increments currentStateIndex, which triggers the watch
        // in useBrushDrawing.ts that calls updateGPUFromCanvas().
        const store = getMaskEditorStore();
        if (store?.canvasHistory?.saveState) {
            store.canvasHistory.saveState();
            console.log("[slowargo.js] GPU sync triggered via canvasHistory.saveState()");
        } else {
            console.warn("[slowargo.js] Pinia store not accessible, GPU textures may be stale");
        }

        console.log("[slowargo.js] Clipspace loaded successfully");
        return clipspaceFilename; // Return clipspace filename for skip-save optimization
    } catch (error) {
        console.error("[slowargo.js] Failed to load clipspace:", error);
        return null;
    }
}
// === Fast Forward Mode Helper Functions ===

// === Editor Blur Toggle ===
/** Get the dialog overlay element across both frontend variants. */
function getEditorOverlay() {
    const dialog = document.querySelector('.mask-editor-dialog');
    if (!dialog) return null;
    // Old PrimeVue: dialog is nested inside its `.p-dialog-mask` overlay.
    // New Reka: overlay and content are teleported as siblings (overlay first).
    return dialog.closest('.p-dialog-mask') || dialog.previousElementSibling;
}

// A Reka dialog (v1.53.6) dismisses itself on a pointer-down outside it, so in blur mode clicking a main-UI
// input or a ComfyDialog popup (View History) closes the editor. Turn that off while blurred. PrimeVue
// (v1.37.2) binds these props straight onto its Dialog and has no such dismissal, so leave it alone.
// savedDismissProps is non-null exactly while this override is active (Reka + blurred).
function setEditorOutsideDismiss(enabled) {
    const props = getDialogStore()?.dialogStack.find(d => d.key === 'global-mask-editor')?.dialogComponentProps;
    if (props?.renderer !== 'reka') return;
    if (enabled) {
        props.dismissableMask = editorState.savedDismissProps?.dismissableMask;
        editorState.savedDismissProps = null;
    } else {
        editorState.savedDismissProps = { dismissableMask: props.dismissableMask };
        props.dismissableMask = false;
    }
}

// The Reka modal's FocusScope (a document-level focusin/focusout listener) pulls focus back into the dialog
// whenever it leaves, so in blur mode nothing in the main UI can be typed into. Stop focus events that leave
// the editor at <html>, before they bubble to document; element-level listeners still get them and focus
// itself moves normally. Known limits: Reka layers opened from the main UI while blurred (Select, Settings)
// lose their own focus handling too, and FocusScope can still refocus the editor if its last focused
// element is removed.
function onBlurredFocusEvent(e) {
    if (!editorState.savedDismissProps) return;
    const dialog = document.querySelector(".mask-editor-dialog");
    const outside = e.type === 'focusin' ? e.target : e.relatedTarget;
    if (dialog && outside instanceof Node && !dialog.contains(outside)) {
        e.stopPropagation();
    }
}

function toggleEditorBlur() {
    editorState.isBlurred = !editorState.isBlurred;
    const editor = document.querySelector(".mask-editor-dialog");
    const mask = getEditorOverlay();
    setEditorOutsideDismiss(!editorState.isBlurred);

    if (editor) {
        if (editorState.isBlurred) {
            editor.classList.add("editor-blurred");
            // Hide mask overlay
            if (mask) mask.classList.add("editor-blurred-mask");
            document.body.classList.add('mask-editor-blur-active');
        } else {
            editor.classList.remove("editor-blurred");
            // Show mask overlay
            if (mask) mask.classList.remove("editor-blurred-mask");
            document.body.classList.remove('mask-editor-blur-active');
            // Focus may still sit in a main-UI input typed into while blurred; editor keys (Enter) must not go there.
            // blur() first: the PrimeVue editor root (v1.37.2) is not focusable, so focus() alone would be a no-op.
            if (!editor.contains(document.activeElement)) {
                document.activeElement?.blur();
                editor.focus();
            }

            // Restore selected node when returning from blur
            if (editorState.sourceNodeId) {
                const node = app.graph.getNodeById(editorState.sourceNodeId);
                if (node) {
                    app.canvas.selectNodes([node]);
                    console.log("[slowargo.js] Restored selected node:", node.id);
                }
            }
        }
    }
    console.log("[slowargo.js] Editor blur toggled:", editorState.isBlurred ? "blurred" : "focused");
}

function getFastForwardTargetNode() {
    // 使用 open_maskeditor 打开 mask editor 时。兜底值，不一定是当前选择的节点
    // 打开 editor 后我把 clipspace_return_node 置空了，这里应该也用不上了
    let selectedNode = ComfyApp.clipspace_return_node;

    // 使用 commandStore.execute('Comfy.MaskEditor.OpenMaskEditor') 打开 mask editor 时。最常用打开方式，优先使用
    const selectedNodes = app.canvas.selected_nodes;
    if (selectedNodes && Object.keys(selectedNodes).length === 1) {
        selectedNode = Object.values(selectedNodes)[0];
    } else {
        console.log("[slowargo.js] Fast Forward mode: using clipspace_return_node from canvas");
    }

    if (selectedNode?.comfyClass !== "LoadRecentImagePlusV1") {
        return null;
    }
    return selectedNode;
}

async function performMaskSave() {
    // Save current color before saving mask
    const colorInput = document.querySelector("div.maskEditor_sidePanel input[type=color]");
    if (colorInput && colorInput.value) {
        colorMemory.save(colorInput.value);
    }

    await waitForStrokeCommit(5000);

    // Wait for save button to be enabled and click it
    for (let i = 0; i < 20; i++) {
        const btn = document.querySelector("#global-mask-editor button:has(i.pi-check)");
        if (!btn) throw new Error("Save button not found");
        if (!btn.disabled) {
            btn.click();
            return;
        }
        await sleep(100);
    }
    throw new Error("Save button remained disabled");
}

function waitForExecutionComplete(timeoutMs = 120000) {
    return new Promise((resolve, reject) => {
        const timeoutId = setTimeout(() => {
            cleanup();
            reject(new Error("Execution timed out"));
        }, timeoutMs);

        function onExecutionSuccess(event) {
            cleanup();
            resolve("success");
        }

        function onExecutionError(event) {
            cleanup();
            reject(new Error("Execution error: " + (event?.detail?.exception_message || "unknown")));
        }

        function onExecutionInterrupted(event) {
            cleanup();
            reject(new Error("Execution interrupted"));
        }

        function cleanup() {
            clearTimeout(timeoutId);
            api.removeEventListener("execution_success", onExecutionSuccess);
            api.removeEventListener("execution_error", onExecutionError);
            api.removeEventListener("execution_interrupted", onExecutionInterrupted);
        }

        api.addEventListener("execution_success", onExecutionSuccess);
        api.addEventListener("execution_error", onExecutionError);
        api.addEventListener("execution_interrupted", onExecutionInterrupted);
    });
}

async function executeFastForwardCycle(targetNode, skipSaveWithClipspace = null) {
    editorState.cycleInProgress = true;

    try {
        if (skipSaveWithClipspace) {
            // Reload All + Shift: clipspace files already on disk, skip redundant save.
            // Just save color, update widget to existing clipspace file, and close editor.
            console.log("[slowargo.js] Fast Forward Mode: Skipping save, using existing clipspace:", skipSaveWithClipspace);
            const colorInput = document.querySelector("div.maskEditor_sidePanel input[type=color]");
            if (colorInput?.value) colorMemory.save(colorInput.value);

            const imageWidget = targetNode.widgets?.find(w => w.name === 'image');
            if (imageWidget) {
                imageWidget.value = skipSaveWithClipspace;
            }

            // Close editor without saving (click Cancel button)
            const cancelBtn = document.querySelector("#global-mask-editor button:has(i.pi-times)");
            if (cancelBtn) cancelBtn.click();
        } else {
            console.log("[slowargo.js] Fast Forward Mode: Saving mask...");
            await performMaskSave();
        }

        // Wait for editor to close completely
        console.log("[slowargo.js] Fast Forward Mode: Waiting for editor to close...");
        for (let i = 0; i < 50; i++) {
            if (!ComfyApp.maskeditor_is_opended()) break;
            await sleep(100);
        }

        console.log("[slowargo.js] Fast Forward Mode: Executing workflow...");
        app.queuePrompt(0);

        await waitForExecutionComplete();

        await sleep(500);

        console.log("[slowargo.js] Fast Forward Mode: Refreshing image...");
        const node = app.graph.getNodeById(targetNode.id);
        if (!node || !node.refreshImageList) {
            console.warn("[slowargo.js] Fast Forward Mode: target node lost or no refreshImageList");
            return;
        }

        editorState.sourceNodeId = node.id;
        await node.refreshImageList(null, true);

        // MutationObserver will automatically call restoreColorAndAddToggle when editor opens
        console.log("[slowargo.js] Fast Forward Mode: cycle complete");

    } catch (error) {
        console.error("[slowargo.js] Fast Forward Mode: cycle failed", error);
    } finally {
        editorState.cycleInProgress = false;
    }
}

function restoreColorAndAddToggle() {
    const colorInput = document.querySelector("div.maskEditor_sidePanel input[type=color]");
    const savedColor = colorMemory.load();

    if (colorInput && savedColor) {
        colorInput.value = savedColor;
        colorInput.dispatchEvent(new Event('input', { bubbles: true }));
        colorInput.dispatchEvent(new Event('change', { bubbles: true }));
        console.log("[slowargo.js] Restored color:", savedColor);
    }

    // 检查是否来自LoadRecentImagePlusV1
    const targetNode = getFastForwardTargetNode();
    if (!targetNode) {
        console.log("[slowargo.js] Fast Forward Mode: target node not found, skipping toggle");
        editorState.sourceNodeId = null;
        return false;
    }

    editorState.sourceNodeId = targetNode.id;

    // Add Fast Forward toggle button if not already added
    addFastForwardToggleButton();

    // === 最大化 mask editor dialog ===
    // Old PrimeVue: .p-dialog-maximize-button; new Reka: DialogMaximize lucide icon.
    const maximizeBtn = document.querySelector('.mask-editor-dialog button.p-dialog-maximize-button')
        || document.querySelector('.mask-editor-dialog .icon-\\[lucide--maximize-2\\]')?.closest('button');
    if (maximizeBtn) {
        maximizeBtn.click();
    }

    // Reset blur state on editor open
    editorState.isBlurred = false;
    editorState.savedDismissProps = null;

    return true;
}

function cleanupFastForwardUI(dialog) {
    if (!dialog) return;

    // Remove button container from the dialog
    const buttonContainer = dialog.querySelector(".ff-mode-button-container");
    if (buttonContainer) {
        buttonContainer.innerHTML = '';
        buttonContainer.parentNode?.removeChild(buttonContainer);
    }

    // Clear dialog reference and dataset to aid garbage collection
    if (dialog.dataset.blurListenerAdded) {
        delete dialog.dataset.blurListenerAdded;
    }

    console.log("[slowargo.js] Cleaned up Fast Forward UI elements");
}

/**
 * Toggle a mask editor layer checkbox and notify Vue via `change`.
 *
 * @param {HTMLInputElement | null | undefined} checkbox - Target layer checkbox element.
 * @param {boolean} checked - Desired checked state.
 * @returns {void}
 */
function setLayerCheckboxChecked(checkbox, checked) {
    if (!checkbox) return;
    if (checkbox.checked === checked) return;
    checkbox.checked = checked;
    checkbox.dispatchEvent(new Event('change', { bubbles: true }));
}

/**
 * Force paint layer as active and visible.
 * Syncs visibility through Vue's own change handler to keep checkbox state consistent.
 */
function activateAndShowPaintLayer() {
    const store = getMaskEditorStore();
    if (!store) return;

    store.activeLayer = 'rgb';

    // Ensure paint layer is visible by triggering Vue's change handler on the checkbox.
    // Checkbox order in ImageLayerSettingsPanel: [mask, paint, baseImage]
    const checkboxes = document.querySelectorAll('.maskEditor_sidePanelLayerCheckbox');
    const paintCheckbox = checkboxes?.[1];
    setLayerCheckboxChecked(paintCheckbox, true);

    // console.log("[slowargo.js] activated paint layer");
}

/**
 * Start temporary Alt-hold override for eraser tool:
 * switch active layer to paint and hide base layer, while remembering base visibility.
 *
 * @returns {void}
 */
function beginEraserAltHoldOverride() {
    if (editorState.eraserAltBaseWasVisible !== null) return;

    const store = getMaskEditorStore();
    if (!store || store.currentTool !== 'eraser') return;

    const checkboxes = document.querySelectorAll('.maskEditor_sidePanelLayerCheckbox');
    const baseCheckbox = checkboxes?.[2];
    if (!baseCheckbox) return;

    editorState.eraserAltBaseWasVisible = !!baseCheckbox.checked;

    activateAndShowPaintLayer();
    setLayerCheckboxChecked(baseCheckbox, false);
}

/**
 * Restore base-layer visibility after Alt-hold override ends.
 *
 * @returns {void}
 */
function restoreEraserAltHoldOverride() {
    if (editorState.eraserAltBaseWasVisible === null) return;
    const baseWasVisible = editorState.eraserAltBaseWasVisible;
    editorState.eraserAltBaseWasVisible = null;
    const checkboxes = document.querySelectorAll('.maskEditor_sidePanelLayerCheckbox');
    const baseCheckbox = checkboxes?.[2];
    setLayerCheckboxChecked(baseCheckbox, baseWasVisible);
}

function addFastForwardToggleButton() {
    // Check if toggle already exists
    if (document.querySelector(".fast-forward-mode-toggle")) {
        return;
    }

    // Find a button in the topbar
    const refBtn = document.querySelector("#global-mask-editor button:has(i.pi-check)");
    if (!refBtn) {
        console.warn("[slowargo.js] Fast Forward Mode: undo button not found");
        return;
    }

    // Create Reload Mask Layer Only button
    const reloadMaskOnlyBtn = document.createElement("button");
    reloadMaskOnlyBtn.className = "reload-mask-button";
    reloadMaskOnlyBtn.title = "Restore Mask Layer Only: Load mask layer from most recent clipspace";
    const reloadMaskOnlyIcon = document.createElement("i");
    reloadMaskOnlyIcon.className = "pi pi-refresh";
    reloadMaskOnlyBtn.appendChild(reloadMaskOnlyIcon);
    const reloadMaskOnlyText = document.createElement("span");
    reloadMaskOnlyText.textContent = "Mask";
    reloadMaskOnlyBtn.appendChild(reloadMaskOnlyText);

    reloadMaskOnlyBtn.addEventListener("click", async (e) => {
        await loadClipspaceToEditor(true);
        if (e.shiftKey) {
            const targetNode = app.graph.getNodeById(editorState.sourceNodeId);//getFastForwardTargetNode();
            if (targetNode && editorState.fastForwardModeOn) {
                console.log("[slowargo.js] Shift+Reload triggered, executing Fast Forward cycle");
                await executeFastForwardCycle(targetNode);
            }
        }
    });

    // Create Reload All Layers button
    const reloadAllBtn = document.createElement("button");
    reloadAllBtn.className = "reload-mask-button";
    reloadAllBtn.title = "Restore All Layers: Load base, mask, and paint layers from most recent clipspace";
    const reloadAllIcon = document.createElement("i");
    reloadAllIcon.className = "pi pi-refresh";
    reloadAllBtn.appendChild(reloadAllIcon);
    const reloadAllText = document.createElement("span");
    reloadAllText.textContent = "All";
    reloadAllBtn.appendChild(reloadAllText);

    reloadAllBtn.addEventListener("click", async (e) => {
        const clipspaceFilename = await loadClipspaceToEditor(false);
        if (e.shiftKey) {
            const targetNode = app.graph.getNodeById(editorState.sourceNodeId);//getFastForwardTargetNode();
            if (targetNode && editorState.fastForwardModeOn) {
                console.log("[slowargo.js] Shift+Reload All triggered, executing Fast Forward cycle (skip save)");
                await executeFastForwardCycle(targetNode, clipspaceFilename);
            }
        }
    });

    // Create toggle button
    const toggleBtn = document.createElement("button");
    toggleBtn.className = "fast-forward-mode-toggle";
    toggleBtn.title = "Fast Forward Mode (Click to toggle): Press Enter to save and run prompt, and auto refresh after completion";
    const icon = document.createElement("i");
    icon.className = "pi pi-fast-forward";
    toggleBtn.appendChild(icon);
    const text = document.createElement("span");
    text.textContent = "FF";
    toggleBtn.appendChild(text);

    // Update style based on enabled state
    function updateToggleStyle() {
        if (editorState.fastForwardModeOn) {
            toggleBtn.classList.add("enabled");
            toggleBtn.classList.remove("disabled");
        } else {
            toggleBtn.classList.add("disabled");
            toggleBtn.classList.remove("enabled");
        }
    }

    toggleBtn.addEventListener("click", () => {
        editorState.fastForwardModeOn = !editorState.fastForwardModeOn;
        updateToggleStyle();
        console.log("[slowargo.js] Fast Forward Mode:", editorState.fastForwardModeOn ? "enabled" : "disabled");
    });

    // Create a container for buttons at top-left of canvas (avoiding sidebar)
    let buttonContainer = document.querySelector(".ff-mode-button-container");
    if (!buttonContainer) {
        buttonContainer = document.createElement("div");
        buttonContainer.className = "ff-mode-button-container";

        const canvasContainer = document.querySelector("#maskEditorCanvasContainer");
        if (canvasContainer && canvasContainer.parentNode) {
            canvasContainer.parentNode.classList.add("ff-mode-canvas-container-parent");
            canvasContainer.parentNode.insertBefore(buttonContainer, canvasContainer);
        }
    }

    // Create Blur toggle button (clear → blur)
    const blurBtn = document.createElement("button");
    blurBtn.className = "reload-mask-button";
    blurBtn.title = "Blur Mode (Esc): Minimize editor to left side and access main interface";
    const blurIcon = document.createElement("i");
    blurIcon.className = "pi pi-eye-slash";
    blurBtn.appendChild(blurIcon);

    blurBtn.addEventListener("click", () => {
        if (!editorState.isBlurred) {
            toggleEditorBlur();
        }
    });

    // Create Clone Brush, Smudge Brush, and Transform Tool buttons
    const cloneBtn = createCloneButton();
    const smudgeBtn = createSmudgeButton();
    const transformBtn = createTransformButton();

    buttonContainer.appendChild(toggleBtn);
    buttonContainer.appendChild(cloneBtn);
    buttonContainer.appendChild(smudgeBtn);
    buttonContainer.appendChild(transformBtn);
    buttonContainer.appendChild(reloadMaskOnlyBtn);
    buttonContainer.appendChild(reloadAllBtn);
    buttonContainer.appendChild(blurBtn);
    buttonContainer.appendChild(createToolHint());

    updateToggleStyle();
    updateCloneStyle();
    updateSmudgeStyle();
}

// Keyboard event handlers for mask editor
function onMaskEditorKeyup(e) {
    if (!ComfyApp.maskeditor_is_opended()) return;

    if (!e.altKey) {
        restoreEraserAltHoldOverride();
    }

    // In blur mode, let all keyboard events pass through to main UI
    if (editorState.isBlurred) return;

    handleBrushToolKeyup(e);
}

const TEXT_INPUT_CTRL_KEYS = new Set(['A', 'C', 'V', 'X', 'Z', 'Y', 'P', 'BACKSPACE', 'DELETE',
    'HOME', 'END', 'ARROWLEFT', 'ARROWRIGHT']);

// Frontend >= v1.50.2 skips every keybinding while a modal (the mask editor) is open.
// Older frontends (v1.37.2) still run them, so leave those alone.
function coreBlocksModalKeybindings() {
    const [major, minor, patch] = (window.__COMFYUI_FRONTEND_VERSION__ || '0.0.0').split('.').map(Number);
    return major > 1 || (major === 1 && (minor > 50 || (minor === 50 && patch >= 2)));
}

// Commands meant to run while the editor is open. The core's own brush size keys ([ / ]) are blocked
// by the modal check too. Comfy.MaskEditor.OpenMaskEditor is left to switchMode() (blur toggle).
const EDITOR_COMMAND_PREFIXES = ['slowargo.js.extension.maskeditor.', 'Comfy.MaskEditor.BrushSize.'];

// Run the command bound to this key while the editor is open.
// allCommands=false limits this to EDITOR_COMMAND_PREFIXES.
function runKeybinding(e, allCommands) {
    if (!coreBlocksModalKeybindings()) return false;
    const keybinding = getKeybindingForEvent(e);
    if (!keybinding) return false;
    if (!allCommands && !EDITOR_COMMAND_PREFIXES.some(p => keybinding.commandId.startsWith(p))) return false;

    const target = e.composedPath()[0];
    const targetElementId = keybinding.targetElementId === 'graph-canvas'
        ? 'graph-canvas-container'
        : keybinding.targetElementId;
    if (targetElementId && !document.getElementById(targetElementId)?.contains(target)) return false;

    // Same idea as KeyComboImpl.isReservedByTextInput: leave editing keys to text fields
    const inTextInput = target?.tagName === 'TEXTAREA' || target?.tagName === 'INPUT' || target?.isContentEditable
        || (target?.tagName === 'SPAN' && target.classList.contains('property_value'));
    const ctrl = e.ctrlKey || e.metaKey;
    if (inTextInput && ((!ctrl && !e.altKey) || (ctrl && !e.altKey && TEXT_INPUT_CTRL_KEYS.has(e.key.toUpperCase())))) {
        return false;
    }

    e.preventDefault();
    e.stopImmediatePropagation();
    app.extensionManager.command.execute(keybinding.commandId);
    return true;
}

// With the GPU brush, drawEnd reads the stroke back into maskCanvas/rgbCanvas asynchronously (mapAsync) and
// hides the active layer (opacity '0') until that readback and the history save are done.
// The layer panel also sets '0' for a hidden layer or mask opacity 0, so only the active layer counts and
// mask opacity 0 is excluded; a hidden active layer still costs one timeout.
function isStrokeCommitting() {
    const store = getMaskEditorStore();
    if (!store) return false;
    const rgb = store.activeLayer === 'rgb';
    const canvas = rgb ? store.rgbCanvas : store.maskCanvas;
    return canvas?.style.opacity === '0' && (rgb || store.maskOpacity > 0);
}

async function waitForStrokeCommit(timeoutMs = 1000) {
    const deadline = performance.now() + timeoutMs;
    while (isStrokeCommitting() && performance.now() < deadline) {
        await new Promise(requestAnimationFrame);
    }
}

async function onMaskEditorKeydown(e) {
    if (!ComfyApp.maskeditor_is_opended()) return;

    function switchMode() {
        // 不区分 blur 模式和 focused 模式 的公共逻辑
        // Toggle blur mode when user presses the keybinding for Comfy.MaskEditor.OpenMaskEditor command
        if (eventMatchesCommand(e, 'Comfy.MaskEditor.OpenMaskEditor')) {
            e.preventDefault();
            e.stopImmediatePropagation();
            toggleEditorBlur();
            return true;
        }

        // Esc key toggles blur mode (intercept before blur mode pass-through)
        if (e.key === 'Escape') {
            // If mask is empty, let dialog close naturally
            // Or we can long press Esc to force close
            if (e.repeat || !isMaskNonEmpty()) {
                return true;
            }
            // Mask is non-empty: toggle blur state and prevent dialog from closing
            e.preventDefault();
            e.stopImmediatePropagation();
            toggleEditorBlur();
            return true;
        }
        return false;
    }

    if (runKeybinding(e, false)) return;

    let targetNode = getFastForwardTargetNode();

    const isUndoRedo = (e.ctrlKey || e.metaKey) &&
        (e.key === 'z' || e.key === 'Z' || e.key === 'y' || e.key === 'Y');

    if (editorState.isBlurred) {
        // blur mode

        // Exit blur mode?
        if (switchMode()) {
            return;
        }

        // 因为 editor 未关闭，src/composables/maskeditor/useKeyboard.ts 的 event handler 仍然有效，在主界面操作时默认会走
        //   editor 的键盘事件 handler，即空格、CTRL+Z、CTRL+Y 会被拦截
        // 仅仅阻止事件传播到 useKeyboard.ts 也不够完美。此时 maskeditor_is_opended, 因此主界面的 src/scripts/changeTracker.ts 也是
        //   不工作的，无法使用快捷键触发 undo/redo。暂时无解，但允许 default handler 至少让 textarea 的 undo/redo 可以工作

        // 进入 blur 模式后可能选了其他非LoadRecentImagePlusV1节点，getFastForwardTargetNode() 会返回 null
        // 让 targetNode 有值避免下面 return，继续走后面的 Escape 键处理函数，退出 blur 模式
        // targetNode = app.graph.getNodeById(editorState.sourceNodeId);

        // 阻止空格键继续传播到 useKeyboard.ts, 但 default handler 仍然允许执行，从而允许在主界面文本框输入空格
        if (e.key === ' ') {
            e.stopImmediatePropagation();
            return;
        }

        // Block undo/redo shortcuts in blur mode to prevent useKeyboard.ts from handling them
        // Allow default handler to enable undo/redo work in textarea in the main interface
        if (isUndoRedo) {
            // e.preventDefault();
            e.stopImmediatePropagation();
            return;
        }

        // Otherwise, let all keyboard events pass through to main UI
        runKeybinding(e, true);
    } else {
        if (e.altKey) {
            beginEraserAltHoldOverride();
        }

        // focused mode

        // My node only. Do nothing for normal node's mask editor
        if (!targetNode) return true;

        // Brush radius adjustment and Esc handling for brush tools
        if (handleBrushToolKeydown(e)) {
            return;
        }

        // Enter blur mode?
        if (switchMode()) {
            return;
        }

        // Non blur more. disable undo/redo shortcuts outside the mask editor
        if (isUndoRedo) {
            e.preventDefault(); // Prevent browser's default undo behavior (textarea undo)
            // Don't to this. It will break undoing in the mask editor
            //e.stopImmediatePropagation(); // Prevent other possible script handling.
            // console.log('[slowargo.js] preventDefault for Ctrl+Z ');
            return;
        }

        // Fast Forward

        // Ctrl+L runs using latest clipspace file without reload/save
        if ((e.ctrlKey || e.metaKey) && e.key === 'l') {
            e.preventDefault();
            e.stopImmediatePropagation();
            if (editorState.cycleInProgress) return;

            const clipspaceFilename = await getLatestClipspaceFilename();
            if (!clipspaceFilename) {
                console.warn("[slowargo.js] Ctrl+L: no clipspace file found");
                return;
            }

            console.log("[slowargo.js] Ctrl+L: using latest clipspace and running:", clipspaceFilename);
            await executeFastForwardCycle(targetNode, clipspaceFilename);
            return;
        } else if (e.key !== 'Enter') {
            return;
        }

        // Enter executes Fast Forward cycle if enabled and mask is not empty
        if (!editorState.fastForwardModeOn) return;
        if (editorState.cycleInProgress) return;

        if (isStrokeCommitting()) {
            e.preventDefault();
            e.stopImmediatePropagation();
            await waitForStrokeCommit();
            if (editorState.cycleInProgress || editorState.isBlurred || !ComfyApp.maskeditor_is_opended()) return;
        }

        if (!isMaskNonEmpty()) {
            getToastStore()?.add?.({
                severity: 'warn',
                summary: 'Fast Forward Blocked',
                detail: 'Mask is empty. Draw something on the mask to continue.',
                life: 3000
            });
            console.log("[slowargo.js] Fast Forward Mode: mask is empty, skipping");
            return;
        }

        e.preventDefault();
        e.stopImmediatePropagation();

        console.log("[slowargo.js] Fast Forward Mode: starting cycle for node", targetNode.id);
        await executeFastForwardCycle(targetNode);
    }

}

// === Fast Forward Mode Initialization ===
export function initFastForwardMode() {
    let initialized = false; // 标志位：是否已初始化当前 editor
    let dialogClickHandler = null;
    let currentDialog = null;
    let toolPanelHandler = null;

    // Note: Keyboard events are bound/unbound dynamically in onEditorReady and cleanup

    // Two-phase observer for detecting mask editor opening
    // Phase 1: Monitor body direct children for dialog portal appearance/removal (cheap)
    // Phase 2: Once dialog found, monitor its subtree for side panel readiness (scoped)
    function onEditorReady(dialog) {
        initialized = true;
        currentDialog = dialog;
        if (!restoreColorAndAddToggle()) {
            return;
        }
        initBrushToolOverlay();
        initCloneToolEvents();
        initSmudgeToolEvents();

        // Bind keyboard events for editor
        window.addEventListener('keydown', onMaskEditorKeydown, true);
        window.addEventListener('keyup', onMaskEditorKeyup, true);
        document.documentElement.addEventListener('focusin', onBlurredFocusEvent);
        document.documentElement.addEventListener('focusout', onBlurredFocusEvent);

        // Add click listener to toggle blur state when clicking on blurred editor
        if (!dialog.dataset.blurListenerAdded) {
            dialogClickHandler = (e) => {
                if (editorState.isBlurred) {
                    const button = e.target.closest('button, input[type="color"], input[type="range"]');
                    if (!button) {
                        e.stopImmediatePropagation();
                        toggleEditorBlur();
                    }
                }
            };
            dialog.addEventListener('click', dialogClickHandler);
            dialog.dataset.blurListenerAdded = 'true';
        }

        // Click on left toolbar deactivates all custom brush tools
        const toolPanel = dialog.querySelector('.maskEditor_toolPanelContainer')?.parentElement;
        if (toolPanel) {
            toolPanelHandler = (e) => {
                deactivateAllCustomTools();
            };
            toolPanel.addEventListener('click', toolPanelHandler);
        }
    }

    function waitForSidePanel(dialog) {
        // Check if already ready (synchronous fast path)
        const refPanel = dialog.querySelector("div.maskEditor_sidePanel input[type=color]");
        if (refPanel && !document.querySelector(".fast-forward-mode-toggle")) {
            onEditorReady(dialog);
            return;
        }

        // No luck. Not ready yet — watch dialog subtree until side panel renders
        const innerObserver = new MutationObserver(() => {
            const refPanel = dialog.querySelector("div.maskEditor_sidePanel input[type=color]");
            if (refPanel && !document.querySelector(".fast-forward-mode-toggle")) {
                innerObserver.disconnect();
                onEditorReady(dialog);
            }
        });
        innerObserver.observe(dialog, {
            childList: true,
            subtree: true
        });
    }

    function onEditorClose() {
        initialized = false;
        console.log("[slowargo.js] Mask editor closed, cleaning up resources");

        restoreEraserAltHoldOverride();

        // Cleanup all brush tools (clone, smudge, overlay, canvas refs)
        cleanupAllBrushTools();

        // Remove keyboard event listeners
        window.removeEventListener('keydown', onMaskEditorKeydown, true);
        window.removeEventListener('keyup', onMaskEditorKeyup, true);
        document.documentElement.removeEventListener('focusin', onBlurredFocusEvent);
        document.documentElement.removeEventListener('focusout', onBlurredFocusEvent);

        // Remove click listener from dialog
        if (currentDialog && dialogClickHandler) {
            currentDialog.removeEventListener('click', dialogClickHandler);
            dialogClickHandler = null;
        }
        // Cleanup tool panel click listener
        if (toolPanelHandler) {
            const toolPanel = currentDialog?.querySelector('.maskEditor_toolPanelContainer')?.parentElement;
            toolPanel?.removeEventListener('click', toolPanelHandler);
            toolPanelHandler = null;
        }

        // Cleanup UI elements
        cleanupFastForwardUI(currentDialog);
        document.body.classList.remove('mask-editor-blur-active');

        // Upstream (v1.37.2 and v1.53.6) keeps the canvases alive through the store after teardown,
        // so clear the backing store manually to avoid a VRAM leak. Harmless when already freed.
        // width/height=0 only, never removeChild (that would break the DOM).
        currentDialog?.querySelectorAll('canvas').forEach(c => {
            try {
                // The Reka GPU preview canvas holds a configured WebGPU context; 2d canvases return null here
                c.getContext('webgpu')?.unconfigure();
                c.width = 0;
                c.height = 0;
            } catch (_) { /* ignore unmounted canvases */ }
        });
        currentDialog = null;
    }

    // Phase 1: Watch body direct children — triggers when dialog portal appears/removes
    // Reka UI teleports overlay+content as siblings, so query .mask-editor-dialog directly
    const observer = new MutationObserver(() => {
        const dialog = document.querySelector(".mask-editor-dialog");

        if (!dialog && initialized) {
            // Editor closed — cleanup resources
            onEditorClose();
        }

        if (dialog && !initialized) {
            // Editor opened — start phase 2 to wait for side panel.
            waitForSidePanel(dialog);
        }
    });

    // Start observing document for changes
    observer.observe(document.body, {
        childList: true,
        subtree: false,
        attributes: false,
        characterData: false
    });
}

// Export for use in slowargo.js
export { performMaskSave, toggleEditorBlur };
