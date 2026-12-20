import { app } from "../../scripts/app.js";

// ED-owned LoRA Random Selector UI.
//
// Backend declares: apply_normalizer, use_normalizer_excludes, remove_unselected_loras,
// lora_count, rounding, random_seed and a wildcard optional section that accepts the dynamic range inputs.  For every
// slot 1..lora_count the frontend adds two real number widgets:
//   model_N_s   label "ModelNS"  (default 0.20, range -10..10, step 0.01)
//   model_N_e   label "ModelNE"  (default 1.00, range -10..10, step 0.01)
// They serialize with the node, are sent in the prompt and are restored after
// configure() from widgets_values / widgets_values_named (tail layout: pairs of
// s/e values after the four base widgets).
const MAX_ROWS = 50;
const DEFAULT_S = 0.2;
const DEFAULT_E = 1.0;
const STRENGTH_MIN = -10;
const STRENGTH_MAX = 10;
const STRENGTH_STEP = 0.01;
const BASE_WIDGET_COUNT = 6; // apply_normalizer, use_normalizer_excludes, remove_unselected_loras, lora_count, rounding, random_seed
const ROW_WIDGET_RE = /^model_(\d+)_([se])$/;
const ROUNDING_OPTIONS = ["整数", "1位小数点", "2位小数点", "3位小数点"];

function isRandomSelector(nodeOrData) {
    return [nodeOrData?.name, nodeOrData?.comfyClass, nodeOrData?.type, nodeOrData?.title,
        nodeOrData?.properties?.["Node name for S&R"]]
        .some(value => String(value || "").includes("LoRA Random Selector"));
}

function widget(node, name) {
    return (node.widgets || []).find(item => item.name === name);
}

function countValue(value, fallback) {
    const candidate = value && typeof value === "object" ? value.value : value;
    const parsed = Number(candidate);
    if (!Number.isFinite(parsed)) return Number(fallback) || 0;
    return Math.max(0, Math.min(MAX_ROWS, Math.trunc(parsed)));
}

function normalizeEndpoint(value, fallback) {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return Number(fallback);
    return Math.max(STRENGTH_MIN, Math.min(STRENGTH_MAX, parsed));
}

function rowParts(node, index) {
    return {
        s: widget(node, `model_${index}_s`),
        e: widget(node, `model_${index}_e`),
    };
}

function rowIndexes(node) {
    const indexes = new Set();
    for (const item of node.widgets || []) {
        const match = ROW_WIDGET_RE.exec(item.name || "");
        if (match) indexes.add(Number(match[1]));
    }
    return [...indexes].sort((a, b) => a - b);
}

// Vanilla LiteGraph in some ComfyUI builds has no stable removeWidget method on
// every node class; prefer the node API and fall back to a deterministic splice.
function removeWidgetSafe(node, item) {
    if (!item || !Array.isArray(node.widgets)) return;
    const index = node.widgets.indexOf(item);
    if (index < 0) return;
    if (typeof node.removeWidget === "function") {
        try {
            node.removeWidget(item);
            if (!node.widgets.includes(item)) return;
        } catch (error) {
            console.debug("[ED-UI] Random Selector removeWidget fallback", error);
        }
    }
    node.widgets.splice(index, 1);
    item.onRemove?.();
}

function addRangeWidget(node, index, side) {
    const isStart = side === "s";
    const name = `model_${index}_${side}`;
    const label = `Model${index}${side.toUpperCase()}`;
    const item = node.addWidget(
        "number", name, isStart ? DEFAULT_S : DEFAULT_E, () => {},
        {
            min: STRENGTH_MIN,
            max: STRENGTH_MAX,
            step: STRENGTH_STEP,
            precision: 2,
            serialize: true,
        },
    );
    if (!item) return null;
    item.label = label;
    item.serialize = true;
    item.options = item.options || {};
    item.options.min = STRENGTH_MIN;
    item.options.max = STRENGTH_MAX;
    item.options.step = STRENGTH_STEP;
    item.options.precision = 2;
    item.options.serialize = true;
    console.debug("[ED-UI] Random Selector range widget created", {
        node: node.id, index, side, label,
    });
    return item;
}

function removeRow(node, index) {
    const parts = rowParts(node, index);
    // Remove end first so the start index remains valid in simple arrays.
    removeWidgetSafe(node, parts.e);
    removeWidgetSafe(node, parts.s);
}

function refreshLabels(node) {
    for (const index of rowIndexes(node)) {
        const parts = rowParts(node, index);
        if (parts.s && parts.s.label !== `Model${index}S`) parts.s.label = `Model${index}S`;
        if (parts.e && parts.e.label !== `Model${index}E`) parts.e.label = `Model${index}E`;
    }
}

function resizeNode(node) {
    try {
        const width = Math.max(280, Number(node.size?.[0]) || 280);
        const height = node.computeSize?.()?.[1];
        if (Number.isFinite(height)) node.setSize?.([width, height]);
    } catch (error) {
        console.debug("[ED-UI] Random Selector resize skipped", error);
    }
}

function ensureRows(node, requested) {
    const count = countValue(requested, 0);
    const existing = new Set(rowIndexes(node));
    const maxExisting = existing.size ? Math.max(...existing) : 0;
    for (let index = maxExisting; index > count; index--) {
        if (existing.has(index)) removeRow(node, index);
    }
    for (let index = 1; index <= count; index++) {
        const parts = rowParts(node, index);
        if (!parts.s) addRangeWidget(node, index, "s");
        if (!parts.e) addRangeWidget(node, index, "e");
    }
    refreshLabels(node);
    resizeNode(node);
    node.setDirtyCanvas?.(true, true);
    return count;
}

function syncRows(node, requested) {
    const count = ensureRows(node, requested);
    const countWidget = widget(node, "lora_count");
    if (countWidget && Number(countWidget.value) !== count) countWidget.value = count;
    return count;
}

function parseBoolean(value) {
    if (typeof value === "string") {
        const lower = value.trim().toLowerCase();
        if (lower === "false" || lower === "0" || lower === "off") return false;
        if (lower === "true" || lower === "1" || lower === "on") return true;
    }
    return Boolean(value);
}

function applyBaseValue(node, name, value) {
    const target = widget(node, name);
    if (!target || value === undefined || value === null) return;
    if (name === "apply_normalizer" || name === "use_normalizer_excludes" || name === "remove_unselected_loras") {
        target.value = parseBoolean(value);
    } else if (name === "lora_count") {
        const parsed = countValue(value, target.value ?? 1);
        target.value = parsed;
    } else if (name === "rounding") {
        const text = String(value);
        if (ROUNDING_OPTIONS.includes(text)) target.value = text;
    } else if (name === "random_seed") {
        const parsed = Number(value);
        if (Number.isFinite(parsed) && parsed >= 0) target.value = Math.trunc(parsed);
    }
}

function restoreSavedRows(node) {
    if (node.__edRandRowsRestored) return;
    const saved = node.__edRandSavedValues;
    const named = node.__edRandSavedNamed;
    if (!Array.isArray(saved) && (!named || typeof named !== "object")) return;

    const baseNames = [
        "apply_normalizer", "use_normalizer_excludes", "remove_unselected_loras",
        "lora_count", "rounding", "random_seed",
    ];
    let tailOffset = BASE_WIDGET_COUNT;
    if (Array.isArray(saved)) {
        // Current 6-base layout:
        //   [apply_normalizer(bool), use_normalizer_excludes(bool),
        //    remove_unselected_loras(bool), lora_count(number), rounding(str),
        //    random_seed(number), model_1_s, model_1_e, ...]
        // Legacy 5-base layout: [use_norm(bool), remove(bool), lora_count(number),
        //   rounding, random_seed, model_1_s, ...]
        // Legacy 4-base layout: [use_norm(bool), lora_count(number), rounding,
        //   random_seed, model_1_s, ...]
        const isNew6Layout = typeof saved[0] === "boolean"
            && typeof saved[1] === "boolean"
            && typeof saved[2] === "boolean"
            && Number.isFinite(Number(saved[3]));
        const isLegacy5Layout = typeof saved[0] === "boolean"
            && typeof saved[1] === "boolean"
            && Number.isFinite(Number(saved[2]));
        if (isNew6Layout) {
            for (let index = 0; index < baseNames.length; index++) {
                if (saved[index] !== undefined) applyBaseValue(node, baseNames[index], saved[index]);
            }
        } else if (isLegacy5Layout) {
            const legacy5 = ["use_normalizer_excludes", "remove_unselected_loras",
                "lora_count", "rounding", "random_seed"];
            tailOffset = 5;
            // configure() may have shifted old values into the new leading
            // apply_normalizer slot; reset it and map the legacy sequence.
            applyBaseValue(node, "apply_normalizer", false);
            for (let index = 0; index < legacy5.length; index++) {
                if (saved[index] !== undefined) applyBaseValue(node, legacy5[index], saved[index]);
            }
        } else {
            const legacy4 = ["use_normalizer_excludes", "lora_count", "rounding", "random_seed"];
            tailOffset = 4;
            applyBaseValue(node, "apply_normalizer", false);
            applyBaseValue(node, "remove_unselected_loras", false);
            for (let index = 0; index < legacy4.length; index++) {
                if (saved[index] !== undefined) applyBaseValue(node, legacy4[index], saved[index]);
            }
        }
    }
    if (named && typeof named === "object") {
        for (const name of baseNames) {
            if (named[name] !== undefined) applyBaseValue(node, name, named[name]);
        }
    }

    const count = countValue(widget(node, "lora_count")?.value ?? 1, 1);
    const countWidget = widget(node, "lora_count");
    if (countWidget) countWidget.value = count;
    ensureRows(node, count);

    let restoredAny = false;
    if (named && typeof named === "object") {
        for (let index = 1; index <= count; index++) {
            const parts = rowParts(node, index);
            const savedStart = named[`model_${index}_s`];
            const savedEnd = named[`model_${index}_e`];
            if (parts.s && savedStart !== undefined) {
                parts.s.value = normalizeEndpoint(savedStart, parts.s.value ?? DEFAULT_S);
                restoredAny = true;
            }
            if (parts.e && savedEnd !== undefined) {
                parts.e.value = normalizeEndpoint(savedEnd, parts.e.value ?? DEFAULT_E);
                restoredAny = true;
            }
        }
    }
    if (!restoredAny && Array.isArray(saved) && saved.length > tailOffset) {
        // Tail layout: model_1_s, model_1_e, model_2_s, model_2_e, ...
        const tail = saved.slice(tailOffset);
        const pairs = Math.floor(tail.length / 2);
        for (let index = 1; index <= Math.min(count, pairs); index++) {
            const parts = rowParts(node, index);
            const startValue = tail[(index - 1) * 2];
            const endValue = tail[(index - 1) * 2 + 1];
            if (parts.s && startValue !== undefined) {
                parts.s.value = normalizeEndpoint(startValue, parts.s.value ?? DEFAULT_S);
                restoredAny = true;
            }
            if (parts.e && endValue !== undefined) {
                parts.e.value = normalizeEndpoint(endValue, parts.e.value ?? DEFAULT_E);
                restoredAny = true;
            }
        }
    }
    refreshLabels(node);
    resizeNode(node);
    node.__edRandRowsRestored = true;
    console.debug("[ED-UI] Random Selector rows restored", {
        node: node.id, count, rows: rowIndexes(node), restoredAny,
    });
    node.setDirtyCanvas?.(true, true);
}

// Conditionally highlight the apply_normalizer toggle bar (yellow when true),
// matching XY Input: LoRA Sweep / LoRA Plot.  Geometry mirrors the frontend's
// native BooleanWidget (BaseWidget.margin = 15, pill width - 30, toggle circle
// at width - 30, value right-aligned at width - 40, label at margin * 2) so the
// bar lines up with every other parameter bar on the node.
const APPLY_NORMALIZER_ACTIVE_BG = "#F2C94C";
const APPLY_NORMALIZER_ACTIVE_BORDER = "#FFE79A";
const APPLY_NORMALIZER_ACTIVE_TEXT = "#1F1F1F";
const WIDGET_MARGIN = 15;

function fitText(ctx, text, maxWidth) {
    const value = String(text ?? "");
    if (maxWidth <= 0) return "";
    if (ctx.measureText(value).width <= maxWidth) return value;
    let cut = value;
    while (cut.length > 1 && ctx.measureText(cut + "…").width > maxWidth) {
        cut = cut.slice(0, -1);
    }
    return cut + "…";
}

function drawApplyNormalizerToggle(ctx, node, width, y, height, item, active) {
    const h = height || LiteGraph.NODE_WIDGET_HEIGHT;
    const margin = WIDGET_MARGIN;
    const frameWidth = Number(width) || Number(node?.size?.[0]) || 280;
    const boxWidth = Math.max(40, frameWidth - margin * 2);
    const baseline = y + h * 0.7;
    const circleX = frameWidth - margin * 2;
    const cy = y + h * 0.5;
    ctx.save();
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(margin, y, boxWidth, h, [h * 0.5]);
    ctx.fillStyle = active ? APPLY_NORMALIZER_ACTIVE_BG : LiteGraph.WIDGET_BGCOLOR;
    ctx.fill();
    ctx.strokeStyle = active ? APPLY_NORMALIZER_ACTIVE_BORDER : LiteGraph.WIDGET_OUTLINE_COLOR;
    ctx.stroke();
    // Keep the renderer's native widget font (inner_text_font) instead of
    // overriding it, so the label/value match the other parameter bars.
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = active ? APPLY_NORMALIZER_ACTIVE_TEXT : "#333333";
    ctx.beginPath();
    ctx.arc(circleX, cy, h * 0.36, 0, Math.PI * 2);
    ctx.fill();
    if (active) {
        ctx.strokeStyle = APPLY_NORMALIZER_ACTIVE_BORDER;
        ctx.lineWidth = 1.5;
        ctx.stroke();
    }
    const label = String(item.label || item.name || "apply_normalizer");
    const valueText = item.value ? "true" : "false";
    const left = margin * 2;
    const valueRight = frameWidth - 40;
    const labelWidth = Math.max(0, valueRight - left - ctx.measureText(valueText).width - 8);
    if (labelWidth > 4) {
        ctx.textAlign = "left";
        ctx.fillStyle = active ? "rgba(31, 31, 31, 0.78)" : LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
        ctx.fillText(fitText(ctx, label, labelWidth), left, baseline);
    }
    ctx.textAlign = "right";
    ctx.fillStyle = active ? APPLY_NORMALIZER_ACTIVE_TEXT : LiteGraph.WIDGET_TEXT_COLOR;
    ctx.fillText(valueText, valueRight, baseline);
    ctx.restore();
}

function installApplyNormalizerHighlight(node) {
    const target = widget(node, "apply_normalizer");
    if (!target || target.__edApplyNormalizerHighlight) return;
    try {
        target.draw = function (ctx, nodeArg, width, y, height) {
            const active = Boolean(this ? this.value : target.value);
            drawApplyNormalizerToggle(ctx, nodeArg, width, y, height, this || target, active);
        };
        target.__edApplyNormalizerHighlight = true;
    } catch (error) {
        console.warn("[ED-UI] apply_normalizer highlight draw unavailable", error);
    }
}

function initialize(node) {
    if (!isRandomSelector(node) || node.__edRandInitialized) return;
    node.__edRandInitialized = true;
    node.serialize_widgets = true;

    const countWidget = widget(node, "lora_count");
    if (countWidget) {
        const originalCallback = countWidget.callback;
        countWidget.callback = function (value) {
            originalCallback?.apply(this, arguments);
            if (node.__edRandSyncing) return;
            syncRows(node, countValue(value, countWidget.value));
            console.debug("[ED-UI] Random Selector count changed", {
                node: node.id, count: countValue(value, countWidget.value),
            });
        };
    }

    const originalOnWidgetChanged = node.onWidgetChanged;
    node.onWidgetChanged = function (name, value, changedWidget) {
        const result = originalOnWidgetChanged?.apply(this, arguments);
        const widgetName = typeof name === "string" ? name : name?.name ?? changedWidget?.name;
        if (this.__edRandSyncing) return result;
        if (widgetName === "lora_count") {
            this.__edRandSyncing = true;
            try {
                const current = countValue(
                    typeof name === "object" ? name.value : value,
                    widget(this, "lora_count")?.value,
                );
                syncRows(this, current);
            } finally {
                this.__edRandSyncing = false;
            }
        } else if (typeof widgetName === "string" && ROW_WIDGET_RE.test(widgetName)) {
            this.setDirtyCanvas?.(true, true);
        }
        return result;
    };

    // Some ComfyUI frontend paths change widget values without dispatching the
    // legacy callback or node hook. Reconcile once per draw so stale rows can
    // never survive a reload or a count edit.
    const originalDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (!this.__edRandSyncing) {
            const count = countValue(widget(this, "lora_count")?.value, 0);
            const indexes = rowIndexes(this);
            const actual = indexes.length ? Math.max(...indexes) : 0;
            const complete = Array.from({ length: count }, (_, idx) => idx + 1)
                .every(index => rowParts(this, index).s && rowParts(this, index).e);
            if (!complete || actual !== count) {
                this.__edRandSyncing = true;
                try { ensureRows(this, count); } finally { this.__edRandSyncing = false; }
            }
        }
        return originalDrawForeground?.apply(this, arguments);
    };

    ensureRows(node, countValue(countWidget?.value, 1));
    refreshLabels(node);
    installApplyNormalizerHighlight(node);
}

app.registerExtension({
    name: "ED.LoRARandomSelector",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!isRandomSelector(nodeData) || nodeType.prototype.__edRandPatched) return;
        nodeType.prototype.__edRandPatched = true;
        const originalConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            this.__edRandSavedValues = info?.widgets_values;
            this.__edRandSavedNamed = info?.widgets_values_named;
            return originalConfigure?.apply(this, arguments);
        };
    },
    nodeCreated(node) { initialize(node); },
    async afterConfigureGraph() {
        for (const node of app.graph?._nodes || []) {
            initialize(node);
            if (isRandomSelector(node)) {
                restoreSavedRows(node);
                refreshLabels(node);
                installApplyNormalizerHighlight(node);
            }
        }
    },
});

// Safety reconciliation for graphs restored through unusual frontend paths.
setInterval(() => {
    for (const node of app.graph?._nodes || []) {
        if (!isRandomSelector(node)) continue;
        const count = countValue(widget(node, "lora_count")?.value, 0);
        const indexes = rowIndexes(node);
        const actual = indexes.length ? Math.max(...indexes) : 0;
        const complete = Array.from({ length: count }, (_, idx) => idx + 1)
            .every(index => rowParts(node, index).s && rowParts(node, index).e);
        if (!complete || actual !== count) {
            node.__edRandSyncing = true;
            try { ensureRows(node, count); } finally { node.__edRandSyncing = false; }
        }
        refreshLabels(node);
    }
}, 1000);
