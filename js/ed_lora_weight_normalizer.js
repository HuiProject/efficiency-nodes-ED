import { app } from "../../scripts/app.js";

// ED-owned LoRA Weight Normalizer UI.
//
// The backend node declares `mode`, `min_strength_map`, `target_weight`,
// `rounding_normalize`, `rounding_exclude` and `exclude_count`.  Every exclude
// row below is a group of real node-owned LiteGraph widgets:
//   exclude_lora_N          combined toggle + name + strength bar (ed_norm_lora_row)
//   exclude_lora_N_toggle   hidden boolean toggle (serialized, like Sweep)
//   exclude_lora_N_strength hidden number multiplier (default 1.0, serialized;
//                           multiplies the stack's model strength when applied,
//                           e.g. stack 0.8 x 0.5 -> final 0.4)
// created on demand, serialized with the node, and sourced from the stack of
// the connected Power Lora Loader (same origin walk as the ED LoRA Sweep/Plot
// rows), never from the global LoRA directory.
//
// `exclude_count` is authoritative (like the Sweep nodes' `lora_count`): the
// +/- buttons and the number widget both drive ensureRows(), which adds or
// removes the real widgets and resizes the node so no ghost row survives a
// redraw or reload.
const MAX_ROWS = 50;
const DEFAULT_STRENGTH = 1.0;
const STRENGTH_MIN = 0.0;
const STRENGTH_MAX = 10.0;
const STRENGTH_STEP = 0.05;
const NUMBER_WIDTH = 70;
const NUMBER_ARROW = 16;
const ROW_RE = /^exclude_lora_(\d+)$/;
const BUTTON_LABELS = [
    ["ed_norm_add_exclude", "＋ 排除 LoRA"],
    ["ed_norm_remove_exclude", "－ 排除 LoRA"],
];
const BUTTON_LABEL_TEXT = Object.fromEntries(BUTTON_LABELS);

function isNormalizer(nodeOrData) {
    return [nodeOrData?.name, nodeOrData?.comfyClass, nodeOrData?.type, nodeOrData?.title]
        .some(value => String(value || "").includes("LoRA Weight Normalizer"));
}

function widget(node, name) {
    return (node.widgets || []).find(item => item.name === name);
}

function countValue(value, fallback) {
    const candidate = value && typeof value === "object" ? value.value : value;
    const parsed = Number(candidate);
    return Number.isFinite(parsed) ? parsed : Number(fallback) || 0;
}

// Hide the backing boolean toggle while keeping it serialized, matching the
// XY Input: LoRA Sweep ED row layout (one pill-shaped switch inside the bar).
function hideWidget(item) {
    if (!item) return;
    if (!item.__edNormHidden) {
        item.__edNormOriginalType = item.type;
        item.__edNormOriginalComputeSize = item.computeSize;
    }
    item.__edNormHidden = true;
    item.type = "tschide";
    item.computeSize = () => [0, -4];
    item.hidden = true;
    item.options = item.options || {};
    item.options.hidden = true;
}

// Walk the connected Power Loader rows (optionally through Context Big) exactly
// like ed_lora_sweep_dynamic.js so the exclude candidates always mirror the
// stack the pipe was built from.
function loraNamesFromOrigin(origin, seen = new Set()) {
    if (!origin || seen.has(origin.id)) return [];
    seen.add(origin.id);

    const names = [];
    for (const item of origin.widgets || []) {
        const value = item.value;
        if (value && typeof value === "object" && typeof value.lora === "string" &&
            value.lora && !names.includes(value.lora)) {
            names.push(value.lora);
        }
    }
    if (names.length) return names;

    for (const inputName of ["lora_pipe", "base_ctx"]) {
        const input = (origin.inputs || []).find(item => item.name === inputName);
        const link = input?.link != null ? app.graph?.links?.[input.link] : null;
        const upstream = link ? app.graph?.getNodeById(link.origin_id) : null;
        for (const name of loraNamesFromOrigin(upstream, seen)) {
            if (!names.includes(name)) names.push(name);
        }
    }
    return names;
}

function connectedStackNames(node) {
    const input = (node.inputs || []).find(item => item.name === "lora_pipe");
    const link = input?.link != null ? app.graph?.links?.[input.link] : null;
    const origin = link ? app.graph?.getNodeById(link.origin_id) : null;
    // During graph restore a node can be created before its links are attached;
    // keep saved row values intact until the connection is visible.
    if (!origin) return null;
    return ["None", ...loraNamesFromOrigin(origin)];
}

function refreshChoices(node) {
    const choices = connectedStackNames(node);
    if (!choices) return;
    for (let index = 1; index <= MAX_ROWS; index++) {
        const item = widget(node, `exclude_lora_${index}`);
        if (!item) continue;
        item.options = item.options || {};
        item.options.values = choices;
        if (!choices.includes(item.value)) item.value = "None";
    }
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
            console.debug("[ED-UI] Normalizer removeWidget fallback", error);
        }
    }
    node.widgets.splice(index, 1);
    item.onRemove?.();
}

function clampStrength(value, fallback = DEFAULT_STRENGTH) {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return fallback;
    return Math.max(STRENGTH_MIN, Math.min(STRENGTH_MAX, Math.round(parsed * 100) / 100));
}

function placeRowBeforeButtons(node, ...items) {
    for (const item of items) {
        const at = node.widgets.indexOf(item);
        if (at >= 0) node.widgets.splice(at, 1);
    }
    const buttons = (node.__edNormButtons || []).filter(btn => node.widgets.includes(btn));
    const index = buttons.length
        ? Math.min(...buttons.map(btn => node.widgets.indexOf(btn)))
        : node.widgets.length;
    node.widgets.splice(index, 0, ...items);
}

function rowWidgets(node, index) {
    return {
        name: widget(node, `exclude_lora_${index}`),
        toggle: widget(node, `exclude_lora_${index}_toggle`),
        strength: widget(node, `exclude_lora_${index}_strength`),
    };
}

function rowIndexes(node) {
    const indexes = [];
    for (const item of node.widgets || []) {
        const match = ROW_RE.exec(item.name || "");
        if (match) indexes.push(Number(match[1]));
    }
    return indexes;
}

function fitText(ctx, value, width) {
    let text = String(value || "None");
    if (ctx.measureText(text).width <= width) return text;
    while (text.length > 1 && ctx.measureText(`${text}…`).width > width) text = text.slice(0, -1);
    return `${text}…`;
}

function openChoices(event, choices, callback) {
    new LiteGraph.ContextMenu(choices || ["None"], {
        event,
        scale: Math.max(1, app.canvas?.ds?.scale ?? 1),
        className: "dark",
        callback: value => {
            if (typeof value === "string") callback(value);
        },
    });
}

// One bar = enable toggle pill + LoRA name + strength multiplier pill, matching
// the Power Lora Loader ED row controls. Left/right triangles step by 0.05 and
// the centre value opens a numeric prompt. The backing toggle/strength widgets
// stay hidden and serialized so the row can be switched/weighted without
// deleting it.
function drawTriangle(ctx, x, y, direction) {
    const size = 4;
    ctx.beginPath();
    if (direction < 0) {
        ctx.moveTo(x + size * 0.7, y - size);
        ctx.lineTo(x - size * 0.7, y);
        ctx.lineTo(x + size * 0.7, y + size);
    } else {
        ctx.moveTo(x - size * 0.7, y - size);
        ctx.lineTo(x + size * 0.7, y);
        ctx.lineTo(x - size * 0.7, y + size);
    }
    ctx.closePath();
    ctx.fill();
}

class ExcludeLoraRowWidget {
    constructor(combo, toggle, strength, node, index) {
        this.name = combo.name;
        this.label = "";
        this.value = combo.value ?? "None";
        this.options = combo.options || { values: ["None"] };
        this.node = node;
        this.toggleWidget = toggle;
        this.strengthWidget = strength;
        this.index = index;
        this.type = "ed_norm_lora_row";
        this.serialize = true;
        this.y = 0;
        this.last_y = 0;
    }

    get enabled() { return this.toggleWidget?.value !== false; }
    get strength() { return clampStrength(this.strengthWidget?.value, DEFAULT_STRENGTH); }

    setStrength(value) {
        const next = clampStrength(value, this.strength);
        if (this.strengthWidget) this.strengthWidget.value = next;
        return next;
    }

    computeSize(width) { return [width || 220, LiteGraph.NODE_WIDGET_HEIGHT]; }
    serializeValue() { return this.value; }

    layout(node, height) {
        const h = height || LiteGraph.NODE_WIDGET_HEIGHT;
        const left = 15;
        const liveWidth = Number(node?.size?.[0]);
        const frameWidth = Number.isFinite(liveWidth) && liveWidth > 0 ? liveWidth : 220;
        const innerWidth = Math.max(160, frameWidth - left * 2);
        const numberWidth = NUMBER_WIDTH;
        const gap = 8;
        const barWidth = Math.max(80, innerWidth - numberWidth - gap);
        const numberX = left + innerWidth - numberWidth;
        const toggleWidth = h * 1.45;
        return { h, left, innerWidth, gap, barWidth, numberWidth, numberX, toggleWidth };
    }

    draw(ctx, node, width, y, height) {
        const g = this.layout(node, height);
        const { h, left, barWidth, numberX, toggleWidth } = g;
        const centerY = y + h * 0.5;
        this.y = y;
        this.last_y = y;
        ctx.save();
        // LoRA bar: toggle pill + name.
        ctx.beginPath();
        ctx.roundRect(left, y, barWidth, h, [h * 0.5]);
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.fill();
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        ctx.stroke();
        ctx.fillStyle = this.enabled ? "#89B" : "#777";
        ctx.beginPath();
        ctx.roundRect(left + 5, y + 5, toggleWidth - 10, h - 10, [h * 0.5]);
        ctx.fill();
        ctx.fillStyle = "#DDD";
        ctx.beginPath();
        ctx.arc(left + (this.enabled ? toggleWidth - h * 0.5 : h * 0.5), centerY,
            h * 0.27, 0, Math.PI * 2);
        ctx.fill();
        if (!this.enabled) ctx.globalAlpha = (app.canvas?.editor_alpha ?? 1) * 0.45;
        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const valueWidth = barWidth - toggleWidth - 22;
        ctx.fillText(fitText(ctx, this.value, valueWidth), left + barWidth - 9, centerY);

        // Strength multiplier pill: left/right arrows + 2-decimal value.
        ctx.globalAlpha = this.enabled ? 1 : (app.canvas?.editor_alpha ?? 1) * 0.55;
        ctx.beginPath();
        ctx.roundRect(numberX, y, NUMBER_WIDTH, h, [h * 0.5]);
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.fill();
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        ctx.stroke();
        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
        drawTriangle(ctx, numberX + NUMBER_ARROW * 0.55, centerY, -1);
        drawTriangle(ctx, numberX + NUMBER_WIDTH - NUMBER_ARROW * 0.55, centerY, 1);
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = `${Math.max(10, h * 0.5)}px sans-serif`;
        ctx.fillText(this.strength.toFixed(2), numberX + NUMBER_WIDTH * 0.5, centerY);
        ctx.restore();
    }

    mouse(event, pos, node) {
        if (event.type !== "pointerdown") return false;
        const x = Number(pos?.[0]) || 0;
        const { left, barWidth, numberX } = this.layout(node);
        if (x >= numberX && x <= numberX + NUMBER_WIDTH) {
            if (x <= numberX + NUMBER_ARROW) {
                this.setStrength(this.strength - STRENGTH_STEP);
            } else if (x >= numberX + NUMBER_WIDTH - NUMBER_ARROW) {
                this.setStrength(this.strength + STRENGTH_STEP);
            } else {
                app.canvas?.prompt?.("LoRA strength multiplier", this.strength, value => {
                    if (Number.isFinite(Number(value))) this.setStrength(Number(value));
                    node.setDirtyCanvas(true, true);
                }, event);
            }
            node.setDirtyCanvas(true, true);
            return true;
        }
        if (x >= left && x <= left + barWidth) {
            const toggleLimit = left + LiteGraph.NODE_WIDGET_HEIGHT * 1.45;
            if (x <= toggleLimit) {
                if (this.toggleWidget) this.toggleWidget.value = !this.enabled;
                console.debug("[ED-UI] Normalizer exclude row toggled", {
                    node: node.id, index: this.index, enabled: this.enabled,
                });
            } else {
                openChoices(event, this.options?.values, value => {
                    this.value = value;
                    console.debug("[ED-UI] Normalizer exclude row selected", {
                        node: node.id, index: this.index, lora: value,
                    });
                    node.setDirtyCanvas(true, true);
                });
            }
            node.setDirtyCanvas(true, true);
            return true;
        }
        return false;
    }
}

function addRow(node, index, value = "None", toggleValue = true,
                strengthValue = DEFAULT_STRENGTH) {
    const choices = connectedStackNames(node) || ["None"];
    const combo = node.addWidget("combo", `exclude_lora_${index}`, value ?? "None", () => {}, {
        values: choices, serialize: true,
    });
    if (!combo) return null;
    combo.label = "";
    const toggle = node.addWidget("toggle", `exclude_lora_${index}_toggle`,
        toggleValue !== false, () => {}, { serialize: true });
    if (toggle) toggle.serialize = true;
    const strength = node.addWidget("number", `exclude_lora_${index}_strength`,
        clampStrength(strengthValue, DEFAULT_STRENGTH), () => {}, {
        min: STRENGTH_MIN, max: STRENGTH_MAX, step: STRENGTH_STEP, precision: 2,
        serialize: true,
    });
    if (strength) strength.serialize = true;

    const row = new ExcludeLoraRowWidget(combo, toggle, strength, node, index);
    const at = node.widgets.indexOf(combo);
    if (at >= 0) node.widgets[at] = row;
    hideWidget(toggle);
    hideWidget(strength);
    placeRowBeforeButtons(node, row, toggle, strength);
    console.debug("[ED-UI] Normalizer exclude row created", {
        node: node.id, index, lora: row.value, toggle: row.enabled, strength: row.strength,
    });
    return row;
}

function removeRow(node, index) {
    const parts = rowWidgets(node, index);
    removeWidgetSafe(node, parts.name);
    removeWidgetSafe(node, parts.toggle);
    removeWidgetSafe(node, parts.strength);
}

function ensureRows(node, requested) {
    const count = Math.max(0, Math.min(MAX_ROWS, Number(requested) || 0));
    const indexes = rowIndexes(node);
    const current = indexes.length ? Math.max(...indexes) : 0;
    for (let index = current + 1; index <= count; index++) addRow(node, index);
    for (let index = current; index > count; index--) removeRow(node, index);
    node.setSize?.([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas?.(true, true);
    return count;
}

function syncRows(node, requested) {
    const count = ensureRows(node, requested);
    refreshChoices(node);
    const countWidget = widget(node, "exclude_count");
    if (countWidget && Number(countWidget.value) !== count) countWidget.value = count;
    return count;
}

function changeCount(node, delta) {
    const countWidget = widget(node, "exclude_count");
    const current = Math.max(0, Math.min(MAX_ROWS, countValue(countWidget?.value, 0)));
    const next = Math.max(0, Math.min(MAX_ROWS, current + delta));
    if (next === current) return;
    node.__edNormSyncing = true;
    try {
        if (countWidget) countWidget.value = next;
        syncRows(node, next);
        console.debug("[ED-UI] Normalizer count changed", { node: node.id, count: next });
    } finally {
        node.__edNormSyncing = false;
    }
}

function addButton(node, name, label, callback) {
    // The second addWidget argument is the widget's internal key (prompt /
    // serialization name); `label` is the visible caption. Assigning
    // `button.name` afterwards would reset the label back to the key.
    const button = node.addWidget("button", name, null, callback, { label, serialize: false });
    if (button) {
        button.label = label;
        button.serialize = false;
        button.options = button.options || {};
        button.options.serialize = false;
    }
    return button;
}

// During nodeCreated the frontend widget store is not registered yet, so the
// `label` setter is a silent no-op there. Re-apply captions once the store is
// live (afterConfigureGraph / periodic refresh).
function applyButtonLabels(node) {
    for (const [name, label] of BUTTON_LABELS) {
        const button = widget(node, name);
        if (button && button.label !== label) button.label = label;
    }
}

const ROUNDING_OPTIONS = ["关闭", "保留1位小数点", "保留2位小数点"];
// Old single-rounding five options -> [rounding_normalize, rounding_exclude].
const LEGACY_ROUNDING_SPLIT = {
    "关闭": ["关闭", "关闭"],
    "保留1位小数点": ["保留1位小数点", "关闭"],
    "保留2位小数点": ["保留2位小数点", "关闭"],
    "保留1位小数点（含排除）": ["保留1位小数点", "保留1位小数点"],
    "保留2位小数点（含排除）": ["保留2位小数点", "保留2位小数点"],
};

function splitLegacyRounding(value) {
    if (typeof value !== "string") return null;
    const key = value.trim().replace(/\(/g, "（").replace(/\)/g, "）");
    return LEGACY_ROUNDING_SPLIT[key] || null;
}

function setRoundingWidget(node, name, value, fallback = "关闭") {
    const target = widget(node, name);
    if (!target) return;
    target.value = ROUNDING_OPTIONS.includes(value) ? value : fallback;
}

function setMinStrengthMapWidget(node, value) {
    const target = widget(node, "min_strength_map");
    if (!target) return;
    const parsed = Number(value);
    target.value = Number.isFinite(parsed) ? Math.max(0, Math.min(10, parsed)) : 0;
}

// Conditional highlight for native numeric parameter bars: min_strength_map
// keeps the default widget colors at 0 and turns yellow when non-zero.  The
// native widget object (serialization, click/drag/prompt handlers) is kept;
// only its canvas draw is replaced so the bar recolors immediately.
const PARAM_ACTIVE_BG = "#F2C94C";
const PARAM_ACTIVE_BORDER = "#FFE79A";
const PARAM_ACTIVE_TEXT = "#1F1F1F";
const PARAM_ACTIVE_LABEL = "rgba(31, 31, 31, 0.72)";

function drawParameterBar(ctx, node, width, y, height, item, active) {
    const h = height || LiteGraph.NODE_WIDGET_HEIGHT;
    const margin = 10;
    const frameWidth = Number(width) || Number(node?.size?.[0]) || 280;
    const boxWidth = Math.max(40, frameWidth - margin * 2);
    const cy = y + h * 0.5;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(margin, y, boxWidth, h, [h * 0.5]);
    ctx.fillStyle = active ? PARAM_ACTIVE_BG : LiteGraph.WIDGET_BGCOLOR;
    ctx.fill();
    ctx.strokeStyle = active ? PARAM_ACTIVE_BORDER : LiteGraph.WIDGET_OUTLINE_COLOR;
    ctx.stroke();
    ctx.font = `${Math.max(10, Math.round(h * 0.55))}px sans-serif`;
    ctx.textBaseline = "middle";
    ctx.fillStyle = active ? PARAM_ACTIVE_TEXT : LiteGraph.WIDGET_TEXT_COLOR;
    drawTriangle(ctx, margin + 14, cy, -1);
    drawTriangle(ctx, margin + boxWidth - 14, cy, 1);
    const label = String(item.label || item.name || "");
    const numeric = Number(item.value);
    const precision = Number.isInteger(item.options?.precision) ? item.options.precision : 2;
    const valueText = Number.isFinite(numeric) ? numeric.toFixed(precision) : String(item.value ?? "");
    const valueWidth = ctx.measureText(valueText).width;
    const left = margin + 28;
    const right = margin + boxWidth - 28;
    const labelWidth = Math.max(0, right - left - valueWidth - 8);
    if (labelWidth > 4) {
        ctx.fillStyle = active ? PARAM_ACTIVE_LABEL : LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
        ctx.textAlign = "left";
        ctx.fillText(fitText(ctx, label, labelWidth), left, cy);
    }
    ctx.fillStyle = active ? PARAM_ACTIVE_TEXT : LiteGraph.WIDGET_TEXT_COLOR;
    ctx.textAlign = "right";
    ctx.fillText(fitText(ctx, valueText, Math.max(0, right - left)), right, cy);
    ctx.restore();
}

function installParameterHighlights(node) {
    const target = widget(node, "min_strength_map");
    if (!target || target.__edNormMinMapHighlight) return;
    try {
        target.draw = function (ctx, nodeArg, width, y, height) {
            const value = Number(this?.value ?? target.value);
            const active = Number.isFinite(value) && Math.abs(value) > 1e-9;
            drawParameterBar(ctx, nodeArg, width, y, height, this || target, active);
        };
        target.__edNormMinMapHighlight = true;
    } catch (error) {
        console.warn("[ED-UI] min_strength_map highlight draw unavailable", error);
    }
}

function restoreSavedRows(node) {
    if (node.__edNormRowsRestored) return;
    const saved = node.__edNormSavedValues;
    const named = node.__edNormSavedNamed;
    const countWidget = widget(node, "exclude_count");
    let count = Number(countWidget?.value);
    let prefix = 6;
    let tail = [];
    let layout = "min";
    let modeValue;
    let minStrengthMap = 0;
    let targetWeight;
    let roundingNormalize = "关闭";
    let roundingExclude = "关闭";

    // Current format: widgets_values = [mode, min_strength_map, target_weight,
    // rounding_normalize, rounding_exclude, exclude_count,
    // exclude_lora_1, exclude_lora_1_toggle, exclude_lora_1_strength, ...].
    // Older saves are migrated: split rounding without min_strength_map
    // ([mode, target_weight, rounding_normalize, rounding_exclude, ...]),
    // single `rounding` ([mode, target_weight, rounding, exclude_count, ...],
    // including old （含排除） options) and pre-rounding saves
    // ([mode, target_weight, exclude_count, ...]); row tails may still be
    // (name, toggle) pairs or bare names.
    if (Array.isArray(saved)) {
        const isMinLayout = typeof saved[1] === "number" &&
            typeof saved[2] === "number" &&
            typeof saved[3] === "string" && ROUNDING_OPTIONS.includes(saved[3]) &&
            typeof saved[4] === "string" && ROUNDING_OPTIONS.includes(saved[4]);
        const isSplitLayout = typeof saved[2] === "string" && ROUNDING_OPTIONS.includes(saved[2]) &&
            typeof saved[3] === "string" && ROUNDING_OPTIONS.includes(saved[3]);
        const isSingleLayout = typeof saved[2] === "string" &&
            (ROUNDING_OPTIONS.includes(saved[2]) || splitLegacyRounding(saved[2]));
        if (isMinLayout) {
            layout = "min";
            prefix = 6;
        } else if (isSplitLayout) {
            layout = "split";
            prefix = 5;
        } else if (isSingleLayout) {
            layout = "single";
            prefix = 4;
        } else {
            layout = "legacy";
            prefix = 3;
        }
        if (saved[0] !== undefined) modeValue = saved[0];
        if (layout === "min") {
            minStrengthMap = saved[1];
            targetWeight = saved[2];
            roundingNormalize = saved[3];
            roundingExclude = saved[4];
        } else if (layout === "split") {
            targetWeight = saved[1];
            roundingNormalize = saved[2];
            roundingExclude = saved[3];
        } else if (layout === "single") {
            targetWeight = saved[1];
            const pair = splitLegacyRounding(saved[2]) || [saved[2], "关闭"];
            [roundingNormalize, roundingExclude] = pair;
        } else {
            targetWeight = saved[1];
            roundingNormalize = "关闭";
            roundingExclude = "关闭";
        }
        if (Number.isFinite(Number(saved[prefix - 1]))) count = Number(saved[prefix - 1]);
        tail = saved.slice(prefix);
    }
    if (named && typeof named === "object") {
        if (named.mode !== undefined) modeValue = named.mode;
        if (named.min_strength_map !== undefined) minStrengthMap = named.min_strength_map;
        if (named.target_weight !== undefined) targetWeight = named.target_weight;
        if (named.rounding_normalize !== undefined) roundingNormalize = named.rounding_normalize;
        if (named.rounding_exclude !== undefined) roundingExclude = named.rounding_exclude;
        if (named.rounding !== undefined &&
            named.rounding_normalize === undefined && named.rounding_exclude === undefined) {
            const pair = splitLegacyRounding(named.rounding) || [named.rounding, "关闭"];
            [roundingNormalize, roundingExclude] = pair;
        }
        if (named.exclude_count !== undefined) count = Number(named.exclude_count);
    }
    if (modeValue !== undefined && widget(node, "mode")) widget(node, "mode").value = modeValue;
    setMinStrengthMapWidget(node, minStrengthMap);
    if (targetWeight !== undefined && widget(node, "target_weight")) {
        widget(node, "target_weight").value = targetWeight;
    }
    setRoundingWidget(node, "rounding_normalize", roundingNormalize);
    setRoundingWidget(node, "rounding_exclude", roundingExclude);
    if (!Number.isFinite(count)) count = 0;
    count = Math.max(0, Math.min(MAX_ROWS, count));
    if (countWidget) countWidget.value = count;
    ensureRows(node, count);

    const triple = tail.length >= count * 3;
    const paired = !triple && tail.length >= count * 2;
    for (let index = 1; index <= count; index++) {
        const parts = rowWidgets(node, index);
        let value;
        let toggleValue;
        let strengthValue;
        if (named && typeof named === "object") {
            if (named[`exclude_lora_${index}`] !== undefined) value = named[`exclude_lora_${index}`];
            if (named[`exclude_lora_${index}_toggle`] !== undefined) toggleValue = named[`exclude_lora_${index}_toggle`];
            if (named[`exclude_lora_${index}_strength`] !== undefined) strengthValue = named[`exclude_lora_${index}_strength`];
        }
        if (Array.isArray(saved)) {
            if (triple) {
                const base = (index - 1) * 3;
                if (value === undefined) value = tail[base];
                if (toggleValue === undefined) toggleValue = tail[base + 1];
                if (strengthValue === undefined) strengthValue = tail[base + 2];
            } else if (paired) {
                const base = (index - 1) * 2;
                if (value === undefined) value = tail[base];
                if (toggleValue === undefined) toggleValue = tail[base + 1];
            } else if (value === undefined && tail[index - 1] !== undefined) {
                value = tail[index - 1];
            }
        }
        if (parts.name && value !== undefined) parts.name.value = value;
        if (parts.toggle && toggleValue !== undefined) parts.toggle.value = toggleValue !== false;
        if (parts.strength) parts.strength.value = clampStrength(strengthValue, DEFAULT_STRENGTH);
    }
    refreshChoices(node);
    applyButtonLabels(node);
    node.__edNormRowsRestored = true;
}

function initialize(node) {
    if (!isNormalizer(node) || node.__edNormInitialized) return;
    node.__edNormInitialized = true;
    node.serialize_widgets = true;

    node.__edNormButtons = [
        addButton(node, "ed_norm_add_exclude", BUTTON_LABEL_TEXT.ed_norm_add_exclude, () => changeCount(node, 1)),
        addButton(node, "ed_norm_remove_exclude", BUTTON_LABEL_TEXT.ed_norm_remove_exclude, () => changeCount(node, -1)),
    ];

    const countWidget = widget(node, "exclude_count");
    if (countWidget) {
        const originalCallback = countWidget.callback;
        countWidget.callback = function (value) {
            originalCallback?.apply(this, arguments);
            if (node.__edNormSyncing) return;
            syncRows(node, countValue(value, countWidget.value));
            console.debug("[ED-UI] Normalizer count callback", { node: node.id, count: countWidget.value });
        };
    }

    const originalOnWidgetChanged = node.onWidgetChanged;
    node.onWidgetChanged = function (name, value, changedWidget) {
        const result = originalOnWidgetChanged?.apply(this, arguments);
        const widgetName = typeof name === "string" ? name : name?.name ?? changedWidget?.name;
        if (this.__edNormSyncing) return result;
        if (widgetName === "exclude_count") {
            this.__edNormSyncing = true;
            try {
                const current = countValue(
                    typeof name === "object" ? name.value : value,
                    countWidget?.value,
                );
                syncRows(this, current);
            } finally {
                this.__edNormSyncing = false;
            }
        } else if (widgetName === "min_strength_map" ||
                   (typeof widgetName === "string" && widgetName.startsWith("exclude_lora_"))) {
            this.setDirtyCanvas?.(true, true);
        }
        return result;
    };

    // Some frontend edit paths change widget values without the legacy callback
    // or node hook; reconcile once per draw so stale rows can never survive.
    const originalDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (!this.__edNormSyncing) {
            const count = Math.max(0, Math.min(MAX_ROWS, countValue(widget(this, "exclude_count")?.value, 0)));
            const indexes = rowIndexes(this);
            const actual = indexes.length ? Math.max(...indexes) : 0;
            if (actual !== count) {
                this.__edNormSyncing = true;
                try { ensureRows(this, count); refreshChoices(this); } finally { this.__edNormSyncing = false; }
            }
        }
        return originalDrawForeground?.apply(this, arguments);
    };

    const originalConnections = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const result = originalConnections?.apply(this, arguments);
        refreshChoices(this);
        return result;
    };

    ensureRows(node, countValue(countWidget?.value, 0));
    refreshChoices(node);
    applyButtonLabels(node);
    installParameterHighlights(node);
    setTimeout(() => {
        applyButtonLabels(node);
        installParameterHighlights(node);
    }, 0);
}

app.registerExtension({
    name: "ED.LoRAWeightNormalizer",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!isNormalizer(nodeData) || nodeType.prototype.__edNormPatched) return;
        nodeType.prototype.__edNormPatched = true;
        const originalConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            this.__edNormSavedValues = info?.widgets_values;
            this.__edNormSavedNamed = info?.widgets_values_named;
            return originalConfigure?.apply(this, arguments);
        };
    },
    nodeCreated(node) { initialize(node); },
    async afterConfigureGraph() {
        for (const node of app.graph?._nodes || []) {
            initialize(node);
            if (isNormalizer(node)) {
                restoreSavedRows(node);
                applyButtonLabels(node);
            }
        }
    },
});

// Power Loader rows are editable after the graph is connected; refresh only
// existing row options (no widgets or page-level menus are created here).
setInterval(() => {
    for (const node of app.graph?._nodes || []) {
        if (!isNormalizer(node)) continue;
        refreshChoices(node);
        applyButtonLabels(node);
        installParameterHighlights(node);
    }
}, 1000);
