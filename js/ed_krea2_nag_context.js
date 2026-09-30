import { app } from "../../scripts/app.js";

const NODE_NAME = "Krea2NormalizedAttentionGuidance 💬ED";
const ORDER_VERSION = "ed-krea2-nag-context-first-v1";

function graphLink(graph, linkId) {
    if (linkId == null || !graph?.links) return null;
    return typeof graph.links.get === "function"
        ? graph.links.get(linkId)
        : graph.links[linkId];
}

function moveFirst(items, name) {
    if (!Array.isArray(items)) return false;
    const index = items.findIndex((item) => item?.name === name);
    if (index <= 0) return index === 0;
    const [item] = items.splice(index, 1);
    items.unshift(item);
    return true;
}

function moveToIndex(items, name, targetIndex) {
    if (!Array.isArray(items)) return false;
    const index = items.findIndex((item) => item?.name === name);
    if (index < 0) return false;
    const target = Math.max(0, Math.min(targetIndex, items.length - 1));
    if (index === target) return true;
    const [item] = items.splice(index, 1);
    items.splice(target, 0, item);
    return true;
}

function repairInputLinks(node) {
    for (let index = 0; index < (node.inputs || []).length; index += 1) {
        const input = node.inputs[index];
        if (!input) continue;
        input.slot_index = index;
        const link = graphLink(node.graph, input.link);
        if (link) link.target_slot = index;
    }
}

function repairOutputLinks(node) {
    for (let index = 0; index < (node.outputs || []).length; index += 1) {
        const output = node.outputs[index];
        if (!output) continue;
        output.slot_index = index;
        for (const linkId of output.links || []) {
            const link = graphLink(node.graph, linkId);
            if (link) link.origin_slot = index;
        }
    }
}

function reorder(node, reason) {
    if (!node || node.comfyClass !== NODE_NAME) return;
    const inputContextChanged = moveToIndex(node.inputs, "context", 0);
    const inputModelChanged = moveToIndex(node.inputs, "model", 1);
    const inputChanged = inputContextChanged || inputModelChanged;
    const outputChanged = moveFirst(node.outputs, "CONTEXT");
    // Always repair link records after graph configuration. ComfyUI may attach
    // links after nodeCreated(), especially when loading a legacy workflow.
    repairInputLinks(node);
    repairOutputLinks(node);
    if (inputChanged || outputChanged || node.__edKrea2NagSocketOrder !== ORDER_VERSION) {
        node.__edKrea2NagSocketOrder = ORDER_VERSION;
    }
    if (typeof node.computeSize === "function" && typeof node.setSize === "function") {
        node.setSize(node.computeSize());
    }
    node.setDirtyCanvas?.(true, true);
    console.debug("[ED-UI] Krea2 NAG CONTEXT-first socket order", {
        node: node.id,
        reason,
        inputs: (node.inputs || []).map((input) => input?.name),
        outputs: (node.outputs || []).map((output) => output?.name),
    });
}

app.registerExtension({
    name: "ED.Krea2NAG.ContextFirstSockets",
    nodeCreated(node) {
        reorder(node, "nodeCreated");
    },
    async afterConfigureGraph() {
        for (const node of app.graph?._nodes || []) {
            reorder(node, "afterConfigureGraph");
        }
    },
});
