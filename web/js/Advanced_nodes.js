import { app } from "/scripts/app.js";

const EXTENSION_NAME = "AILab.ComfyUI-GNM.AdvancedToggle";

const NODE_CONFIG = {
    "AILab_GNM_Capture": [
        "mode",
        "quality",
        "arms_hands",
        "style",
        "output_mode",
        "unload_model",
    ],
    "AILab_GNM_Render": [
        "style",
        "output_mode",
        "background_color",
    ],
    "AILab_GNM_Remix": [
        "identity_mode",
        "expression_scale",
        "pose_mode",
    ],
    "AILab_GNM_TextureBake": [
        "resolution",
        "frame_mode",
        "unload_model",
    ],
};
const MODE_RULES = {
    "AILab_GNM_Capture": {
        widget: "mode",
        modes: {
            "face": {
                title: "GNM (Face)",
                primary: ["mode", "quality", "style", "output_mode", "unload_model"],
                advanced: [
                    "background_color",
                    "max_width",
                    "max_people",
                    "landmark_model",
                    "gmr_warmstart",
                    "expression_freedom",
                    "temporal_smoothing",
                    "shot_detection",
                    "lost_frames",
                    "cache_mode",
                ],
            },
            "body+face": {
                title: "GNM (Body + Face)",
                primary: ["mode", "quality", "arms_hands", "style", "output_mode", "unload_model"],
                advanced: [
                    "background_color",
                    "body_engine",
                    "neck_cut",
                    "max_width",
                    "fit_steps",
                    "expression_scale",
                    "identity_mode",
                    "prior_seed",
                    "cache_mode",
                ],
            },
        },
    },
};
const INPUT_RULES = {
    "AILab_GNM_Render": {
        watch: ["style", "output_mode"],
        rules: {
            "background_image": (vals) => vals.output_mode !== "mesh_only",
            "uv_texture": (vals) => vals.style === "textured_uv",
            "cutout_mask": (vals) => vals.output_mode === "head_cutout",
        },
    },
    "AILab_GNM_Remix": {
        watch: ["identity_mode"],
        rules: {
            "target_image": (vals) => vals.identity_mode !== "clean_prior",
        },
    },
    "AILab_GNM_DataCache": {
        watch: ["mode"],
        rules: {
            "gnm_data": (vals) => vals.mode !== "load",
        },
    },
};
const TARGET_NODES = Array.from(new Set([...Object.keys(NODE_CONFIG), ...Object.keys(INPUT_RULES)]));

function getNodeClass(node) {
    return node?.comfyClass || node?.type || "";
}

function isPreviewWidget(w) {
    return !!w && (w.name === "$$canvas-image-preview" || w.type === "IMAGE_PREVIEW" || (typeof w.name === "string" && w.name.toLowerCase().includes("preview")));
}

function hideWidget(w) {
    if (!w || w._advHidden) return;
    w._advHidden = true;
    w._origType = w.type;
    w._origComputeSize = w.computeSize;
    w.type = "hidden";
    w.hidden = true;
    w.options = w.options || {};
    w.options.hidden = true;
    w.computeSize = () => [0, -4];
    if (w.element) w.element.style.display = "none";
    if (w.inputEl) w.inputEl.style.display = "none";
}

function showWidget(w) {
    if (!w || !w._advHidden) return;
    w._advHidden = false;
    if (w._origType !== undefined) {
        w.type = w._origType;
    }
    w.hidden = false;
    if (w.options) w.options.hidden = false;
    if (w._origComputeSize) {
        w.computeSize = w._origComputeSize;
    } else {
        try { delete w.computeSize; } catch (_) { }
    }
    if (w.element) w.element.style.display = "";
    if (w.inputEl) w.inputEl.style.display = "";
}

function getControlsHeight(node) {
    const prev = node.widgets?.find(w => isPreviewWidget(w));
    let h = 0;
    if (prev) {
        const origLayout = prev.computeLayoutSize;
        const origComp = prev.computeSize;
        prev.computeLayoutSize = () => ({ minHeight: 0, minWidth: 1 });
        prev.computeSize = () => [0, -4];
        h = node.computeSize()[1];
        if (origLayout) prev.computeLayoutSize = origLayout;
        else delete prev.computeLayoutSize;
        if (origComp) prev.computeSize = origComp;
        else delete prev.computeSize;
    } else {
        h = node.computeSize()[1];
    }
    return h;
}

const ADV_TITLE_SUFFIX = " · Advanced";

function updateNodeTitle(node, show, modeTitle = null) {
    if (!node || typeof node.title !== "string") return;
    const baseTitle = modeTitle || (
        node.title.endsWith(ADV_TITLE_SUFFIX)
            ? node.title.slice(0, -ADV_TITLE_SUFFIX.length)
            : node.title
    );
    node.title = show ? `${baseTitle}${ADV_TITLE_SUFFIX}` : baseTitle;
}

function syncDynamicInputs(node) {
    const cls = getNodeClass(node);
    const ruleSpec = INPUT_RULES[cls];
    if (!ruleSpec || !node.inputs || !node.widgets) return;
    if (!node._inputCatalog) {
        node._inputCatalog = {};
        for (const inp of node.inputs) {
            node._inputCatalog[inp.name] = {
                name: inp.name,
                type: inp.type,
                label: inp.label,
                shape: inp.shape,
                localized_name: inp.localized_name,
            };
        }
    }
    const vals = {};
    for (const wn of ruleSpec.watch) {
        const w = node.widgets.find(x => x.name === wn);
        vals[wn] = w?.value;
    }
    for (const [name, pred] of Object.entries(ruleSpec.rules)) {
        const idx = node.inputs.findIndex(inp => inp.name === name);
        const shouldShow = !!pred(vals);
        if (shouldShow && idx === -1) {
            const def = node._inputCatalog[name];
            if (def) {
                const extra = {};
                if (def.shape !== undefined) extra.shape = def.shape;
                if (def.label !== undefined) extra.label = def.label;
                if (def.localized_name !== undefined) extra.localized_name = def.localized_name;
                node.addInput(def.name, def.type, extra);
            }
        } else if (!shouldShow && idx !== -1) {
            if (node.inputs[idx].link == null) {
                node.removeInput(idx);
            }
        }
    }
}

function applyVisibility(node) {
    if (!node || !node.widgets) return;

    syncDynamicInputs(node);
    const cls = getNodeClass(node);
    const hasAdv = Object.prototype.hasOwnProperty.call(NODE_CONFIG, cls);
    const modeRule = MODE_RULES[cls];
    let primaryNames = NODE_CONFIG[cls] || [];
    let allowedAdvanced = null;
    let modeTitle = null;
    if (modeRule) {
        const mw = node.widgets.find(w => w.name === modeRule.widget);
        const curMode = mw?.value;
        const spec = modeRule.modes[curMode] || Object.values(modeRule.modes)[0];
        if (spec) {
            primaryNames = spec.primary;
            allowedAdvanced = spec.advanced;
            modeTitle = spec.title || null;
        }
    }
    const show = !!node._showAdvanced;
    if (hasAdv) {
        updateNodeTitle(node, show, modeTitle);
    }

    const btn = node.widgets.find(w => w._isAdvBtn);
    if (btn) {
        const btnIdx = node.widgets.indexOf(btn);
        if (btnIdx !== -1) {
            node.widgets.splice(btnIdx, 1);
            const previewIdx = node.widgets.findIndex(w => isPreviewWidget(w));
            if (previewIdx !== -1) {
                node.widgets.splice(previewIdx, 0, btn);
            } else {
                node.widgets.push(btn);
            }
        }
    }

    if (hasAdv) {
        for (const w of node.widgets) {
            if (w._isAdvBtn || isPreviewWidget(w)) continue;
            const isPrimary = primaryNames.includes(w.name);
            const isAdvAllowed = allowedAdvanced ? allowedAdvanced.includes(w.name) : true;
            if (isPrimary || (show && isAdvAllowed)) {
                showWidget(w);
            } else {
                hideWidget(w);
            }
        }
    }

    const prevWidget = node.widgets.find(w => isPreviewWidget(w));
    if (prevWidget) delete prevWidget.computeSize;

    const minWidth = node.computeSize()[0] || 280;
    const currentWidth = (node.size && node.size[0] > 0) ? node.size[0] : 0;
    const targetWidth = Math.max(currentWidth, minWidth);
    const controlsHeight = getControlsHeight(node);

    let previewHeight = 0;
    if (node.imgs && node.imgs.length) {
        const img = node.imgs[node.imageIndex || 0] || node.imgs[0];
        if (img) {
            if (img.naturalWidth && img.naturalHeight) {
                const scale = Math.min(targetWidth / img.naturalWidth, 1);
                previewHeight = Math.round(img.naturalHeight * scale) + 15;
            } else {
                previewHeight = 220;
                if (!img._advHooked) {
                    img._advHooked = true;
                    const origOnload = img.onload;
                    img.onload = function () {
                        if (origOnload) origOnload.apply(this, arguments);
                        applyVisibility(node);
                    };
                }
            }
        }
    }

    if (prevWidget && previewHeight > 0) {
        prevWidget.computeLayoutSize = () => ({
            minHeight: previewHeight,
            prefHeight: previewHeight,
            minWidth: 1
        });
    }

    node.setSize([targetWidth, controlsHeight + previewHeight]);
    node.setDirtyCanvas(true, true);
    app.graph?.setDirtyCanvas(true, true);
}

function setupNode(node) {
    if (node._advToggleInstalled) return;
    const cls = getNodeClass(node);
    if (!TARGET_NODES.includes(cls)) return;

    if (!node.widgets || node.widgets.length === 0) {
        setTimeout(() => setupNode(node), 30);
        return;
    }

    node._advToggleInstalled = true;
    node._showAdvanced = false;
    const hasAdv = Object.prototype.hasOwnProperty.call(NODE_CONFIG, cls);

    if (hasAdv) {
    const btn = node.addWidget("button", "Advanced", null, () => {
        node._showAdvanced = !node._showAdvanced;
        applyVisibility(node);
    });
    btn._isAdvBtn = true;
    btn.serialize = false;
    btn.computeSize = () => [0, 22];

    Object.defineProperty(btn, "width", {
        get() { return undefined; },
        set() {}
    });

    btn.draw = function (ctx, n, widgetWidth, y, widgetHeight) {
        const margin = 15;
        const padY = widgetHeight > 24 ? 2 : 0;
        const x = margin;
        const drawY = y + padY;
        const w = widgetWidth - margin * 2;
        const h = (widgetHeight || 20) - padY * 2;
        const radius = 8;

        const isClicked = !!this.clicked;
        const expanded = !!n?._showAdvanced;
        this.clicked = false;

        ctx.save();
        ctx.beginPath();
        if (ctx.roundRect) {
            ctx.roundRect(x, drawY, w, h, radius);
        } else {
            ctx.moveTo(x + radius, drawY);
            ctx.arcTo(x + w, drawY, x + w, drawY + h, radius);
            ctx.arcTo(x + w, drawY + h, x, drawY + h, radius);
            ctx.arcTo(x, drawY + h, x, drawY, radius);
            ctx.arcTo(x, drawY, x + w, drawY, radius);
        }
        ctx.closePath();

        ctx.fillStyle = isClicked ? "#282828" : "#181818";
        ctx.fill();

        ctx.strokeStyle = isClicked
            ? "rgba(255, 255, 255, 0.22)"
            : (expanded ? "rgba(255, 255, 255, 0.16)" : "rgba(255, 255, 255, 0.1)");
        ctx.lineWidth = 1;
        ctx.stroke();

        const label = expanded ? "Hide Advanced" : "Advanced";
        const fgColor = isClicked ? "#ffffff" : (expanded ? "#b8bcc2" : "#8e9297");
        const dotColor = isClicked ? "rgba(255, 255, 255, 0.55)" : (expanded ? "rgba(184, 188, 194, 0.45)" : "rgba(142, 146, 151, 0.35)");
        const midY = drawY + h / 2;
        const centerX = x + w / 2;

        ctx.font = "12px sans-serif";
        ctx.fillStyle = fgColor;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, centerX, midY + 0.5);

        const textHalfW = ctx.measureText(label).width / 2;
        const dotStart = textHalfW + 10;
        const dotStep = 6;
        const dotCount = 3;
        const triOffset = dotStart + (dotCount - 1) * dotStep + 10;
        const triHalfW = 2.7;
        const triHalfH = 2.0;
        const dir = expanded ? -1 : 1;

        const drawHollowTriangle = (cx) => {
            ctx.beginPath();
            ctx.moveTo(cx - triHalfW, midY - dir * triHalfH);
            ctx.lineTo(cx + triHalfW, midY - dir * triHalfH);
            ctx.lineTo(cx, midY + dir * triHalfH);
            ctx.closePath();
            ctx.strokeStyle = fgColor;
            ctx.lineWidth = 1.05;
            ctx.lineJoin = "round";
            ctx.stroke();
        };

        const drawDot = (cx) => {
            ctx.beginPath();
            ctx.arc(cx, midY, 1.0, 0, Math.PI * 2);
            ctx.fillStyle = dotColor;
            ctx.fill();
        };

        for (let i = 0; i < dotCount; i++) {
            const offset = dotStart + i * dotStep;
            drawDot(centerX - offset);
            drawDot(centerX + offset);
        }
        drawHollowTriangle(centerX - triOffset);
        drawHollowTriangle(centerX + triOffset);

        ctx.restore();

        if (isClicked) {
            n?.setDirtyCanvas?.(true);
        }
    };
    }

    const origOnDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        const b = this.widgets?.find(w => w._isAdvBtn);
        if (b) {
            const bIdx = this.widgets.indexOf(b);
            if (this.widgets.slice(bIdx + 1).some(w => !isPreviewWidget(w))) {
                applyVisibility(this);
            }
        }
        return origOnDrawForeground ? origOnDrawForeground.apply(this, arguments) : undefined;
    };

    const modeRule = MODE_RULES[cls];
    if (modeRule) {
        const mw = node.widgets.find(w => w.name === modeRule.widget);
        if (mw && !mw._modeHooked) {
            mw._modeHooked = true;
            const origCb = mw.callback;
            mw.callback = function () {
                const res = origCb ? origCb.apply(this, arguments) : undefined;
                applyVisibility(node);
                return res;
            };
        }
    }

    const inputRule = INPUT_RULES[cls];
    if (inputRule) {
        for (const wn of inputRule.watch) {
            const w = node.widgets.find(x => x.name === wn);
            if (w && !w._inputRuleHooked) {
                w._inputRuleHooked = true;
                const origCb = w.callback;
                w.callback = function () {
                    const res = origCb ? origCb.apply(this, arguments) : undefined;
                    applyVisibility(node);
                    return res;
                };
            }
        }
    }

    setTimeout(() => {
        applyVisibility(node);
    }, 30);
}

app.registerExtension({
    name: EXTENSION_NAME,
    async setup() {
        if (app.graph?._nodes) {
            for (const node of app.graph._nodes) {
                if (TARGET_NODES.includes(getNodeClass(node))) {
                    setupNode(node);
                }
            }
        }
    },
    async nodeCreated(node) {
        if (TARGET_NODES.includes(getNodeClass(node))) {
            setTimeout(() => setupNode(node), 20);
        }
    },
    async loadedGraphNode(node) {
        if (TARGET_NODES.includes(getNodeClass(node))) {
            setTimeout(() => setupNode(node), 20);
        }
    }
});
