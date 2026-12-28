import { app } from "/scripts/app.js";

const COLOR_THEMES = {
    primary: { nodeColor: "#222e40", nodeBgColor: "#364254", width: 340 },
    utility: { nodeColor: "#2e3e57", nodeBgColor: "#4b5b73", width: 300 },
};

const NODE_COLORS = {
    "AILab_GNM_Capture": "primary",
    "AILab_GNM_Render": "utility",
    "AILab_GNM_Remix": "utility",
    "AILab_GNM_TextureBake": "utility",
    "AILab_GNM_DataCache": "utility",
};

function setNodeColors(node, theme) {
    if (!theme) return;
    if (theme.nodeColor) node.color = theme.nodeColor;
    if (theme.nodeBgColor) node.bgcolor = theme.nodeBgColor;
    if (theme.width) {
        node.size = node.size || [140, 80];
        node.size[0] = theme.width;
    }
}

app.registerExtension({
    name: "1038lab.ComfyUI-GNM.appearance",
    nodeCreated(node) {
        const nclass = node.comfyClass;
        if (Object.prototype.hasOwnProperty.call(NODE_COLORS, nclass)) {
            setNodeColors(node, COLOR_THEMES[NODE_COLORS[nclass]]);
        }
    },
});
