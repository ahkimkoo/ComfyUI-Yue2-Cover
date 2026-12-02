import { app } from "../../scripts/app.js";

const STYLE_CATEGORIES = [
  {
    key: "language",
    title: "语言 Language",
    color: "#3b82f6",
    tags: [
      "中文/国语", "粤语", "英语", "日语", "韩语",
      "西班牙语", "法语", "德语", "俄语", "葡萄牙语", "纯音乐/无人声",
    ],
  },
  {
    key: "genre",
    title: "风格 Genre",
    color: "#8b5cf6",
    tags: [
      "流行", "华语流行", "抒情慢歌", "城市流行 (City Pop)", "合成器流行",
      "摇滚", "流行摇滚", "独立摇滚", "另类摇滚", "朋克", "重金属",
      "民谣", "不插电/原声", "乡村", "蓝草", "爵士", "爵士放克", "蓝调",
      "节奏布鲁斯 (R&B)", "灵魂乐", "放克", "迪斯科", "说唱/嘻哈",
      "陷阱音乐 (Trap)", "电子舞曲 (EDM)", "浩室 (House)", "科技舞曲 (Techno)",
      "欧陆节拍 (Eurobeat)", "氛围音乐", "低保真 (Lo-fi)", "雷鬼",
      "古典/交响", "中国风/古风", "二次元/动漫",
    ],
  },
  {
    key: "vocal",
    title: "人声 Vocal",
    color: "#ec4899",
    tags: [
      "独唱女声", "独唱男声", "温暖女声", "清亮女声", "柔滑女声",
      "气声/空灵女声", "力量女声/爆发力", "烟嗓女声", "沙哑男声",
      "低沉男声", "高亢男声", "清澈男声", "男声说唱", "女声说唱",
      "富有表现力主唱", "咬字清晰", "假声/真假音", "紧密和声",
      "合唱/合声", "男女对唱",
    ],
  },
  {
    key: "instruments",
    title: "乐器 Instruments",
    color: "#10b981",
    tags: [
      "钢琴", "电钢琴/罗德琴", "木吉他/原声吉他", "尼龙弦吉他",
      "清音电吉他", "失真电吉他", "闪亮吉他", "贝斯", "律动贝斯",
      "拍弦贝斯 (Slap)", "低音提琴", "架子鼓", "爵士刷鼓", "克制轻鼓",
      "强劲四四拍底鼓", "箱鼓 (Cajon)", "合成器", "快速合成器琶音",
      "风琴", "弦乐", "小提琴", "大提琴", "萨克斯",
      "古筝", "二胡", "笛子/箫", "琵琶", "班卓琴", "曼陀林",
    ],
  },
];

const BACKING_KEYS = new Set(STYLE_CATEGORIES.map((c) => c.key));

function parseTags(str) {
  if (!str) return [];
  if (Array.isArray(str)) return str.map((s) => String(s).trim()).filter(Boolean);
  return String(str)
    .split(/[,，、;；|\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function hideWidget(widget) {
  if (!widget || widget._yue2Hidden) return;
  widget._yue2Hidden = true;
  widget.type = "hidden";
  widget.computeSize = () => [0, -4];
  if (widget.inputEl) {
    widget.inputEl.style.display = "none";
  }
}

function ensureStyles() {
  if (document.getElementById("yue2-style-builder-css")) return;
  const style = document.createElement("style");
  style.id = "yue2-style-builder-css";
  style.textContent = `
    .yue2-sb-root {
      box-sizing: border-box;
      width: 100%;
      height: 100%;
      overflow-y: auto;
      padding: 6px 8px;
      background: rgba(18, 18, 22, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 6px;
      color: #e5e7eb;
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 11px;
      user-select: none;
    }
    .yue2-sb-topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 6px;
      padding-bottom: 4px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    .yue2-sb-summary {
      color: #9ca3af;
      font-size: 11px;
    }
    .yue2-sb-clear {
      cursor: pointer;
      background: rgba(239, 68, 68, 0.18);
      color: #fca5a5;
      border: 1px solid rgba(239, 68, 68, 0.35);
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 11px;
    }
    .yue2-sb-clear:hover {
      background: rgba(239, 68, 68, 0.35);
    }
    .yue2-sb-sec {
      margin-bottom: 8px;
    }
    .yue2-sb-sec-hdr {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 600;
      font-size: 11px;
      margin-bottom: 4px;
      color: #f3f4f6;
    }
    .yue2-sb-badge {
      font-size: 10px;
      padding: 0 5px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.12);
      color: #d1d5db;
    }
    .yue2-sb-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }
    .yue2-sb-pill {
      cursor: pointer;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.16);
      background: rgba(255, 255, 255, 0.06);
      color: #d1d5db;
      font-size: 11px;
      line-height: 1.5;
      transition: all 0.12s ease;
    }
    .yue2-sb-pill:hover {
      background: rgba(255, 255, 255, 0.14);
      border-color: rgba(255, 255, 255, 0.32);
    }
    .yue2-sb-pill.active {
      color: #ffffff;
      font-weight: 600;
    }
  `;
  document.head.appendChild(style);
}

app.registerExtension({
  name: "YuE2Cover.StyleBuilder",

  nodeCreated(node) {
    if (node.comfyClass !== "YuE2StyleBuilder") return;

    ensureStyles();

    const backingWidgets = {};
    for (const w of node.widgets || []) {
      if (BACKING_KEYS.has(w.name)) {
        backingWidgets[w.name] = w;
        hideWidget(w);
      }
    }

    const container = document.createElement("div");
    container.className = "yue2-sb-root";

    // Prevent ComfyUI canvas zoom/pan while scrolling inside the tag box
    container.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
    container.addEventListener("pointerdown", (e) => e.stopPropagation());

    const topbar = document.createElement("div");
    topbar.className = "yue2-sb-topbar";
    const summaryEl = document.createElement("span");
    summaryEl.className = "yue2-sb-summary";
    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "yue2-sb-clear";
    clearBtn.textContent = "清空已选";
    topbar.appendChild(summaryEl);
    topbar.appendChild(clearBtn);
    container.appendChild(topbar);

    const pillRefs = {}; // key -> Map(tag -> btn)
    const badgeRefs = {}; // key -> badgeEl

    function getSelected(key) {
      const w = backingWidgets[key];
      return new Set(parseTags(w ? w.value : ""));
    }

    function setSelected(key, setObj) {
      const w = backingWidgets[key];
      if (!w) return;
      const cat = STYLE_CATEGORIES.find((c) => c.key === key);
      const ordered = cat ? cat.tags.filter((t) => setObj.has(t)) : Array.from(setObj);
      w.value = ordered.join(", ");
      if (typeof w.callback === "function") {
        w.callback(w.value);
      }
    }

    function refreshUI() {
      let total = 0;
      for (const cat of STYLE_CATEGORIES) {
        const sel = getSelected(cat.key);
        total += sel.size;
        const badge = badgeRefs[cat.key];
        if (badge) {
          badge.textContent = sel.size > 0 ? `已选 ${sel.size}` : "可多选";
          badge.style.background = sel.size > 0 ? cat.color : "rgba(255,255,255,0.12)";
          badge.style.color = sel.size > 0 ? "#fff" : "#9ca3af";
        }
        const map = pillRefs[cat.key];
        if (map) {
          for (const [tag, btn] of map.entries()) {
            const active = sel.has(tag);
            btn.classList.toggle("active", active);
            if (active) {
              btn.style.background = cat.color;
              btn.style.borderColor = cat.color;
            } else {
              btn.style.background = "";
              btn.style.borderColor = "";
            }
          }
        }
      }
      summaryEl.textContent = total > 0 ? `已选 ${total} 个标签（点击切换多选）` : "点击标签多选（语言 / 风格 / 人声 / 乐器）";
    }

    for (const cat of STYLE_CATEGORIES) {
      const sec = document.createElement("div");
      sec.className = "yue2-sb-sec";

      const hdr = document.createElement("div");
      hdr.className = "yue2-sb-sec-hdr";
      const titleSpan = document.createElement("span");
      titleSpan.textContent = cat.title;
      const badge = document.createElement("span");
      badge.className = "yue2-sb-badge";
      badgeRefs[cat.key] = badge;
      hdr.appendChild(titleSpan);
      hdr.appendChild(badge);
      sec.appendChild(hdr);

      const pillsWrap = document.createElement("div");
      pillsWrap.className = "yue2-sb-pills";
      const map = new Map();
      pillRefs[cat.key] = map;

      for (const tag of cat.tags) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "yue2-sb-pill";
        btn.textContent = tag;
        btn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          const sel = getSelected(cat.key);
          if (sel.has(tag)) {
            sel.delete(tag);
          } else {
            sel.add(tag);
          }
          setSelected(cat.key, sel);
          refreshUI();
          node.setDirtyCanvas(true, true);
        });
        map.set(tag, btn);
        pillsWrap.appendChild(btn);
      }
      sec.appendChild(pillsWrap);
      container.appendChild(sec);
    }

    clearBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      for (const cat of STYLE_CATEGORIES) {
        setSelected(cat.key, new Set());
      }
      refreshUI();
      node.setDirtyCanvas(true, true);
    });

    const domWidget = node.addDOMWidget("style_tags_picker", "customwidget", container, {
      serialize: false,
      hideOnZoom: false,
    });
    domWidget.serialize = false;
    domWidget.computeSize = (width) => [Math.max(width || 520, 500), 540];

    // Place the pill picker ABOVE custom_prompt so users click pills first, then type custom tags below
    const customIdx = (node.widgets || []).findIndex((w) => w.name === "custom_prompt");
    const domIdx = (node.widgets || []).indexOf(domWidget);
    if (customIdx >= 0 && domIdx > customIdx) {
      node.widgets.splice(domIdx, 1);
      node.widgets.splice(customIdx, 0, domWidget);
    }

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = origOnConfigure?.apply(this, args);
      refreshUI();
      return r;
    };

    // Set comfortable initial node size so all 4 tag groups are clearly visible without scrolling
    node.setSize([Math.max(node.size?.[0] || 0, 560), Math.max(node.size?.[1] || 0, 680)]);
    refreshUI();
  },
});
