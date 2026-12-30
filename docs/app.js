/* Shows the dashboard that model/auto_pipeline.py exports. The page itself (layout, text, tables, charts) comes from
   those files; this script draws Dash components as HTML and picks the file that matches each control. */
"use strict";
const DATA = new URLSearchParams(location.search).get("data") || "https://raw.githubusercontent.com/vladk-III/NBA/app-data";
const RUN_URL = "https://github.com/vladk-III/NBA/actions/workflows/nba_predict.yml";
const CACHE = "nbax-data";
const UNITLESS = new Set(["flex", "flexGrow", "flexShrink", "opacity", "fontWeight", "lineHeight", "zIndex", "order"]);
const $ = (id) => document.getElementById(id);
const state = { build: null, controls: {}, params: {} };

/* ---------- data ---------- */
async function getJSON(path, immutable) {
  const url = `${DATA}/${path}`;
  const store = window.caches ? await caches.open(CACHE).catch(() => null) : null;
  if (immutable && store) {
    const hit = await store.match(url);
    if (hit) return hit.json();
  }
  try {
    const res = await fetch(url, { cache: immutable ? "default" : "no-cache" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (store) await store.put(url, res.clone()).catch(() => {});
    return await res.json();
  } catch (e) {
    const hit = store && await store.match(url);
    if (!hit) throw e;
    notice("Offline: showing the last predictions this device loaded.");
    return hit.json();
  }
}
const load = (name) => getJSON(`${state.build}/${name}.json`, true);
async function dropOldBuilds() {
  if (!window.caches) return;
  const store = await caches.open(CACHE);
  for (const req of await store.keys())
    if (!req.url.includes(`/${state.build}/`) && !req.url.endsWith("/meta.json")) store.delete(req);
}
function notice(text) { $("notice").textContent = text || ""; $("notice").hidden = !text; }

/* ---------- Dash component tree -> DOM ---------- */
function setStyle(el, style) {
  for (const [k, v] of Object.entries(style || {}))
    if (v !== null) el.style.setProperty(k.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase()), typeof v === "number" && !UNITLESS.has(k) ? v + "px" : v);
}
function put(el, children) {
  el.querySelectorAll(".js-plotly-plot").forEach((g) => window.Plotly && Plotly.purge(g));
  el.replaceChildren(...nodes(children));
  drawGraphs(el);
}
function nodes(c) {
  if (c === null || c === undefined || c === "") return [];
  if (Array.isArray(c)) return c.flatMap(nodes);
  if (typeof c === "object") { const n = component(c); return n ? [n] : []; }
  return [document.createTextNode(String(c))];
}
function component({ type, namespace, props = {} }) {
  if (namespace === "dash_html_components" || !SPECIAL[type]) return element(type, props);
  return SPECIAL[type](props);
}
function element(tag, props) {
  if (props.id && /^(train|bps|predict)-btn$/.test(props.id)) {          // steps run on GitHub, not in the app
    const a = element("A", { ...props, id: undefined });
    a.href = RUN_URL; a.target = "_blank"; a.rel = "noopener"; a.title = "Runs automatically. Opens the run page on GitHub.";
    return a;
  }
  const el = document.createElement(/^(Div|Span|P|H[1-6]|B|I|Img|Label|Button|Section|Header|Main|Aside|Pre|A|Br|Ul|Li)$/.test(tag) ? tag : "div");
  for (const [k, a] of [["id", "id"], ["className", "class"], ["title", "title"], ["src", "src"], ["alt", "alt"]])
    if (props[k]) el.setAttribute(a, props[k]);
  if (tag === "Button") el.type = "button";
  if (tag === "Img") el.loading = "lazy";
  setStyle(el, props.style);
  el.append(...nodes(props.children));
  return el;
}
function changed(id, value) { state.controls[id] = value; if (REFRESH[id]) REFRESH[id](); }
function options(list) { return (list || []).map((o) => (typeof o === "object" ? o : { label: String(o), value: o })); }

const SPECIAL = {
  Store: () => null,
  Loading: (p) => element("Div", { children: p.children }),
  Graph: (p) => { const el = document.createElement("div"); el.className = "graph"; el.fig = p; return el; },
  Tabs(p) {
    const nav = document.createElement("nav");
    nav.className = p.className || ""; nav.setAttribute("role", "tablist");
    const select = (value) => {
      for (const b of nav.children) {
        const on = b.dataset.value === value;
        b.classList.toggle("nav-tab--selected", on); b.setAttribute("aria-selected", on);
        const page = $(`${b.dataset.value}-page`);
        if (page) page.style.display = on ? "block" : "none";
      }
      showTab(value);
    };
    for (const t of p.children) {
      const b = document.createElement("button");
      b.type = "button"; b.className = t.props.className; b.textContent = t.props.label; b.dataset.value = t.props.value;
      b.setAttribute("role", "tab"); b.onclick = () => select(t.props.value);
      nav.append(b);
    }
    nav.select = select; nav.id = "tabs";
    return nav;
  },
  Input(p) {                                                              // the settings the automatic run uses
    const el = document.createElement("input");
    el.id = p.id; el.className = p.className || "field"; el.readOnly = true;
    el.value = p.value ?? (p.id === "pred-date" ? "today" : ""); el.title = "Set in the repository; the app only shows it.";
    setStyle(el, p.style);
    return el;
  },
  RadioItems(p) {
    const box = document.createElement("div"); box.className = "radios"; box.id = p.id;
    state.controls[p.id] = p.value;
    for (const o of options(p.options)) {
      const label = document.createElement("label"), input = document.createElement("input");
      input.type = "radio"; input.name = p.id; input.value = o.value; input.checked = o.value === p.value;
      input.onchange = () => changed(p.id, o.value);
      setStyle(label, p.labelStyle); label.append(input, o.label.trim()); box.append(label);
    }
    return box;
  },
  Dropdown(p) {
    const el = document.createElement("select"); el.id = p.id; el.className = "field"; setStyle(el, p.style);
    fillSelect(el, options(p.options), p.value);
    el.onchange = () => changed(p.id, el.value);
    return el;
  },
  Slider(p) {
    const box = document.createElement("div"), input = document.createElement("input"), out = document.createElement("output");
    box.className = "slider"; input.type = "range"; input.id = p.id;
    Object.assign(input, { min: p.min, max: p.max, step: p.step }); input.value = p.value;
    state.controls[p.id] = p.value;
    const show = () => { out.textContent = `${+input.value}%`; };
    input.oninput = show; input.onchange = () => changed(p.id, +input.value);
    show(); box.append(input, out);
    return box;
  },
  DataTable: table,
};
function fillSelect(el, opts, value) {
  el.replaceChildren(...opts.map((o) => new Option(o.label, o.value)));
  if (value !== undefined && value !== null) el.value = value;
  state.controls[el.id] = el.value;
}

/* DataTable: sorting, paging, column filters and the filter_query rules the dashboard uses for highlighting. */
const isNum = (v) => v !== null && v !== undefined && v !== "" && !isNaN(v);
const compare = { ">": (a, b) => a > b, "<": (a, b) => a < b, ">=": (a, b) => a >= b, "<=": (a, b) => a <= b, "=": (a, b) => a === b, "!=": (a, b) => a !== b };
function rowTest(query) {
  const parts = query.split("&&").map((q) => q.trim().match(/^\{(.+?)\}\s*(!=|>=|<=|=|>|<|contains)\s*(?:\{(.+?)\}|"?([^"]*)"?)$/));
  return (row) => parts.every((m) => {
    if (!m) return false;
    const [, col, op, other, text] = m, have = row[col], want = other ? row[other] : text;
    if (op === "contains") return String(have ?? "").includes(want);
    if (op === "=" || op === "!=") return compare[op](String(have), String(want));
    return isNum(have) && isNum(want) && compare[op](+have, +want);
  });
}
/* What a person types above a column: 5, >5, <= 3, != 220 for numbers; any part of the text otherwise. */
function typedTest(col, typed) {
  const m = typed.trim().match(/^(!=|>=|<=|=|>|<)?\s*"?(.*?)"?$/), [, op, want] = m, id = col.id;
  if (!want) return () => true;
  if (col.type === "numeric" && isNum(want)) return (r) => isNum(r[id]) && compare[op || "="](+r[id], +want);
  const w = want.toLowerCase();
  if (op && op !== "=" && op !== "!=") return (r) => compare[op](String(r[id] ?? "").toLowerCase(), w);
  return (r) => { const has = String(r[id] ?? "").toLowerCase().includes(w); return op === "!=" ? !has : has; };
}
function cellText(v, format) {
  if (v === null || v === undefined || v === "") return (format && format.nully) || "";
  const fixed = format && /^\.(\d+)f$/.exec(format.specifier || "");
  return fixed && isNum(v) ? (+v).toFixed(+fixed[1]) : v;
}
const sortKey = (v) => {
  if (v === null || v === undefined || v === "" || v === "—") return null;
  const n = typeof v === "number" ? v : parseFloat(String(v).replace("−", "-"));
  return /^[+\-−]?[\d.]+(%| |$)/.test(String(v)) && !isNaN(n) ? n : String(v);
};
function table(p) {
  const box = document.createElement("div"), size = p.page_size || 250;
  box.className = "tbl";
  const rules = (p.style_data_conditional || []).map((r) => ({ cols: r.if.column_id && [r.if.column_id].flat(), test: r.if.filter_query ? rowTest(r.if.filter_query) : () => true,
    style: Object.fromEntries(Object.entries(r).filter(([k]) => k !== "if")) }));
  const all = p.data || [], typed = {};
  let rows = all, page = 0, sort = null;
  const pick = () => {
    const tests = p.columns.filter((c) => typed[c.id]).map((c) => typedTest(c, typed[c.id]));
    rows = tests.length ? all.filter((r) => tests.every((t) => t(r))) : [...all];
    if (sort) rows.sort((x, y) => {
      const a = sortKey(x[sort.id]), z = sortKey(y[sort.id]);
      if (a === null || z === null) return (a === null) - (z === null);
      const d = typeof a === "number" && typeof z === "number" ? a - z : String(a).localeCompare(String(z));
      return sort.up ? d : -d;
    });
    page = 0;
  };
  const filters = p.filter_action === "native" && document.createElement("tr");   // kept across redraws, so typing keeps its focus
  if (filters) for (const c of p.columns) {
    const td = document.createElement("td"), input = document.createElement("input");
    setStyle(td, p.style_filter); input.type = "search"; input.className = "filter"; input.id = `${p.id}-filter-${c.id.replace(/\W+/g, "-")}`;
    input.placeholder = c.type === "numeric" ? "> 5" : "filter…"; input.setAttribute("aria-label", `Filter ${c.name}`);
    input.oninput = () => { typed[c.id] = input.value; pick(); drawBody(); if (p.id === "archive-table") archiveStats(rows); };
    td.append(input); filters.append(td);
  }
  const t = document.createElement("table"), thead = t.createTHead(), head = thead.insertRow(), body = t.createTBody(), foot = document.createElement("div");
  if (filters) thead.append(filters);
  const draw = () => {
    head.replaceChildren();
    for (const c of p.columns) {
      const th = document.createElement("th"), b = document.createElement("button");
      const on = sort && sort.id === c.id;
      b.type = "button"; b.textContent = c.name + (on ? (sort.up ? " ▲" : " ▼") : "");
      b.onclick = () => {
        sort = !on ? { id: c.id, up: true } : sort.up ? { id: c.id, up: false } : null;
        pick(); draw();
      };
      if (on) th.setAttribute("aria-sort", sort.up ? "ascending" : "descending");
      setStyle(th, p.style_header); th.append(b); head.append(th);
    }
    drawBody();
  };
  const drawBody = () => {
    body.replaceChildren();
    for (const r of rows.slice(page * size, (page + 1) * size)) {
      const tr = body.insertRow();
      for (const c of p.columns) {
        const td = tr.insertCell();
        td.textContent = cellText(r[c.id], c.format); setStyle(td, p.style_cell);
        for (const k of rules) if ((!k.cols || k.cols.includes(c.id)) && k.test(r)) setStyle(td, k.style);
      }
    }
    const pages = Math.ceil(rows.length / size);
    foot.className = "pager"; foot.hidden = pages <= 1; foot.replaceChildren();
    if (pages > 1) {
      const go = (text, label, to) => {
        const b = document.createElement("button"); b.type = "button"; b.textContent = text; b.setAttribute("aria-label", label);
        b.disabled = to < 0 || to >= pages; b.onclick = () => { page = to; drawBody(); }; return b;
      };
      foot.append(go("‹", "Previous page", page - 1), `${page + 1} / ${pages}`, go("›", "Next page", page + 1));
    }
  };
  box.append(t, foot);
  draw();
  return box;
}

/* The archive's error cards follow its filters, as in Colab (_error_stats and archive_summary_strip). */
function errorStats(rows, col, book) {
  const v = rows.map((r) => r[col]).filter(isNum).map(Number).sort((a, b) => a - b), n = v.length;
  if (!n) return { n, values: Array(5).fill(NaN), beats: NaN };
  const q = (f) => { const i = f * (n - 1), lo = Math.floor(i); return v[lo] + (v[Math.min(lo + 1, n - 1)] - v[lo]) * (i - lo); };
  const mean = v.reduce((a, b) => a + b, 0) / n, sd = n > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  const decided = book ? rows.filter((r) => isNum(r[col]) && isNum(r[book]) && +r[col] !== +r[book]) : [];
  return { n, values: [mean, sd, q(0.5), q(0.75) - q(0.25), Math.sqrt(v.reduce((a, b) => a + b * b, 0) / n)],
    beats: decided.length ? 100 * decided.filter((r) => +r[col] < +r[book]).length / decided.length : NaN };
}
function archiveStats(rows) {
  const cards = document.querySelectorAll("#archive-error-summary .ae-card");
  [["Book Total AE"], ["Model Total AE", "Book Total AE"], ["Book Line AE"], ["Model Line AE", "Book Line AE"]].forEach(([col, book], i) => {
    if (!cards[i]) return;
    const s = errorStats(rows, col, book), cells = cards[i].querySelectorAll(".ae-stat-val"), badge = cards[i].querySelector(".pill");
    [String(s.n), ...s.values.map((x) => (isNaN(x) ? "—" : x.toFixed(2)))].forEach((x, k) => { cells[k].textContent = x; });
    if (!book) return;
    badge.textContent = isNaN(s.beats) ? "No games" : `Beats Book ${s.beats.toFixed(1)}%`;
    badge.className = isNaN(s.beats) ? "pill" : s.beats >= 50 ? "pill pill--good" : "pill pill--bad";
  });
}

/* Charts are drawn once their tab is visible, because Plotly sizes itself to its container. */
function drawGraphs(root) {
  for (const el of root.querySelectorAll(".graph")) {
    if (el.drawn || !el.offsetParent) continue;
    el.drawn = true;
    const f = el.fig.figure, layout = structuredClone({ ...f.layout, autosize: true });
    layout.dragmode = false;                                               // a swipe over a chart scrolls the page
    if (el.clientWidth < 520) narrow(layout, f.data);
    Plotly.newPlot(el, f.data, layout, { displayModeBar: false, responsive: true, ...(el.fig.config || {}) });
  }
}

/* The figures are laid out for a wide screen; on a phone, stack side-by-side panels and shorten cell labels. */
function narrow(layout, data) {
  layout.margin = { ...layout.margin, r: 10 };
  if (layout.title && layout.title.text && layout.title.text.length > 40)
    layout.title = { ...layout.title, text: layout.title.text.replace(" · ", "<br>"), font: { ...layout.title.font, size: 15 } };
  layout.legend = { ...layout.legend, x: 0, xanchor: "left", font: { size: 11 } };
  if (data.some((t) => t.type === "heatmap")) {
    layout.margin.l = 64;
    layout.yaxis = { ...layout.yaxis, title: undefined, tickfont: { size: 11 } }; layout.xaxis = { ...layout.xaxis, tickangle: 0, tickfont: { size: 11 } };
    const wrap = (names) => names.map((n) => String(n).replace(" ", "<br>")), h = data[0];
    Object.assign(layout.xaxis, { tickvals: h.x, ticktext: wrap(h.x) }); Object.assign(layout.yaxis, { tickvals: h.y, ticktext: wrap(h.y) });
    for (const a of layout.annotations || []) a.text = a.text.replace(/% of .*? calls/, "%");
  } else if (layout.xaxis3) {                                              // trace | density | ranks
    const rows = [[0.7, 0.96], [0.37, 0.6], [0.06, 0.27]];
    rows.forEach((d, i) => {
      const n = i ? i + 1 : "";
      layout[`xaxis${n}`] = { ...layout[`xaxis${n}`], domain: [0, 1], title: undefined }; layout[`yaxis${n}`] = { ...layout[`yaxis${n}`], domain: d };
      Object.assign(layout.annotations[i], { x: 0.5, y: d[1] });
    });
    Object.assign(layout, { height: 720 }); Object.assign(layout.legend, { y: 0.01, yanchor: "top" });
    for (const s of layout.shapes || []) if (/domain/.test(s.xref)) Object.assign(s, { x0: 0, x1: 1 });
  } else if (layout.barmode === "group") {
    layout.xaxis = { ...layout.xaxis, tickangle: -60, tickfont: { size: 10 } }; layout.margin.b = 80;
  } else if (layout.title && layout.title.text) {
    layout.margin.t = Math.max(layout.margin.t || 0, 70 + 19 * data.length); layout.title = { ...layout.title, y: 0.97, yanchor: "top" };
  }
}

/* ---------- which file each control shows ---------- */
let asked = {};
async function fill(name) {
  const file = name.split("_")[0];
  asked[file] = name;
  try {
    const parts = await load(name);
    if (asked[file] !== name) return;                                      // a newer choice was made meanwhile
    for (const [id, tree] of Object.entries(parts)) if ($(id)) { put($(id), tree); $(id).classList.remove("busy"); }
  } catch (e) { notice(`Couldn't load this view (${e.message}). Check your connection, then reopen the app.`); }
}
const busy = (id) => $(id) && $(id).classList.add("busy");
const forecast = () => fill(`forecast_${state.controls["proj-basis-toggle"]}`);
const skill = () => { busy("performance-results"); return fill(`skill_${state.controls["cm-model-dropdown"]}`); };
const money = () => {
  const ev = state.controls["moneyball-rule"] === "ev";
  setShown("ev-slider-box", ev); setShown("ci-slider-box", !ev); busy("tab3-results");
  return fill(ev ? `money_ev_${state.controls["moneyball-ev-slider"]}` : `money_interval_${state.controls["moneyball-ci-slider"]}`);
};
function setShown(id, on) { $(id).removeAttribute("style"); $(id).style.display = on ? "block" : "none"; $(id).style.flex = "1"; $(id).style.minWidth = "320px"; }
async function params() {
  if (!state.params.a) state.params = await load("params");
  const list = state.params[state.controls["diag-model"]] || [];
  const keep = list.some((o) => o.file === state.controls["diag-param"]) ? state.controls["diag-param"] : (list[0] || {}).file;
  fillSelect($("diag-param"), list.map((o) => ({ label: o.label, value: o.file })), keep);
  return trace();
}
async function trace() {
  const file = state.controls["diag-param"];
  if (!file) return;
  const figure = await load(file).catch((e) => notice(`Couldn't load the trace (${e.message}).`));
  if (figure && file === state.controls["diag-param"])
    put($("diag-trace"), { type: "Div", namespace: "dash_html_components", props: { className: "inner", style: { padding: "6px" }, children: [{ type: "Graph", props: { figure } }] } });
}
const REFRESH = {
  "proj-basis-toggle": forecast, "cm-model-dropdown": skill,
  "moneyball-rule": money, "moneyball-ev-slider": money, "moneyball-ci-slider": money,
  "diag-model": params, "diag-param": trace,
};
const TAB_LOAD = { tab1: forecast, tab2: skill, tab3: money, tab4: () => Promise.all([fill("diag"), params()]) };
let loaded = new Set();
function showTab(tab) {
  state.tab = tab;
  if (!loaded.has(tab)) { loaded.add(tab); TAB_LOAD[tab](); }
  drawGraphs($(`${tab}-page`));
}

/* ---------- start, and pick up a new build when the app is reopened ---------- */
async function start() {
  let meta;
  notice("");
  try { meta = await getJSON(`meta.json`, false); }
  catch (e) {
    if (!state.build) $("root").innerHTML = '<p class="boot">Couldn\'t reach GitHub. Check your connection, then reopen the app.</p>';
    return;
  }
  if (meta.build === state.build) return;
  const tab = state.tab || "tab1";
  state.build = meta.build; state.params = {}; state.controls = {}; loaded = new Set(); asked = {};
  const page = await load("layout");
  $("dash-css").textContent = page.css;
  put($("root"), page.layout);
  for (const [id, text] of Object.entries(meta.status || {})) if ($(id)) $(id).textContent = text;
  for (const id of ["refresh-history-btn", "diag-refresh-btn"]) if ($(id)) $(id).onclick = () => start().then(() => notice(""));
  $("tabs").select(tab);
  dropOldBuilds();
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) start(); });
start();
