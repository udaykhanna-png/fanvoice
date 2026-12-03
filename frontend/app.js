/* FanVoice page. It only shows what the backend returns.
 *
 * What this file never does: count, rank, score or sort results (the backend does all of that), call
 * any AI, hold a key, or put API text into the page as HTML. All text goes in through textContent.
 * The only arithmetic is for display: number formatting, bar widths, colour strength, count-up.
 *
 * Routes used: POST /sort, GET /sort/status, GET /results, GET /report, GET /score, GET /status, GET /datasets,
 * POST /datasets/<id>/activate, DELETE /datasets/<id>, POST /upload, POST /paste.
 */
"use strict";

(function () {
  const API_HOST = location.hostname === "localhost" ? "localhost" : "127.0.0.1";
  // Served by the backend (the normal way): the same address. The old way, a page on :8080, calls :8000.
  const API_BASE = location.port === "8080" ? "http://" + API_HOST + ":8000" : "";
  const START_COMMAND = ".venv/bin/python -m backend.main";

  // logreg sorts by default (open decision 4): a classical model trained on the hand labels, no AI model needed.
  // The Gemma models can still sort, and only they write the brief.
  const GEMMA_MODELS = ["gemma4:e4b", "gemma4:e2b"];
  const SORT_MODELS = ["logreg", ...GEMMA_MODELS];
  const RESULT_MODELS = [...SORT_MODELS, "xgboost"];
  const SORTER_NOTES = {
    logreg: "logreg is a classical model that learned from your hand labels. No AI model runs, so sorting is fast " +
      "and your computer stays free. It learned from made-up demo comments, so its score is not real-world accuracy yet.",
    "gemma4:e4b": "gemma4:e4b is the bigger local AI model. It is the most accurate, but it is slow and uses a lot of memory.",
    "gemma4:e2b": "gemma4:e2b is the smaller local AI model: faster than gemma4:e4b, a little less accurate.",
  };
  // What "How many" can ask the backend for. A random sample is the same every time (fixed seed).
  const AMOUNTS = [
    { value: "random-300", label: "A sample of 300 comments", body: { pick: "random", limit: 300 } },
    { value: "random-1000", label: "A sample of 1,000 comments", body: { pick: "random", limit: 1000 } },
    { value: "all", label: "All comments", body: {} },
  ];
  const LABELLED_AMOUNT = { value: "labelled", label: "Only the hand-labelled comments", body: { pick: "labelled" } };
  // Which comments the results cover. The values are the ones the backend takes (GET /results?scope=), and they match
  // the "Sort how many?" values, so sorting a sample can show that same sample.
  const SCOPES = [
    { value: "all", label: "All sorted comments" },
    { value: "random-300", label: "The 300-comment sample" },
    { value: "random-1000", label: "The 1,000-comment sample" },
  ];
  const LABELLED_SCOPE = { value: "labelled", label: "The hand-labelled comments" };
  const SCOPE_NAMES = { "random-300": "the 300-comment sample", "random-1000": "the 1,000-comment sample", labelled: "the hand-labelled comments" };
  const LIVE_REFRESH_EVERY = 8; // polls (about 1 second each) between refreshes of the numbers while sorting

  const MODEL_KIND = { gemma: "Gemma, local model", ml: "Classical ML, out-of-fold", baseline: "Baseline, not a model" };

  // Colours are defined once, in style.css, for both the light and the dark theme. The charts read them from
  // there (loadTheme), so a chart always matches the page. One colour per group, by its position in the
  // backend's fixed group order. All values are 6-digit hex, so "99" and "22" can be added for transparency.
  let GROUP_COLORS = [];
  let TOPIC_COLORS = [];
  let MUTED = "#999999";
  let LINE = "#444444";
  let DANGER = "#cc6666";
  let ACCENT = "#66aa88";
  let ACCENT_INK = "#111111";
  let IDLE_BAR = "#667766";
  let axisStyle = {};

  function loadTheme() {
    const style = getComputedStyle(document.documentElement);
    const read = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
    GROUP_COLORS = [1, 2, 3, 4, 5, 6, 7].map((n) => read("--g" + n, "#999999"));
    TOPIC_COLORS = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => read("--t" + n, "#999999"));
    MUTED = read("--muted", MUTED);
    LINE = read("--line", LINE);
    DANGER = read("--danger", DANGER);
    ACCENT = read("--accent", ACCENT);
    ACCENT_INK = read("--accent-ink", ACCENT_INK);
    IDLE_BAR = read("--idle-bar", IDLE_BAR);
    axisStyle = { grid: { color: LINE }, ticks: { color: MUTED } };
  }

  function withAlpha(hex, alpha) {
    const value = parseInt(hex.slice(1), 16);
    return "rgba(" + ((value >> 16) & 255) + ", " + ((value >> 8) & 255) + ", " + (value & 255) + ", " + alpha + ")";
  }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const charts = {};
  let groupOrder = [];
  let sortTimer = null;
  let retryTimer = null;
  let busyRefresh = false;
  let pollsSinceRefresh = 0;
  let datasetList = [];
  let pickedFile = null;
  let busyAdd = false;
  let lastReport = null;

  // ---------- small helpers ----------

  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function el(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    for (const kid of kids) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtInt(value) {
    return Number(value).toLocaleString("en-US");
  }

  // A percentage that is already a percentage (5.1 means 5.1%). Never shows 100.0% unless it is 100.
  function fmtPercent(value) {
    if (value === null || value === undefined) return "undefined";
    let shown = Number(value).toFixed(1);
    if (shown === "100.0" && Number(value) < 100) shown = (Math.floor(Number(value) * 10) / 10).toFixed(1);
    return shown + "%";
  }

  // A share from 0 to 1 shown as a percentage.
  function fmtShare(value) {
    if (value === null || value === undefined) return "undefined";
    return fmtPercent(Number(value) * 100);
  }

  function fmtNumber(value) {
    return value === null || value === undefined ? "undefined" : Number(value).toFixed(3);
  }

  function pretty(text) {
    return String(text).replace(/_/g, " ");
  }

  function shorten(text, max) {
    const value = String(text);
    return value.length > max ? value.slice(0, max - 1) + "…" : value;
  }

  function countUp(node, target) {
    const end = Number(target);
    if (reduceMotion || !Number.isFinite(end)) {
      node.textContent = fmtInt(end);
      return;
    }
    const start = performance.now();
    const length = 700;
    function step(now) {
      const progress = Math.min(1, (now - start) / length);
      node.textContent = fmtInt(Math.round(end * (1 - Math.pow(1 - progress, 3))));
      if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function groupColor(name) {
    const index = groupOrder.indexOf(name);
    return GROUP_COLORS[(index < 0 ? GROUP_COLORS.length - 1 : index) % GROUP_COLORS.length];
  }

  function dot(color) {
    const node = el("span", { class: "dot", "aria-hidden": "true" });
    node.style.background = color;
    return node;
  }

  function makeTable(table, columns, rows, caption) {
    clear(table);
    if (caption) table.append(el("caption", { text: caption }));
    const head = el("tr");
    for (const column of columns) {
      const th = el("th", { scope: "col" });
      if (column.dot) th.append(dot(column.dot));
      th.append(document.createTextNode(column.label));
      head.append(th);
    }
    table.append(el("thead", {}, head));
    const body = el("tbody");
    for (const row of rows) {
      const tr = el("tr", { class: row._class });
      for (const column of columns) {
        const cell = el("td", { class: column.wrap ? "wrap" : null });
        const value = column.render ? column.render(row) : row[column.key];
        if (value instanceof Node) cell.append(value);
        else cell.textContent = value === null || value === undefined ? "" : String(value);
        tr.append(cell);
      }
      body.append(tr);
    }
    table.append(body);
  }

  // ---------- talking to the backend ----------

  class ApiProblem extends Error {
    constructor(code, message, status) {
      super(message);
      this.code = code;
      this.status = status || 0;
    }
  }

  async function api(path, options) {
    let response;
    try {
      response = await fetch(API_BASE + path, options);
    } catch (problem) {
      throw new ApiProblem("offline", "The backend is not running.");
    }
    let body = null;
    try {
      body = await response.json();
    } catch (problem) {
      body = null;
    }
    if (!response.ok) {
      const error = body && body.error ? body.error : {};
      throw new ApiProblem(error.code || "http_" + response.status, error.message || "The backend returned an error.", response.status);
    }
    return body;
  }

  // ---------- section states ----------

  function section(id) {
    const root = document.getElementById(id);
    return { root, state: $("[data-state]", root), body: $("[data-body]", root) };
  }

  function showState(id, kind, message, retry) {
    const parts = section(id);
    parts.state.className = "state " + kind;
    clear(parts.state);
    parts.state.append(document.createTextNode(message));
    if (kind === "error" && message.indexOf("not running") >= 0) {
      parts.state.append(el("span", { class: "cmd" }, "Start it in a terminal with: ", el("code", { text: START_COMMAND })));
    }
    if (retry) {
      const button = el("button", { type: "button", class: "ghost", text: "Try again" });
      button.addEventListener("click", retry);
      parts.state.append(button);
    }
    if (parts.body) parts.body.hidden = true;
  }

  function showBody(id) {
    const parts = section(id);
    parts.state.className = "state";
    clear(parts.state);
    if (parts.body) parts.body.hidden = false;
    return parts;
  }

  function showProblem(id, problem, retry) {
    if (problem.code === "no_results") {
      showState(id, "", "Nothing sorted yet. Press “Sort my comments” to see what your audience wants next.");
    } else if (problem.code === "no_data_file") {
      showState(id, "", problem.message);
    } else {
      showState(id, "error", problem.message, retry);
    }
  }

  // ---------- tabs: the results are split into five panels ----------

  const TAB_NAMES = ["overview", "groups", "complaints", "trends", "brief", "evaluation"];

  let currentTab = "overview";

  function selectTab(name, focus) {
    if (TAB_NAMES.indexOf(name) < 0) return;
    // The new panel slides in from the side you are moving towards: from the right for a later tab, from the
    // left for an earlier one (style.css; switched off when the computer asks for reduced motion).
    const from = TAB_NAMES.indexOf(currentTab);
    const to = TAB_NAMES.indexOf(name);
    currentTab = name;
    for (const tab of TAB_NAMES) {
      const button = document.getElementById("tab-" + tab);
      const panel = document.getElementById("panel-" + tab);
      const on = tab === name;
      button.setAttribute("aria-selected", String(on));
      button.tabIndex = on ? 0 : -1;
      if (on && to !== from) panel.dataset.enter = to > from ? "next" : "back";
      panel.hidden = !on;
      if (on && focus) button.focus();
    }
    // A chart drawn while its panel was hidden has no size yet; ask each one to measure itself again.
    for (const id of Object.keys(charts)) charts[id].resize();
  }

  function wireTabs() {
    const bar = document.getElementById("tabs");
    bar.addEventListener("click", (event) => {
      const button = event.target.closest("button.tab");
      if (button) selectTab(button.id.replace("tab-", ""));
    });
    bar.addEventListener("keydown", (event) => {
      const here = TAB_NAMES.indexOf(document.activeElement.id.replace("tab-", ""));
      if (here < 0) return;
      const moves = { ArrowRight: here + 1, ArrowLeft: here - 1, Home: 0, End: TAB_NAMES.length - 1 };
      if (!(event.key in moves)) return;
      event.preventDefault();
      selectTab(TAB_NAMES[(moves[event.key] + TAB_NAMES.length) % TAB_NAMES.length], true);
    });
  }

  const RESULT_SECTIONS = ["hero", "groups", "complaints", "top-complaints", "trends", "coverage"];
  const DETAIL_SECTIONS = ["summary", "groups", "complaints", "top-complaints", "trends", "report", "scores", "coverage"];

  // The steps guide shows until something has been sorted. Until then only the "Make this next" box is shown,
  // with one message, instead of more empty sections.
  function showSteps(sorted, problemCode) {
    const list = document.getElementById("steps");
    list.hidden = sorted;
    document.getElementById("tabs").hidden = !sorted;
    for (const id of DETAIL_SECTIONS) document.getElementById(id).hidden = !sorted;
    if (sorted) return;
    selectTab("overview"); // nothing is sorted yet, so only the first panel shows, with its one message
    const current = problemCode === "no_data_file" ? 1 : 2;
    for (const item of list.children) {
      const number = Number(item.dataset.step);
      item.classList.toggle("done", number < current);
      item.classList.toggle("current", number === current);
      if (number === current) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    }
  }

  function allResultStates(kind, message) {
    for (const id of RESULT_SECTIONS) showState(id, kind, message);
  }

  function applyLabel(body) {
    const banner = document.getElementById("synthetic-banner");
    if (body && body.synthetic) {
      banner.textContent = body.banner || "Synthetic data: not real-world results.";
      banner.hidden = false;
      document.getElementById("scores-reminder").hidden = false;
    } else if (body && body.synthetic === false) {
      banner.hidden = true;
      document.getElementById("scores-reminder").hidden = true;
    }
  }

  function setBackend(ok, text) {
    const pill = document.getElementById("backend-status");
    pill.textContent = text;
    pill.className = "pill " + (ok ? "ok" : "bad");
  }

  // ---------- charts ----------

  function chartDefaults() {
    if (typeof Chart === "undefined") return false;
    Chart.defaults.color = MUTED;
    Chart.defaults.borderColor = LINE;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    Chart.defaults.animation = reduceMotion ? false : { duration: 700 };
    Chart.defaults.maintainAspectRatio = false;
    return true;
  }

  function drawChart(id, config) {
    // A redraw (new set, live refresh while sorting) stops the old chart's animation first, and does not
    // animate again: destroying a chart in the middle of an animation threw an error in the console.
    // The same kind of chart is updated in place, without animation: nothing is destroyed while it is moving.
    const existing = charts[id];
    if (existing && existing.config.type === config.type && chartDefaults()) {
      existing.data = config.data;
      existing.options = Object.assign({}, config.options, { animation: false });
      existing.update("none");
      return;
    }
    const redraw = Boolean(charts[id]);
    if (redraw) {
      charts[id].stop();
      charts[id].destroy();
      delete charts[id];
    }
    const canvas = document.getElementById(id);
    if (!chartDefaults() || !canvas) return;
    const options = redraw ? Object.assign({}, config.options, { animation: false }) : config.options;
    charts[id] = new Chart(canvas, Object.assign({}, config, { options }));
  }

  // ---------- rendering the results ----------

  function renderHero(data) {
    const rows = data.top_requests || [];
    const note = document.getElementById("topics-note");
    note.textContent = data.topics_note || "";
    note.hidden = !data.topics_note;
    if (!rows.length) {
      showState("hero", "", "No content requests were found yet. When fans ask for a topic, the most wanted one shows up here.");
      return;
    }
    const parts = showBody("hero");
    clear(parts.body);
    const first = rows[0];
    const figures = el("div", { class: "figures" });
    const numbers = [
      [first.comments, "content-request comments about this topic"],
      [first.likes, "likes on those comments"],
    ];
    if (first.mixed) numbers.push([first.mixed, "of those comments are mixed-language"]);
    for (const [value, label] of numbers) {
      const big = el("b", { text: "0" });
      figures.append(el("div", { class: "figure" }, big, el("span", { text: label })));
      countUp(big, value);
    }
    parts.body.append(
      el("div", { class: "hero-card" },
        el("div", { class: "rank", text: "No. " + first.rank + " request" }),
        el("div", { class: "topic", text: pretty(first.topic) }),
        figures),
    );
    const runners = el("div", { class: "runners" });
    for (const row of rows.slice(1)) {
      runners.append(
        el("div", { class: "runner" },
          el("span", { class: "badge", text: row.rank }),
          el("div", {},
            el("div", { class: "name" }, pretty(row.topic), row.mixed ? el("span", { class: "tag", text: row.mixed + " mixed" }) : null),
            el("div", { class: "meta", text: fmtInt(row.comments) + " comments · " + fmtInt(row.likes) + " likes" }))),
      );
    }
    parts.body.append(runners);
  }

  // Which comments the numbers are about: the backend's own coverage counts, not a guess from the selector.
  function coverageCount(data, item) {
    const row = (data.coverage || []).find((entry) => entry.item === item);
    return row ? row.count : null;
  }

  function renderScope(data) {
    const counted = coverageCount(data, "counted");
    const total = coverageCount(data, "comments_in_table");
    const notSorted = coverageCount(data, "not_sorted");
    const node = document.getElementById("results-scope");
    if (counted === null || total === null) {
      node.textContent = "";
      return;
    }
    node.textContent = "Showing " + data.model + "’s sorting of " + fmtInt(counted) + " of " + fmtInt(total) + " comments" +
      (SCOPE_NAMES[data.scope] ? " in " + SCOPE_NAMES[data.scope] : "") +
      (notSorted ? " (" + fmtInt(notSorted) + " not sorted by this model yet)" : "") + ".";
  }

  function tile(label, value, meta) {
    return el("div", { class: "tile" }, el("div", { class: "tile-label", text: label }), el("div", { class: "tile-value", text: value }), el("div", { class: "tile-meta", text: meta }));
  }

  function renderSummary(data) {
    const parts = showBody("summary");
    clear(parts.body);
    const counted = coverageCount(data, "counted");
    const total = coverageCount(data, "comments_in_table");
    const top = (data.top_requests || [])[0];
    const worst = (data.most_complained || [])[0];
    parts.body.append(
      tile("Comments analysed", counted === null ? "–" : fmtInt(counted), total === null ? "" : "of " + fmtInt(total) + " comments, sorted by " + data.model),
      tile("Top content request", top ? pretty(top.topic) : "None yet", top ? fmtInt(top.comments) + " comments · " + fmtInt(top.likes) + " likes" : "No fan has asked for a topic"),
      tile("Most complained-about video", worst ? (worst.video_title || worst.video_id) : "None yet", worst ? fmtInt(worst.complaints) + " of " + fmtInt(worst.comments) + " comments (" + fmtPercent(worst.complaint_pct) + ")" : "No complaints found"),
    );
  }

  function renderGroups(data) {
    const rows = data.group_counts || [];
    groupOrder = rows.map((row) => row.group);
    if (!rows.length) {
      showState("groups", "", "No sorted comments yet.");
      return;
    }
    showBody("groups");
    const counted = (data.coverage || []).find((row) => row.item === "counted");
    document.getElementById("groups-caption").textContent = counted ? fmtInt(counted.count) + " comments counted" : "";
    drawChart("groups-chart", {
      type: "bar",
      data: {
        labels: rows.map((row) => row.group),
        datasets: [
          { label: "Not mixed", data: rows.map((row) => row.not_mixed), backgroundColor: rows.map((row) => groupColor(row.group)), borderRadius: 4, borderSkipped: false },
          { label: "Mixed language", data: rows.map((row) => row.mixed), backgroundColor: rows.map((row) => groupColor(row.group) + "66"), borderColor: rows.map((row) => groupColor(row.group)), borderWidth: 1, borderRadius: 4, borderSkipped: false },
        ],
      },
      options: {
        indexAxis: "y",
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: (item) => item.dataset.label + ": " + fmtInt(item.parsed.x) } },
        },
        scales: {
          x: { ...axisStyle, stacked: true, ticks: { color: MUTED, callback: (value) => fmtInt(value) } },
          y: { stacked: true, grid: { display: false }, ticks: { color: MUTED } },
        },
      },
    });
    makeTable(
      document.getElementById("groups-table"),
      [
        { label: "Group", render: (row) => el("span", {}, dot(groupColor(row.group)), row.group) },
        { label: "Comments", render: (row) => fmtInt(row.count) },
        { label: "Mixed language", render: (row) => fmtInt(row.mixed) },
        { label: "Not mixed", render: (row) => fmtInt(row.not_mixed) },
        { label: "Share", render: (row) => fmtPercent(row.share_pct) },
      ],
      rows,
      "The paler part of each bar is the mixed-language comments.",
    );
  }

  // The fans' own words. Always set as plain text (textContent), never as HTML, so a comment cannot change the page.
  function renderTopComplaints(data) {
    const rows = data.top_complaints || [];
    if (!rows.length) {
      showState("top-complaints", "", "No complaints in these comments.");
      return;
    }
    showBody("top-complaints");
    const list = document.getElementById("top-complaints-list");
    clear(list);
    for (const row of rows) {
      const where = row.video_title || row.video_id || "No video named";
      list.append(el("li", { class: "quote" },
        el("blockquote", { text: row.text }),
        el("p", { class: "quote-meta", text: where + " · " + fmtInt(row.likes) + (row.likes === 1 ? " like" : " likes") })));
    }
  }

  // With two or more videos, compare them. With one video (most files) or none named (pasted comments), a chart of
  // one bar says nothing, so one line gives the complaint share instead. Every number comes from the backend.
  function renderComplaints(data) {
    const rows = data.complaints_per_video || [];
    const line = document.getElementById("complaints-line");
    const hint = document.getElementById("complaints-hint");
    const detail = document.getElementById("complaints-detail");
    if (rows.length < 2) {
      let share, count, total, where;
      if (rows.length === 1 && !coverageCount(data, "no_video_id")) {
        [share, count, total] = [rows[0].complaint_pct, rows[0].complaints, rows[0].comments];
        where = "of this video's comments are complaints";
      } else {
        const group = (data.group_counts || []).find((row) => row.group === data.complaint_group);
        total = coverageCount(data, "counted");
        if (!group || !total) {
          showState("complaints", "", "No comments to show yet.");
          return;
        }
        [share, count] = [group.share_pct, group.count];
        where = "of these comments are complaints";
      }
      showBody("complaints");
      detail.hidden = true;
      clear(line);
      line.append(el("strong", { text: fmtPercent(share) }), " " + where + " (" + fmtInt(count) + " of " + fmtInt(total) + ")",
        rows.length === 1 ? el("span", { class: "stat-where", text: rows[0].video_title || rows[0].video_id }) : null);
      line.hidden = false;
      hint.hidden = false;
      return;
    }
    showBody("complaints");
    line.hidden = true;
    hint.hidden = true;
    detail.hidden = false;
    const worst = new Set((data.most_complained || []).map((row) => row.video_id));
    drawChart("complaints-chart", {
      type: "bar",
      data: {
        labels: rows.map((row) => shorten(row.video_title || row.video_id, 26)),
        datasets: [{
          label: "Complaints, % of the video's comments",
          data: rows.map((row) => row.complaint_pct),
          backgroundColor: rows.map((row) => (worst.has(row.video_id) ? DANGER : IDLE_BAR)),
          borderRadius: 6,
        }],
      },
      options: {
        indexAxis: "y",
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (item) => fmtPercent(item.parsed.x) + " complaints" } } },
        scales: { x: { ...axisStyle, ticks: { color: MUTED, callback: (value) => value + "%" } }, y: { grid: { display: false }, ticks: { color: MUTED } } },
      },
    });
    makeTable(
      document.getElementById("complaints-table"),
      [
        { label: "Video", wrap: true, render: (row) => row.video_title || row.video_id },
        { label: "Comments", render: (row) => fmtInt(row.comments) },
        { label: "Complaints", render: (row) => fmtInt(row.complaints) },
        { label: "Share", render: (row) => fmtPercent(row.complaint_pct) },
      ],
      rows.map((row) => ({ ...row, _class: worst.has(row.video_id) ? "worst" : null })),
      "The most complained-about videos are in red.",
    );
    // A chart drawn while it was hidden has no size yet.
    if (charts["complaints-chart"]) charts["complaints-chart"].resize();
  }

  function lineDatasets(rows, colorFor, skip) {
    const keys = Object.keys(rows[0] || {}).filter((key) => key !== "period_start" && !skip.includes(key));
    return keys.map((key, index) => ({
      label: key,
      data: rows.map((row) => row[key]),
      borderColor: colorFor(key, index),
      backgroundColor: colorFor(key, index) + "22",
      tension: 0.3,
      pointRadius: rows.length > 24 ? 0 : 3,
      borderWidth: 2,
    }));
  }

  // "2026-06-01" shows as "Jun 1" on the axis. The tooltip still shows the full date, and the tables keep it too.
  function shortDate(label) {
    const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(label));
    if (!match) return label;
    return new Date(Number(match[1]), Number(match[2]) - 1, Number(match[3])).toLocaleDateString("en", { month: "short", day: "numeric" });
  }

  function lineOptions() {
    return {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom", labels: { color: MUTED, usePointStyle: true, boxWidth: 8, boxHeight: 8, padding: 14 } } },
      scales: {
        x: { ...axisStyle, grid: { display: false }, ticks: { color: MUTED, maxTicksLimit: 6, maxRotation: 0, autoSkip: true, callback(value) { return shortDate(this.getLabelForValue(value)); } } },
        y: { ...axisStyle, beginAtZero: true },
      },
    };
  }

  // colorFor(key, index) gives a series the same colour as in its chart (index counts the series, not the date column).
  function plainTable(id, rows, colorFor) {
    const keys = Object.keys(rows[0] || {});
    const series = keys.filter((key) => key !== "period_start");
    makeTable(
      document.getElementById(id),
      keys.map((key) => ({
        label: pretty(key),
        dot: colorFor && key !== "period_start" ? colorFor(key, series.indexOf(key)) : null,
        render: (row) => (typeof row[key] === "number" ? fmtInt(row[key]) : row[key]),
      })),
      rows,
    );
  }

  function renderTrends(data) {
    const trend = data.trend || [];
    const topics = data.topic_trend || [];
    if (!trend.length && !topics.length) {
      showState("trends", "", "No dated comments yet, so there is no trend to draw.");
      return;
    }
    showBody("trends");
    if (trend.length) {
      drawChart("trend-chart", {
        type: "line",
        data: { labels: trend.map((row) => row.period_start), datasets: lineDatasets(trend, (key) => groupColor(key), ["total"]) },
        options: lineOptions(),
      });
      plainTable("trend-table", trend, (key) => (key === "total" ? null : groupColor(key)));
    }
    if (topics.length) {
      drawChart("topic-chart", {
        type: "line",
        data: { labels: topics.map((row) => row.period_start), datasets: lineDatasets(topics, (key, index) => TOPIC_COLORS[index % TOPIC_COLORS.length], []) },
        options: lineOptions(),
      });
      plainTable("topic-table", topics, (key, index) => TOPIC_COLORS[index % TOPIC_COLORS.length]);
    }
  }

  function renderCoverage(data) {
    showBody("coverage");
    makeTable(
      document.getElementById("coverage-table"),
      [
        { label: "Item", render: (row) => pretty(row.item) },
        { label: "Comments", render: (row) => fmtInt(row.count) },
      ],
      data.coverage || [],
    );
  }

  function resultsQuery(model) {
    return new URLSearchParams({ model, period: $("#period-select").value, top_n: $("#topn-select").value, scope: $("#scope-select").value });
  }

  // When the chosen model has nothing sorted yet, another model may have (a set sorted with the smaller model,
  // then the page reloaded). Ask for the others once, so a person never sees "nothing sorted" over saved results.
  async function modelWithResults() {
    const current = $("#model-select").value;
    for (const option of $("#model-select").options) {
      if (option.value === current) continue;
      try {
        await api("/results?" + resultsQuery(option.value).toString());
        return option.value;
      } catch (problem) {
        if (problem.code === "offline") throw problem;
      }
    }
    return null;
  }

  async function fetchResults(quiet, triedOthers) {
    const query = resultsQuery($("#model-select").value);
    if (!quiet) allResultStates("loading", "Loading…");
    try {
      const data = await api("/results?" + query.toString());
      applyLabel(data);
      renderHero(data);
      renderGroups(data);
      renderComplaints(data);
      renderTopComplaints(data);
      renderTrends(data);
      renderCoverage(data);
      renderScope(data);
      renderSummary(data);
      showSteps(true);
    } catch (problem) {
      if (problem.code === "offline") throw problem;
      if (quiet) return; // a refresh while sorting never replaces what is shown with an error
      document.getElementById("results-scope").textContent = "";
      if (problem.code === "no_results" && !triedOthers) {
        const other = await modelWithResults();
        if (other) {
          $("#model-select").value = other;
          return fetchResults(false, true);
        }
      }
      for (const id of RESULT_SECTIONS) showProblem(id, problem, loadResults);
      // Only the two "nothing to show yet" cases get the guide; any other error keeps every section visible.
      if (problem.code === "no_results" || problem.code === "no_data_file") showSteps(false, problem.code);
      else showSteps(true);
    }
  }

  function loadResults() {
    return fetchResults(false);
  }

  // ---------- the creator brief ----------

  function renderReport(data) {
    lastReport = data;
    document.getElementById("download-button").hidden = false;
    const parts = showBody("report");
    clear(parts.body);
    const paper = el("div", { class: "paper" });
    let list = null;
    for (const raw of String(data.text).split("\n")) {
      const line = raw.trim();
      if (!line) {
        list = null;
        continue;
      }
      if (line.startsWith("- ")) {
        if (!list) {
          list = el("ul");
          paper.append(list);
        }
        list.append(el("li", { text: line.slice(2) }));
      } else {
        list = null;
        paper.append(el("h3", { text: line }));
      }
    }
    paper.append(el("p", { class: "check", text: data.check_note }));
    paper.append(el("p", { class: "check", text: "Sorted by " + data.model + ", written by " + data.writer_model + (data.cached ? " (saved copy)." : ".") }));
    if ((data.sources || []).length) {
      const table = el("table");
      makeTable(
        table,
        [
          { label: "Number", render: (row) => row.number },
          { label: "Table", render: (row) => pretty(row.table) },
          { label: "Where", wrap: true, render: (row) => row.where },
        ],
        data.sources,
      );
      paper.append(el("details", { class: "more" }, el("summary", { text: "Where each number came from (" + data.sources.length + ")" }), el("div", { class: "table-wrap" }, table)));
    }
    parts.body.append(paper);
  }

  async function writeReport() {
    const button = document.getElementById("report-button");
    button.setAttribute("aria-busy", "true");
    showState("report", "loading", "Writing the brief. The local model can take a minute or two.");
    const query = new URLSearchParams({
      model: $("#model-select").value,
      period: $("#period-select").value,
      top_n: $("#topn-select").value,
      scope: $("#scope-select").value,
    });
    // The brief is always written by a Gemma model: the one chosen for sorting, or the backend's default.
    if (GEMMA_MODELS.includes($("#sorter-select").value)) query.set("writer_model", $("#sorter-select").value);
    try {
      const data = await api("/report?" + query.toString());
      applyLabel(data);
      renderReport(data);
    } catch (problem) {
      showProblem("report", problem, writeReport);
    } finally {
      button.removeAttribute("aria-busy");
    }
  }

  // ---------- the scoreboard ----------

  function undefinedOr(value, format) {
    return value === null || value === undefined ? el("span", { class: "na", text: "undefined" }) : format(value);
  }

  function heatTable(model, groups, matrix) {
    let biggest = 0;
    for (const row of matrix) for (const value of row) biggest = Math.max(biggest, value);
    const table = el("table", { class: "heat" });
    const head = el("tr", {}, el("th", { text: "true ↓ / predicted →" }));
    for (const group of groups) head.append(el("th", { scope: "col", text: group }));
    table.append(el("thead", {}, head));
    const body = el("tbody");
    matrix.forEach((row, rowIndex) => {
      const tr = el("tr", {}, el("th", { scope: "row", text: groups[rowIndex] }));
      row.forEach((value) => {
        const cell = el("td", { text: String(value) });
        if (value > 0 && biggest > 0) cell.style.background = withAlpha(ACCENT, (0.15 + 0.7 * (value / biggest)).toFixed(2));
        if (value > 0 && biggest > 0 && value / biggest > 0.5) cell.style.color = ACCENT_INK;
        tr.append(cell);
      });
      body.append(tr);
    });
    table.append(body);
    return el("div", { class: "table-wrap" }, table);
  }

  function renderScores(data) {
    applyLabel(data);
    if (!data.available) {
      showState("scores", "", data.message);
      return;
    }
    const parts = showBody("scores");
    clear(parts.body);
    const human = data.human || {};
    parts.body.append(
      el("p", { class: "note", text: "Every model below is scored on the same " + fmtInt(data.n_scored) + " hand-labelled comments (" + fmtInt(data.n_labelled) + " have a valid label)." + (data.synthetic ? " This is synthetic data, so these are not real-world scores." : "") }),
    );
    if (human.agreement !== null && human.agreement !== undefined) {
      parts.body.append(el("p", { class: "legend" }, el("i"), "The gold line is how often the two human labellers agree (" + fmtShare(human.agreement) + ", kappa " + fmtNumber(human.kappa) + ", " + human.n + " comments)."));
    } else if (human.note) {
      parts.body.append(el("p", { class: "legend", text: "Human agreement: " + human.note + "." }));
    }
    const leaders = el("div", { class: "leaders" });
    for (const row of data.scores || []) {
      const fill = el("span", { class: "fill" });
      const track = el("div", { class: "track", role: "img", "aria-label": row.model + " accuracy " + fmtShare(row.accuracy) }, fill);
      if (human.agreement !== null && human.agreement !== undefined) {
        const marker = el("span", { class: "ceiling" });
        marker.style.left = Math.min(100, Number(human.agreement) * 100) + "%";
        track.append(marker);
      }
      requestAnimationFrame(() => { fill.style.width = (row.accuracy === null ? 0 : Math.min(100, Number(row.accuracy) * 100)) + "%"; });
      leaders.append(
        el("div", { class: "leader " + row.kind },
          el("div", { class: "who" }, row.model, el("small", { text: MODEL_KIND[row.kind] || row.kind })),
          track,
          el("div", { class: "nums" }, el("b", { text: fmtShare(row.accuracy) }), " accuracy · macro-F1 " + fmtShare(row.macro_f1) + " · kappa " + fmtNumber(row.kappa) + " · n=" + row.n_scored)),
      );
    }
    parts.body.append(leaders);

    const notScored = Object.entries(data.not_scored || {});
    if (notScored.length) {
      parts.body.append(el("p", { class: "note", text: notScored.map(([model, reason]) => model + ": not scored (" + reason + ")").join(" · ") }));
    }
    const warnings = [...(data.warnings || [])];
    for (const [kind, count] of Object.entries(data.problems || {})) warnings.push("Label problem “" + pretty(kind) + "”: " + count + " (left out of the affected score).");
    if (warnings.length) {
      const list = el("ul");
      for (const text of warnings) list.append(el("li", { text }));
      parts.body.append(el("div", { class: "warns" }, list));
    }

    const groupTables = el("div");
    (data.scores || []).filter((row) => row.kind !== "baseline").forEach((row, index) => {
      const rows = (data.per_group || []).filter((item) => item.model === row.model);
      const table = el("table");
      makeTable(
        table,
        [
          { label: "Group", render: (item) => el("span", {}, dot(groupColor(item.group)), item.group) },
          { label: "Precision", render: (item) => undefinedOr(item.precision, fmtShare) },
          { label: "Recall", render: (item) => undefinedOr(item.recall, fmtShare) },
          { label: "F1", render: (item) => undefinedOr(item.f1, fmtShare) },
          { label: "Labelled", render: (item) => item.support },
          { label: "Note", wrap: true, render: (item) => item.note },
        ],
        rows,
      );
      groupTables.append(el("details", { class: "more", open: index === 0 ? "" : null }, el("summary", { text: "Per-group results: " + row.model }), el("div", { class: "table-wrap" }, table)));
    });
    parts.body.append(groupTables);

    const matrices = el("div");
    for (const item of data.confusion || []) {
      if (item.model.indexOf("baseline") >= 0) continue;
      matrices.append(el("details", { class: "more" }, el("summary", { text: "Confusion matrix: " + item.model }), heatTable(item.model, data.groups || [], item.rows), el("p", { class: "heat-note", text: "Each row is the true group. Brighter cells hold more comments." })));
    }
    parts.body.append(matrices);

    const coverage = el("table");
    makeTable(
      coverage,
      [
        { label: "Model" },
        { label: "Predictions found", render: (item) => fmtInt(item.predictions_found) },
        { label: "Labelled comments covered", render: (item) => fmtInt(item.labelled_covered) },
        { label: "In the shared set", render: (item) => fmtInt(item.in_shared_set) },
      ].map((column) => (column.render ? column : { ...column, render: (item) => item.model })),
      data.coverage || [],
    );
    parts.body.append(el("details", { class: "more" }, el("summary", { text: "How many comments each model covered" }), el("div", { class: "table-wrap" }, coverage)));
  }

  async function loadScores() {
    showState("scores", "loading", "Loading…");
    try {
      renderScores(await api("/score"));
    } catch (problem) {
      if (problem.code === "offline") throw problem;
      showProblem("scores", problem, loadScores);
    }
  }

  // ---------- is the AI model ready? ----------

  function setScopeOptions(labelsSet) {
    const select = document.getElementById("scope-select");
    const wanted = labelsSet ? [...SCOPES, LABELLED_SCOPE] : SCOPES;
    const chosen = select.value;
    clear(select);
    for (const scope of wanted) {
      const option = el("option", { value: scope.value, text: scope.label });
      if (scope.value === chosen) option.selected = true;
      select.append(option);
    }
  }

  function setAmountOptions(labelsSet) {
    setScopeOptions(labelsSet);
    const select = document.getElementById("amount-select");
    const wanted = labelsSet ? [...AMOUNTS, LABELLED_AMOUNT] : AMOUNTS;
    const chosen = select.value;
    clear(select);
    for (const amount of wanted) {
      const option = el("option", { value: amount.value, text: amount.label });
      if (amount.value === chosen) option.selected = true;
      select.append(option);
    }
  }

  function renderModelStatus(status) {
    const pill = document.getElementById("model-status");
    const note = document.getElementById("model-note");
    applyLabel(status);
    const sorter = status.default_sort_model || status.default_model;
    if (status.can_sort) {
      pill.textContent = "Sorter ready: " + sorter;
      pill.className = "pill ok";
      // logreg sorts without the AI model, but the brief still needs it: say so when it is off.
      note.textContent = status.message;
      note.hidden = status.brief_ready !== false;
    } else {
      pill.textContent = "Sorter not ready";
      pill.className = "pill bad";
      note.textContent = status.message + " Showing saved results still works.";
      note.hidden = false;
    }
    setAmountOptions(status.labels_file_set);
  }

  async function loadModelStatus() {
    try {
      renderModelStatus(await api("/status"));
    } catch (problem) {
      if (problem.code === "offline") throw problem;
      const pill = document.getElementById("model-status");
      pill.textContent = "Sorter: unknown";
      pill.className = "pill";
    }
  }

  // ---------- sorting ----------

  function sortUi(status) {
    const wrap = document.getElementById("sort-progress");
    const fill = document.getElementById("sort-progress-fill");
    const text = document.getElementById("sort-progress-text");
    const button = document.getElementById("sort-button");
    if (status.state === "running") {
      wrap.hidden = false;
      fill.style.width = (status.total ? Math.min(100, (status.processed / status.total) * 100) : 0) + "%";
      text.textContent = "Sorting with " + status.model + ": " + fmtInt(status.processed) + " of " + fmtInt(status.total) + " comments. The numbers below update as it goes.";
      button.setAttribute("aria-busy", "true");
    } else {
      button.removeAttribute("aria-busy");
      if (status.state === "failed") {
        wrap.hidden = false;
        fill.style.width = "0";
        text.textContent = "The sort stopped: " + (status.error_message || "unknown problem") + " Answers already saved are kept.";
      } else {
        wrap.hidden = true;
      }
    }
  }

  async function pollSort() {
    clearTimeout(sortTimer);
    try {
      const status = await api("/sort/status");
      applyLabel(status);
      sortUi(status);
      if (status.state === "running") {
        sortTimer = setTimeout(pollSort, 1000);
        pollsSinceRefresh += 1;
        if (pollsSinceRefresh >= LIVE_REFRESH_EVERY && status.processed > 0) {
          pollsSinceRefresh = 0;
          await fetchResults(true);
        }
      } else if (status.state === "done") {
        pollsSinceRefresh = 0;
        await refreshResultsAndScores();
      }
    } catch (problem) {
      setBackend(false, "Backend not running");
    }
  }

  // "Show results from" is under Advanced, so a sort always switches the results to the model that is sorting.
  // Otherwise a person who picked the smaller model would still be looking at the other model's empty results.
  function showResultsFrom(model) {
    const select = $("#model-select");
    if ([...select.options].some((option) => option.value === model)) select.value = model;
  }

  // A sort of "a sample of 300" shows that same sample, so what you asked to sort is what you see.
  function showResultsFor(scope) {
    const select = $("#scope-select");
    if ([...select.options].some((option) => option.value === scope)) select.value = scope;
  }

  async function startSort() {
    const model = $("#sorter-select").value;
    const amount = [...AMOUNTS, LABELLED_AMOUNT].find((item) => item.value === $("#amount-select").value) || AMOUNTS[0];
    pollsSinceRefresh = 0;
    try {
      const request = Object.assign({ model }, amount.body);
      const status = await api("/sort", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
      showResultsFrom(model);
      showResultsFor(amount.value);
      fetchResults(true); // show the chosen comments now, not only when the sort finishes
      sortUi(status);
      sortTimer = setTimeout(pollSort, 800);
    } catch (problem) {
      if (problem.code === "sort_running") {
        pollSort();
        return;
      }
      sortUi({ state: "failed", error_message: problem.message });
      if (problem.code === "offline") setBackend(false, "Backend not running");
    }
  }

  // ---------- comment sets: choose, add, delete ----------

  function say(id, kind, message) {
    const box = document.getElementById(id);
    box.className = message ? "state " + kind : "state";
    box.textContent = message || "";
  }

  function resetReport() {
    lastReport = null;
    document.getElementById("download-button").hidden = true;
    showState("report", "", "Click “Write the brief” to turn the counted numbers into a short report.");
  }

  function renderDatasets(data) {
    datasetList = data.datasets || [];
    const select = document.getElementById("set-select");
    clear(select);
    for (const item of datasetList) {
      const made = item.synthetic && item.kind !== "demo" ? " (made up)" : "";
      const size = item.comments ? " · " + fmtInt(item.comments) + " comments" : "";
      const option = el("option", { value: item.id, text: item.name + made + size });
      if (item.id === data.active) option.selected = true;
      select.append(option);
    }
    document.getElementById("set-delete").hidden = data.active === "demo";
    const open = datasetList.find((item) => item.id === data.active);
    document.getElementById("start-brief").textContent = open ? open.name + (open.comments ? " · " + fmtInt(open.comments) + " comments" : "") : "";
  }

  async function loadDatasets() {
    try {
      renderDatasets(await api("/datasets"));
    } catch (problem) {
      if (problem.code === "offline") throw problem;
    }
  }

  async function switchSet() {
    const id = $("#set-select").value;
    say("set-state", "", "");
    try {
      renderDatasets(await api("/datasets/" + encodeURIComponent(id) + "/activate", { method: "POST" }));
      $("#scope-select").value = "all";
      resetReport();
      await refreshAll();
    } catch (problem) {
      say("set-state", "error", problem.message);
      await loadDatasets();
    }
  }

  async function deleteSet() {
    const current = datasetList.find((item) => item.active);
    if (!current || current.kind === "demo") return;
    const question = "Delete “" + current.name + "”? Its comments and results are removed from this computer. This cannot be undone.";
    if (!window.confirm(question)) return;
    try {
      renderDatasets(await api("/datasets/" + encodeURIComponent(current.id), { method: "DELETE" }));
      resetReport();
      say("set-state", "", "Deleted “" + current.name + "”.");
      await refreshAll();
    } catch (problem) {
      say("set-state", "error", problem.message);
    }
  }

  function addReady() {
    const chosen = document.querySelector('input[name="realness"]:checked');
    const hasText = $("#paste-box").value.trim().length > 0;
    document.getElementById("add-button").disabled = busyAdd || !chosen || !(pickedFile || hasText);
    // Say why the button is off, so it never just looks broken.
    let hint = "";
    if (!chosen && !(pickedFile || hasText)) hint = "Choose real or made-up, then drop a file or paste comments.";
    else if (!chosen) hint = "Choose whether these comments are real or made-up.";
    else if (!(pickedFile || hasText)) hint = "Drop a file or paste some comments.";
    document.getElementById("add-hint").textContent = hint;
  }

  function pickFile(file) {
    pickedFile = file || null;
    document.getElementById("file-name").textContent = file ? file.name + " · " + Math.max(1, Math.round(file.size / 1024)) + " KB" : "";
    if (file) $("#paste-box").value = "";
    if (!file) $("#file-input").value = "";
    addReady();
  }

  function leftOut(cleaning) {
    const kinds = [
      ["dropped_duplicates", "duplicates"],
      ["dropped_empty", "empty"],
      ["dropped_emoji_only", "emoji-only"],
      ["skipped_page_lines", "page labels such as Reply"],
    ];
    const parts = kinds.filter(([key]) => cleaning[key]).map(([key, label]) => fmtInt(cleaning[key]) + " " + label);
    return parts.length ? " Left out: " + parts.join(", ") + "." : "";
  }

  async function addComments() {
    const chosen = document.querySelector('input[name="realness"]:checked');
    if (!chosen || busyAdd) return;
    const synthetic = chosen.value === "synthetic";
    busyAdd = true;
    addReady();
    say("add-state", "loading", "Adding your comments…");
    try {
      let result;
      if (pickedFile) {
        const query = new URLSearchParams({ name: pickedFile.name, synthetic: String(synthetic) });
        result = await api("/upload?" + query.toString(), { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: pickedFile });
      } else {
        result = await api("/paste", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("#paste-box").value, synthetic }) });
      }
      const added = result.dataset;
      renderDatasets({ active: added.id, datasets: result.datasets });
      pickFile(null);
      $("#paste-box").value = "";
      resetReport();
      say("add-state", "", "Added “" + added.name + "”: " + fmtInt(added.comments) + " comments kept." + leftOut(result.cleaning) + " Now choose how many and press Sort my comments.");
      await refreshAll();
    } catch (problem) {
      say("add-state", "error", problem.message);
    } finally {
      busyAdd = false;
      addReady();
    }
  }

  function downloadBrief() {
    if (!lastReport) return;
    const current = datasetList.find((item) => item.active);
    const lines = ["# FanVoice brief", ""];
    if (lastReport.synthetic) lines.push("> " + (lastReport.banner || "Synthetic data: not real-world results."), "");
    if (current) lines.push("Comments: " + current.name + (SCOPE_NAMES[lastReport.scope] ? ", " + SCOPE_NAMES[lastReport.scope] : ""), "");
    for (const raw of String(lastReport.text).split("\n")) {
      const line = raw.trim();
      lines.push(!line || line.startsWith("- ") ? line : "## " + line);
    }
    lines.push("", "---", "", lastReport.check_note, "", "Sorted by " + lastReport.model + ", written by " + lastReport.writer_model + ".");
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = el("a", { href: url, download: "fanvoice-brief.md" });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function wireAdding() {
    const zone = document.getElementById("drop-zone");
    for (const name of ["dragenter", "dragover"]) {
      zone.addEventListener(name, (event) => {
        event.preventDefault();
        zone.classList.add("over");
      });
    }
    for (const name of ["dragleave", "drop"]) {
      zone.addEventListener(name, (event) => {
        event.preventDefault();
        zone.classList.remove("over");
      });
    }
    zone.addEventListener("drop", (event) => {
      const file = event.dataTransfer && event.dataTransfer.files ? event.dataTransfer.files[0] : null;
      if (file) pickFile(file);
    });
    document.getElementById("file-input").addEventListener("change", (event) => pickFile(event.target.files[0]));
    document.getElementById("paste-box").addEventListener("input", () => {
      if ($("#paste-box").value && pickedFile) pickFile(null);
      addReady();
    });
    for (const radio of document.querySelectorAll('input[name="realness"]')) radio.addEventListener("change", addReady);
    document.getElementById("add-button").addEventListener("click", addComments);
    document.getElementById("set-select").addEventListener("change", switchSet);
    document.getElementById("set-delete").addEventListener("click", deleteSet);
    document.getElementById("download-button").addEventListener("click", downloadBrief);
  }

  // ---------- starting up ----------

  async function refreshResultsAndScores() {
    const outcomes = await Promise.allSettled([loadResults(), loadScores()]);
    if (outcomes.some((outcome) => outcome.status === "rejected" && outcome.reason && outcome.reason.code === "offline")) {
      goOffline();
    }
  }

  function goOffline() {
    setBackend(false, "Backend not running");
    document.getElementById("model-status").textContent = "Sorter: unknown";
    document.getElementById("model-status").className = "pill";
    allResultStates("error", "The backend is not running.");
    showState("scores", "error", "The backend is not running.");
    showState("report", "error", "The backend is not running.");
    clearTimeout(retryTimer);
    retryTimer = setTimeout(refreshAll, 8000);
  }

  async function refreshAll() {
    if (busyRefresh) return;
    busyRefresh = true;
    clearTimeout(retryTimer);
    try {
      const status = await api("/sort/status");
      setBackend(true, "Backend connected");
      applyLabel(status);
      sortUi(status);
      if (status.state === "running") sortTimer = setTimeout(pollSort, 1000);
      await Promise.all([loadModelStatus(), loadDatasets(), refreshResultsAndScores()]);
    } catch (problem) {
      if (problem.code === "offline") goOffline();
      else setBackend(false, problem.message);
    } finally {
      busyRefresh = false;
    }
  }

  function showSorterNote() {
    document.getElementById("sorter-note").textContent = SORTER_NOTES[$("#sorter-select").value] || "";
  }

  function fillSelect(select, values, selected) {
    for (const value of values) {
      const option = el("option", { value, text: value });
      if (value === selected) option.selected = true;
      select.append(option);
    }
  }

  function start() {
    loadTheme();
    // The computer's light or dark setting can change while the page is open: read the colours again and redraw.
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      loadTheme();
      refreshAll();
    });
    fillSelect($("#model-select"), RESULT_MODELS, RESULT_MODELS[0]);
    fillSelect($("#sorter-select"), SORT_MODELS, SORT_MODELS[0]);
    showSorterNote();
    $("#sorter-select").addEventListener("change", showSorterNote);
    setAmountOptions(false);
    for (const id of ["model-select", "period-select", "topn-select", "scope-select"]) {
      document.getElementById(id).addEventListener("change", () => {
        // A brief written for other comments no longer matches what is on screen.
        if (id === "scope-select") resetReport();
        loadResults().catch(goOffline);
      });
    }
    document.getElementById("refresh-button").addEventListener("click", refreshAll);
    document.getElementById("sort-button").addEventListener("click", startSort);
    document.getElementById("report-button").addEventListener("click", writeReport);
    wireTabs();
    wireAdding();
    addReady();
    showState("report", "", "Click “Write the brief” to turn the counted numbers into a short report.");
    refreshAll();
  }

  start();
})();
