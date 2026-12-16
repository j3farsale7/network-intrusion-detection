// Dashboard client. Live mode streams scored flows from the Python server over
// Server-Sent Events; replay mode (static hosting) plays web/replay.json.
"use strict";

const CLASSES = ["normal", "dos", "probe", "r2l", "u2r"];
const F = { idx: 0, proto: 1, service: 2, flag: 3, duration: 4, src: 5, dst: 6,
            attack: 7, truth: 8, pred: 9, score: 10, topAttack: 11 };
const WINDOW = 60;          // seconds shown in the traffic chart
const FEED_ROWS = 200;
const BINS = 20;

const state = {
  mode: null, info: null, playing: true, speed: 50, threshold: 0.5,
  flows: [],                // every flow seen: row array plus arrival second
  seconds: new Map(),       // second -> [passed, alerted]
  replayRows: null, replayPos: 0, nextIndex: 0, source: null, timer: null,
  dirty: true, startedAt: performance.now(),
};

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmtPct = (x) => (Number.isFinite(x) ? (100 * x).toFixed(1) + "%" : "-");
const fmtInt = (x) => x.toLocaleString("en-US");
const nowSecond = () => Math.floor((performance.now() - state.startedAt) / 1000);

// ---------------------------------------------------------------- data in
function ingest(rows) {
  const sec = nowSecond();
  for (const row of rows) {
    state.flows.push({ row, sec });
  }
  state.dirty = true;
}

async function start() {
  try {
    const res = await fetch("api/info", { cache: "no-store" });
    if (!res.ok) throw new Error("no server");
    state.info = await res.json();
    state.mode = "live";
    openStream();
  } catch (_) {
    try {
      const res = await fetch("replay.json", { cache: "no-store" });
      const data = await res.json();
      state.info = data.info;
      state.replayRows = data.rows;
      state.mode = "replay";
      startReplay();
    } catch (err) {
      setBadge("error", "no data");
      $("source").textContent = "Could not reach the server or load replay.json. Run: make serve";
      return;
    }
  }
  setBadge(state.mode, state.mode === "live" ? "live" : "replay");
  $("source").textContent = state.mode === "live"
    ? `Live: ${state.info.trees}-tree forest scoring ${fmtInt(state.info.flows)} KDDTest+ flows in a loop.`
    : `Replay: ${fmtInt(state.replayRows.length)} flows scored offline by the ${state.info.trees}-tree forest, played in a loop.`;
  requestAnimationFrame(frame);
  if (state.mode === "live") setInterval(refreshInfo, 2000);
}

function openStream() {
  if (state.source) state.source.close();
  if (!state.playing) return;
  const url = `api/stream?speed=${state.speed}&start=${state.nextIndex}`;
  state.source = new EventSource(url);
  state.source.onmessage = (ev) => {
    const rows = JSON.parse(ev.data);
    if (rows.length) state.nextIndex = (rows[rows.length - 1][F.idx] + 1) % state.info.flows;
    ingest(rows);
  };
  state.source.onerror = () => setBadge("error", "disconnected");
  state.source.onopen = () => setBadge("live", "live");
}

function startReplay() {
  clearInterval(state.timer);
  let owed = 0;
  state.timer = setInterval(() => {
    if (!state.playing) return;
    owed += state.speed / 10;
    const n = Math.floor(owed);
    owed -= n;
    const out = [];
    for (let i = 0; i < n; i++) {
      out.push(state.replayRows[state.replayPos]);
      state.replayPos = (state.replayPos + 1) % state.replayRows.length;
    }
    if (out.length) ingest(out);
  }, 100);
}

async function refreshInfo() {
  try {
    const info = await (await fetch("api/info", { cache: "no-store" })).json();
    state.info.batch_ms = info.batch_ms;
    state.info.batch_flows = info.batch_flows;
    state.dirty = true;
  } catch (_) { /* server gone, the badge already says so */ }
}

function setBadge(kind, text) {
  const b = $("mode");
  b.className = "badge " + kind;
  b.textContent = text;
}

// ---------------------------------------------------------------- controls
$("play").addEventListener("click", () => {
  state.playing = !state.playing;
  $("play").textContent = state.playing ? "Pause" : "Play";
  $("play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
  if (state.mode === "live") {
    if (state.playing) openStream(); else if (state.source) state.source.close();
  }
});
$("speed").addEventListener("change", (e) => {
  state.speed = Number(e.target.value);
  if (state.mode === "live") openStream();
});
$("threshold").addEventListener("input", (e) => {
  state.threshold = Number(e.target.value);
  $("threshold-value").textContent = state.threshold.toFixed(2);
  state.dirty = true;
});
$("show-missed").addEventListener("change", () => { state.dirty = true; });

// ---------------------------------------------------------------- tooltip
const tip = $("tip");
function showTip(ev, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  const r = tip.getBoundingClientRect();
  if (x + r.width > window.innerWidth) x = ev.clientX - r.width - pad;
  if (y + r.height > window.innerHeight) y = ev.clientY - r.height - pad;
  tip.style.left = x + "px";
  tip.style.top = y + "px";
}
function hideTip() { tip.hidden = true; }
function hover(el, html) {
  el.addEventListener("mousemove", (ev) => showTip(ev, html()));
  el.addEventListener("mouseleave", hideTip);
}

// ---------------------------------------------------------------- svg helpers
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function clear(svg) {
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const { width, height } = svg.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  return { w: width, h: height };
}
function niceMax(v) {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 5, 10]) if (m * p >= v) return Math.max(5, m * p);
  return Math.max(5, 10 * p);
}
// Bar with rounded data end, square at the baseline.
function barPath(x, y, w, h, r, horizontal) {
  r = Math.max(0, Math.min(r, (horizontal ? h : w) / 2, horizontal ? w : h));
  if (horizontal) {
    return `M${x},${y}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${h - 2 * r}a${r},${r} 0 0 1 ${-r},${r}h${-(w - r)}z`;
  }
  return `M${x},${y + h}v${-(h - r)}a${r},${r} 0 0 1 ${r},${-r}h${w - 2 * r}a${r},${r} 0 0 1 ${r},${r}v${h - r}z`;
}

// ---------------------------------------------------------------- render
function isAlert(row) { return row[F.score] >= state.threshold; }

function frame() {
  if (state.dirty) {
    state.dirty = false;
    render();
  }
  requestAnimationFrame(frame);
}
setInterval(() => { state.dirty = true; }, 1000);   // keep the time axis moving

function render() {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  const cm = CLASSES.map(() => CLASSES.map(() => 0));
  const cats = [0, 0, 0, 0, 0];
  const histN = new Array(BINS).fill(0), histA = new Array(BINS).fill(0);
  const perSec = new Map();
  const now = nowSecond();
  for (const { row, sec } of state.flows) {
    const attack = row[F.truth] !== 0;
    const alert = isAlert(row);
    if (attack && alert) tp++; else if (attack) fn++; else if (alert) fp++; else tn++;
    cm[row[F.truth]][row[F.pred]]++;
    if (alert) cats[row[F.pred] !== 0 ? row[F.pred] : row[F.topAttack]]++;
    const b = Math.min(BINS - 1, Math.floor(row[F.score] * BINS));
    (attack ? histA : histN)[b]++;
    if (sec > now - WINDOW) {
      const s = perSec.get(sec) || [0, 0];
      s[alert ? 1 : 0]++;
      perSec.set(sec, s);
    }
  }
  const n = state.flows.length;
  $("k-flows").textContent = fmtInt(n);
  $("k-alerts").textContent = fmtInt(tp + fp);
  $("k-dr").textContent = fmtPct(tp / (tp + fn));
  $("k-far").textContent = fmtPct(fp / (fp + tn));
  $("k-prec").textContent = fmtPct(tp / (tp + fp));
  const info = state.info || {};
  if (state.mode === "live" && info.batch_ms) {
    $("k-lat").textContent = info.batch_ms.toFixed(1) + " ms";
    $("k-lat-hint").textContent = `per batch of ${info.batch_flows.toFixed(0)} flows, server side`;
  } else {
    $("k-lat").textContent = state.mode === "replay" ? "offline" : "-";
    $("k-lat-hint").textContent = state.mode === "replay" ? "scores were computed in advance" : "per batch, server side";
  }

  drawTraffic(perSec, now);
  drawHist(histN, histA);
  drawCats(cats);
  drawCM(cm);
  drawFeed();
}

function drawTraffic(perSec, now) {
  const svg = $("traffic");
  const { w, h } = clear(svg);
  const m = { l: 44, r: 12, t: 10, b: 24 };
  const iw = w - m.l - m.r, ih = h - m.t - m.b;
  let max = 0;
  for (const [, v] of perSec) max = Math.max(max, v[0] + v[1]);
  const ymax = niceMax(max);
  for (let i = 0; i <= 5; i++) {
    const y = m.t + ih - (ih * i) / 5;
    el("line", { x1: m.l, x2: m.l + iw, y1: y, y2: y, class: i ? "grid-line" : "axis" }, svg);
    el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end" }, svg).textContent = fmtInt(Math.round((ymax * i) / 5));
  }
  el("text", { x: m.l, y: h - 6 }, svg).textContent = "60 s ago";
  el("text", { x: m.l + iw, y: h - 6, "text-anchor": "end" }, svg).textContent = "now";
  const slot = iw / WINDOW, bw = Math.max(1, slot - 2);
  const pass = css("--pass"), alert = css("--alert");
  for (let k = 0; k < WINDOW; k++) {
    const sec = now - WINDOW + 1 + k;
    const v = perSec.get(sec);
    if (!v) continue;
    const x = m.l + k * slot + 1;
    const hp = (ih * v[0]) / ymax, ha = (ih * v[1]) / ymax;
    const base = m.t + ih;
    // Stack: passed at the bottom, alerts on top with a 2px surface gap.
    if (hp > 0) el("path", { d: barPath(x, base - hp, bw, hp, ha > 0 ? 0 : 3, false), fill: pass }, svg);
    if (ha > 0) el("path", { d: barPath(x, base - hp - ha - (hp > 0 ? 2 : 0), bw, ha, 3, false), fill: alert }, svg);
    const hit = el("rect", { x: m.l + k * slot, y: m.t, width: slot, height: ih, fill: "transparent" }, svg);
    const ago = now - sec;
    hover(hit, () => `${ago === 0 ? "this second" : ago + " s ago"}<br>Passed <b>${v[0]}</b><br>Alerts <b>${v[1]}</b>`);
  }
}

function drawHist(histN, histA) {
  const svg = $("hist");
  const { w, h } = clear(svg);
  const m = { l: 44, r: 12, t: 10, b: 40 };
  const iw = w - m.l - m.r, ih = h - m.t - m.b;
  const ymax = niceMax(Math.max(1, ...histN, ...histA));
  for (let i = 0; i <= 5; i++) {
    const y = m.t + ih - (ih * i) / 5;
    el("line", { x1: m.l, x2: m.l + iw, y1: y, y2: y, class: i ? "grid-line" : "axis" }, svg);
    el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end" }, svg).textContent = fmtInt(Math.round((ymax * i) / 5));
  }
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    el("text", { x: m.l + t * iw, y: m.t + ih + 16, "text-anchor": "middle" }, svg).textContent = t.toFixed(2);
  }
  el("text", { x: m.l + iw / 2, y: h - 4, "text-anchor": "middle" }, svg).textContent = "attack score (1 minus P(normal))";
  const slot = iw / BINS, bw = Math.max(1, (slot - 4) / 2);
  const cN = css("--pass"), cA = css("--alert");
  for (let b = 0; b < BINS; b++) {
    const x = m.l + b * slot + 1;
    const hn = (ih * histN[b]) / ymax, ha = (ih * histA[b]) / ymax;
    if (hn > 0) el("path", { d: barPath(x, m.t + ih - hn, bw, hn, 3, false), fill: cN }, svg);
    if (ha > 0) el("path", { d: barPath(x + bw + 2, m.t + ih - ha, bw, ha, 3, false), fill: cA }, svg);
    const hit = el("rect", { x: m.l + b * slot, y: m.t, width: slot, height: ih, fill: "transparent" }, svg);
    const lo = (b / BINS).toFixed(2), hi = ((b + 1) / BINS).toFixed(2);
    hover(hit, () => `Score ${lo} to ${hi}<br>Truly normal <b>${fmtInt(histN[b])}</b><br>Truly attack <b>${fmtInt(histA[b])}</b>`);
  }
  const tx = m.l + state.threshold * iw;
  el("line", { x1: tx, x2: tx, y1: m.t, y2: m.t + ih, class: "thr" }, svg);
  el("text", { x: tx + 4, y: m.t + 10, class: "value-label" }, svg).textContent = `threshold ${state.threshold.toFixed(2)}`;
}

function drawCats(cats) {
  const svg = $("cats");
  const { w, h } = clear(svg);
  const m = { l: 56, r: 56, t: 10, b: 10 };
  const iw = w - m.l - m.r, ih = h - m.t - m.b;
  const rows = [1, 2, 3, 4];
  const max = Math.max(1, ...rows.map((c) => cats[c]));
  const total = rows.reduce((s, c) => s + cats[c], 0);
  const slot = ih / rows.length, bh = Math.min(28, slot - 10);
  rows.forEach((c, i) => {
    const y = m.t + i * slot + (slot - bh) / 2;
    const bw = (iw * cats[c]) / max;
    el("text", { x: m.l - 8, y: y + bh / 2 + 4, "text-anchor": "end" }, svg).textContent = CLASSES[c];
    if (bw > 0) el("path", { d: barPath(m.l, y, bw, bh, 4, true), fill: css("--c-" + CLASSES[c]) }, svg);
    el("text", { x: m.l + bw + 6, y: y + bh / 2 + 4, class: "value-label" }, svg).textContent = fmtInt(cats[c]);
    const hit = el("rect", { x: 0, y: m.t + i * slot, width: w, height: slot, fill: "transparent" }, svg);
    hover(hit, () => `${CLASSES[c]}: <b>${fmtInt(cats[c])}</b> alerts (${fmtPct(total ? cats[c] / total : NaN)})`);
  });
  el("line", { x1: m.l, x2: m.l, y1: m.t, y2: m.t + ih, class: "axis" }, svg);
}

function mix(a, b, t) {
  const p = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return "rgb(" + x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",") + ")";
}

function drawCM(cm) {
  const table = $("cm");
  const c0 = css("--cm-0"), c1 = css("--cm-1");
  let html = "<thead><tr><th>true / pred</th>" + CLASSES.map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
  cm.forEach((row, i) => {
    const total = row.reduce((s, v) => s + v, 0);
    html += `<tr><th>${CLASSES[i]}</th>`;
    row.forEach((v, j) => {
      const share = total ? v / total : 0;
      const ink = share > 0.55 ? "#ffffff" : "var(--ink)";
      html += `<td data-i="${i}" data-j="${j}" style="background:${mix(c0, c1, share)};color:${ink}">${fmtInt(v)}</td>`;
    });
    html += "</tr>";
  });
  table.innerHTML = html + "</tbody>";
  table.querySelectorAll("td").forEach((td) => {
    const i = +td.dataset.i, j = +td.dataset.j;
    const total = cm[i].reduce((s, v) => s + v, 0);
    hover(td, () => `True <b>${CLASSES[i]}</b>, predicted <b>${CLASSES[j]}</b><br>${fmtInt(cm[i][j])} flows (${fmtPct(total ? cm[i][j] / total : NaN)} of row)`);
  });
}

let lastFeedTop = -1;
function drawFeed() {
  const showMissed = $("show-missed").checked;
  const out = [];
  for (let i = state.flows.length - 1; i >= 0 && out.length < FEED_ROWS; i--) {
    const row = state.flows[i].row;
    const alert = isAlert(row), attack = row[F.truth] !== 0;
    if (alert || (showMissed && attack)) out.push(row);
  }
  const top = out.length ? out[0][F.idx] : -1;
  const body = $("feed");
  body.innerHTML = out.map((r, k) => {
    const alert = isAlert(r), attack = r[F.truth] !== 0;
    const cat = r[F.pred] !== 0 ? r[F.pred] : r[F.topAttack];
    const verdict = alert ? (attack ? ["tp", "True positive"] : ["fp", "False alarm"]) : ["fn", "Missed"];
    const fresh = k === 0 && top !== lastFeedTop ? ' class="fresh"' : "";
    return `<tr${fresh}><td>#${r[F.idx]}</td><td>${r[F.proto]}</td><td>${r[F.service]}</td><td>${r[F.flag]}</td>` +
      `<td class="num">${fmtInt(r[F.duration])}</td><td class="num">${fmtInt(r[F.src])}</td><td class="num">${fmtInt(r[F.dst])}</td>` +
      `<td>${alert ? `<span class="cat" style="--dot:var(--c-${CLASSES[cat]})">${CLASSES[cat]}</span>` : "normal"}</td>` +
      `<td class="num">${r[F.score].toFixed(2)}</td><td>${r[F.attack]}</td>` +
      `<td class="verdict ${verdict[0]}">${verdict[1]}</td></tr>`;
  }).join("");
  lastFeedTop = top;
}

window.addEventListener("resize", () => { state.dirty = true; });
start();
