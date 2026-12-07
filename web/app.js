"use strict";

const element = id => document.getElementById(id);
const text = value => typeof value === "string" ? value.trim() : "";
const hasNumber = value => typeof value === "number" && Number.isFinite(value);
const list = value => Array.isArray(value) ? value.filter(row => row && typeof row === "object") : [];
const numberFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const modeLabels = {
  researching: "Researching",
  waiting: "Waiting",
  paused: "Paused",
  cooldown: "On hold",
  complete: "Complete",
  offline: "Offline",
};
const eventLabels = {
  search: "Search",
  hypothesis: "Prediction",
  note: "Note",
  test: "Check",
  review: "AI",
  guard: "Safety",
  system: "Worker",
};
const pages = ["overview", "journal", "proposals", "knowledge", "papers", "checks", "results", "learning", "system"];
const timeFormat = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });
const listSnapshots = new Map();
const plotStates = new Map();
const visiblePlots = new Set();
const checkHistory = new Map();
const lessonEdits = new Map();
const checkNames = {
  gravity_clock: "Gravity and clock rates",
  velocity_clock: "Speed and clock rates",
  causality_check: "Flat-spacetime causality",
  round_trip_clock: "Round-trip clock comparison",
  orbit_clock: "Orbital clock offset",
  target_clock_offset: "Speed for a target clock lag",
  eccentric_orbit_clock: "Clock offset in an elliptical orbit",
};
const pollDelay = 3_000;

let snapshot = null;
let lastRead = null;
let connected = false;
let readInFlight = null;
let pollTimer;
let actionPending = false;
let toolPending = false;
let toolSignature = null;
let toolCatalog = [];
let toolInputs = new Map();
let reviewableChecks = [];
let reviewPending = false;
let lessonPending = false;
let activeView = "overview";
let archiveOffset = 0;
let archivePage = null;
let archiveRequest = null;
let plotInFlight = false;
let checksPending = false;
let earlierChecksRemain = true;
const plotObserver = typeof IntersectionObserver === "function" ? new IntersectionObserver(entries => {
  for (const entry of entries) {
    const id = Number(entry.target.dataset.check);
    if (entry.isIntersecting) visiblePlots.add(id);
    else visiblePlots.delete(id);
  }
  requestVisibleFigure();
}, { rootMargin: "240px 0px" }) : null;

function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function write(id, value) {
  setText(element(id), value);
}

function create(tag, className, content = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = content;
  return node;
}

// ---------------------------------------------------------------------------------------------------------
// Readable mathematics. The lab writes formulas in program syntax (tau = t*sqrt(1 - v**2/c**2), 1.34e+113).
// These helpers parse that syntax and draw it as MathML, which browsers render natively as real equations:
// fractions, roots, powers, Greek letters and "× 10ⁿ" numbers. Anything that does not parse stays plain text.
const MATHML = "http://www.w3.org/1998/Math/MathML";
const GREEK = { alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", theta: "θ", lambda: "λ", mu: "μ",
  nu: "ν", sigma: "σ", phi: "φ", chi: "χ", psi: "ψ", omega: "ω", tau: "τ", rho: "ρ", pi: "π", hbar: "ℏ" };
const MATH_FUNCTIONS = { sqrt: "√", exp: "exp", log: "log", ln: "ln", sin: "sin", cos: "cos", tan: "tan",
  sinh: "sinh", cosh: "cosh", tanh: "tanh", atanh: "artanh", asinh: "arsinh", acosh: "arcosh", abs: "abs" };
const NUMBER = /^\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/;
const NAME = /^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)?/;

function mathTokens(source) {
  const tokens = [];
  let rest = source.replace(/\^/g, "**").replace(/−/g, "-").replace(/·|×/g, "*");
  while (rest.length) {
    const space = rest.match(/^\s+/);
    if (space) { rest = rest.slice(space[0].length); continue; }
    const number = rest.match(NUMBER);
    const name = !number && rest.match(NAME);
    const op = rest.startsWith("**") ? "**" : "+-*/()=".includes(rest[0]) ? rest[0] : null;
    if (number) tokens.push({ kind: "num", value: number[0] });
    else if (name) tokens.push({ kind: "name", value: name[0] });
    else if (op) tokens.push({ kind: "op", value: op });
    else return null;
    rest = rest.slice((number || name || [op])[0].length);
  }
  return tokens;
}

// Recursive descent with Python's precedence: = < + - < * / < unary - < ** (right-associative) < calls.
function parseMath(source) {
  const tokens = mathTokens(source);
  if (!tokens || !tokens.length) return null;
  let at = 0;
  const peek = () => tokens[at];
  const isOp = value => peek()?.kind === "op" && peek().value === value;
  function primary() {
    const token = tokens[at++];
    if (!token) throw 0;
    if (token.kind === "num") return { t: "num", v: token.value };
    if (token.kind === "name") {
      if (Object.hasOwn(MATH_FUNCTIONS, token.value) && isOp("(")) {
        at += 1;
        const argument = sum();
        if (!isOp(")")) throw 0;
        at += 1;
        return { t: "call", f: token.value, a: argument };
      }
      return { t: "name", v: token.value };
    }
    if (token.value === "(") {
      const inner = sum();
      if (!isOp(")")) throw 0;
      at += 1;
      return { t: "group", a: inner };
    }
    throw 0;
  }
  function power() {
    const base = primary();
    if (isOp("**")) { at += 1; return { t: "pow", a: base, b: unary() }; }
    return base;
  }
  function unary() {
    if (isOp("-")) { at += 1; return { t: "neg", a: unary() }; }
    if (isOp("+")) { at += 1; return unary(); }
    return power();
  }
  function product() {
    let left = unary();
    while (isOp("*") || isOp("/")) {
      const op = tokens[at++].value;
      left = { t: op === "*" ? "mul" : "div", a: left, b: unary() };
    }
    return left;
  }
  function sum() {
    let left = product();
    while (isOp("+") || isOp("-")) {
      const op = tokens[at++].value;
      left = { t: op === "+" ? "add" : "sub", a: left, b: product() };
    }
    return left;
  }
  try {
    let tree = sum();
    if (isOp("=")) { at += 1; tree = { t: "eq", a: tree, b: sum() }; }
    return at === tokens.length ? tree : null;
  } catch {
    return null;
  }
}

function mathNode(tag, ...children) {
  const node = document.createElementNS(MATHML, tag);
  for (const child of children) node.append(typeof child === "string" ? document.createTextNode(child) : child);
  return node;
}
const mo = symbol => mathNode("mo", symbol);
const unwrap = node => node.t === "group" ? unwrap(node.a) : node;

function numberNode(value) {
  const [mantissa, exponent] = value.toLowerCase().split("e");
  if (exponent === undefined) return mathNode("mn", value);
  const power = mathNode("msup", mathNode("mn", "10"), mathNode("mn", String(Number(exponent)).replace("-", "−")));
  return mantissa === "1" ? power : mathNode("mrow", mathNode("mn", mantissa), mo("×"), power);
}

function nameNode(value) {
  const [base, sub] = value.split("_");
  const letter = GREEK[base] || base;
  const node = mathNode("mi", letter);
  if (letter.length > 1) node.setAttribute("mathvariant", "normal");
  return sub ? mathNode("msub", node, mathNode("mi", GREEK[sub] || sub)) : node;
}

// Brackets and the inline slash sit tight against their contents, as in printed maths.
const tight = (symbol, space = "0") => {
  const node = mo(symbol);
  node.setAttribute("lspace", space);
  node.setAttribute("rspace", space);
  node.setAttribute("stretchy", "false");
  return node;
};
const fenced = inner => mathNode("mrow", tight("("), inner, tight(")"));
const isSum = node => ["add", "sub"].includes(unwrap(node).t);

// Draw one tree. Brackets are added only where the meaning needs them; fractions and roots group by themselves.
let inlineMath = false;     // True while drawing maths that sits inside a sentence.
function drawMath(node) {
  switch (node.t) {
    case "num": return numberNode(node.v);
    case "name": return nameNode(node.v);
    case "group": return drawMath(node.a);
    case "eq": return mathNode("mrow", drawMath(node.a), mo("="), drawMath(node.b));
    case "add": return mathNode("mrow", drawMath(node.a), mo("+"), drawMath(node.b));
    case "sub": return mathNode("mrow", drawMath(node.a), mo("−"), isSum(node.b) ? fenced(drawMath(node.b)) : drawMath(node.b));
    case "neg": {
      const inner = unwrap(node.a);
      return mathNode("mrow", mo("−"), isSum(inner) ? fenced(drawMath(inner)) : drawMath(inner));
    }
    case "div": {
      // A minus sign in the numerator goes in front of the fraction: −(a/b) rather than (−a)/b.
      let top = unwrap(node.a);
      let sign = false;
      while (top.t === "neg" || (top.t === "mul" && unwrap(top.a).t === "neg")) {
        sign = !sign;
        top = top.t === "neg" ? unwrap(top.a) : { t: "mul", a: unwrap(top.a).a, b: top.b };
      }
      // Inside a sentence a stacked fraction would be tiny, so it is written a/b, as printed text does.
      const bottom = unwrap(node.b);
      const fraction = !inlineMath ? mathNode("mfrac", drawMath(top), drawMath(bottom))
        : mathNode("mrow", isSum(top) ? fenced(drawMath(top)) : drawMath(top), tight("/", "0.05em"),
          ["num", "name", "call", "pow"].includes(bottom.t) ? drawMath(bottom) : fenced(drawMath(bottom)));
      return sign ? mathNode("mrow", mo("−"), fraction) : fraction;
    }
    case "mul": {
      const left = unwrap(node.a), right = unwrap(node.b);
      const leftNode = isSum(left) ? fenced(drawMath(left)) : drawMath(left);
      const rightNode = isSum(right) || right.t === "neg" ? fenced(drawMath(right)) : drawMath(right);
      // Numbers next to numbers need a visible ×; elsewhere multiplication is implied, as in print.
      const firstOf = tree => ["mul", "div", "pow"].includes(tree.t) ? firstOf(unwrap(tree.a)) : tree;
      const lastOf = tree => tree.t === "mul" ? lastOf(unwrap(tree.b)) : tree;
      const needsTimes = firstOf(right).t === "num" || (lastOf(left).t === "num" && String(lastOf(left).v).includes("e"));
      return mathNode("mrow", leftNode, needsTimes ? mo("×") : mo("⁢"), rightNode);
    }
    case "pow": {
      const base = unwrap(node.a);
      const simple = ["num", "name", "call"].includes(base.t) && !(base.t === "num" && /e/i.test(base.v));
      const exponent = unwrap(node.b);
      return mathNode("msup", simple ? drawMath(base) : fenced(drawMath(base)), drawMath(exponent));
    }
    case "call": {
      const argument = unwrap(node.a);
      if (node.f === "sqrt") return mathNode("msqrt", drawMath(argument));
      if (node.f === "exp") return mathNode("msup", mathNode("mi", "e"), drawMath(argument));
      if (node.f === "abs") return mathNode("mrow", mo("|"), drawMath(argument), mo("|"));
      const name = mathNode("mi", MATH_FUNCTIONS[node.f]);
      name.setAttribute("mathvariant", "normal");
      return mathNode("mrow", name, mo("⁡"), fenced(drawMath(argument)));
    }
    default: return mathNode("mtext", "?");
  }
}

// Only words that are maths symbols may appear in a rendered expression, so ordinary prose is never touched.
const MATH_WORDS = new Set([...Object.keys(GREEK), ...Object.keys(MATH_FUNCTIONS)]);
function mathWorthy(tree, source) {
  let ok = true;
  const visit = node => {
    if (!node || !ok) return;
    if (node.t === "name" && node.v.length > 1 && !node.v.includes("_") && !MATH_WORDS.has(node.v)) ok = false;
    for (const key of ["a", "b"]) visit(node[key]);
  };
  visit(tree);
  return ok && /\*|\^|sqrt\(|exp\(|tanh\(|log\(|ln\(/.test(source);
}

function mathElement(source, display = false) {
  const tree = parseMath(source);
  if (!tree) return null;
  const math = mathNode("math", drawMath(tree));
  if (display) math.setAttribute("display", "block");
  math.setAttribute("title", source);         // The original syntax stays available on hover and for copying.
  return math;
}

// A formula shown on its own line. Falls back to the original text if it cannot be read.
function formulaView(source) {
  const box = create("div", "formula");
  const math = mathElement(source, true);
  box.append(math || document.createTextNode(source));
  if (!math) box.classList.add("formula-raw");
  return box;
}

// Find expressions inside a sentence and draw them; also turn 1.34e+113 into 1.34 × 10¹¹³.
const EXPRESSION_START = /[A-Za-z0-9(−-]/;
function scanExpression(source, start) {
  const tokens = [];
  let i = start, depth = 0, expectOperand = true, end = -1;
  const ops = ["**", "*", "/", "+", "-", "−", "=", "^", "·"];
  while (i < source.length) {
    let j = i;
    while (source[j] === " ") j += 1;
    const rest = source.slice(j);
    if (expectOperand) {
      if (rest[0] === "(") { depth += 1; i = j + 1; continue; }
      if (rest[0] === "-" || rest[0] === "−") { i = j + 1; continue; }
      const number = rest.match(NUMBER);
      const name = !number && rest.match(NAME);
      if (!number && !name) break;
      const word = (number || name)[0];
      if (name && Object.hasOwn(MATH_FUNCTIONS, word) && rest[word.length] === "(") {
        depth += 1; i = j + word.length + 1; continue;
      }
      if (/[A-Za-z0-9_]/.test(rest[word.length] || "")) break;
      tokens.push(word);
      i = j + word.length;
      expectOperand = false;
      if (depth === 0) end = i;
    } else {
      if (rest[0] === ")" && depth > 0) { depth -= 1; i = j + 1; if (depth === 0) end = i; continue; }
      const op = ops.find(symbol => rest.startsWith(symbol));
      if (!op) break;
      i = j + op.length;
      expectOperand = true;
    }
  }
  return tokens.length >= 2 && end > start ? end : -1;
}

function richText(content) {
  const fragment = document.createDocumentFragment();
  const source = text(content);
  let plain = "";
  const flush = () => {
    // Plain numbers in scientific notation, such as 6e-36 or 1.34e+113.
    // Also names with a subscript, such as R_s or M_sun.
    const parts = plain.split(/(\b\d+(?:\.\d+)?[eE][+-]?\d+\b|\b[A-Za-z]_[A-Za-z0-9]{1,4}\b)/);
    parts.forEach((part, index) => {
      if (index % 2 === 0) { if (part) fragment.append(part); return; }
      fragment.append(mathNode("math", part.includes("_") ? nameNode(part) : numberNode(part)));
    });
    plain = "";
  };
  let i = 0;
  while (i < source.length) {
    const boundary = i === 0 || !/[A-Za-z0-9_.]/.test(source[i - 1]);
    if (boundary && EXPRESSION_START.test(source[i])) {
      const end = scanExpression(source, i);
      if (end > 0) {
        const piece = source.slice(i, end);
        const tree = parseMath(piece);
        if (tree && mathWorthy(tree, piece)) {
          flush();
          inlineMath = true;
          const math = mathNode("math", drawMath(tree));
          inlineMath = false;
          math.setAttribute("title", piece);
          fragment.append(math);
          i = end;
          continue;
        }
      }
    }
    plain += source[i];
    i += 1;
  }
  flush();
  return fragment;
}

function richParagraph(className, content) {
  const node = create("p", className);
  node.append(richText(content));
  return node;
}
// ---------------------------------------------------------------------------------------------------------

function readDate(value) {
  if (!text(value)) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : date;
}

function setTime(node, date) {
  node.hidden = !date;
  if (date) {
    node.dateTime = date.toISOString();
    setText(node, dateFormat.format(date));
  }
}

function duration(seconds) {
  const total = Math.max(1, Math.ceil(seconds));
  if (total < 60) return `${total} sec`;
  const minutes = Math.ceil(total / 60);
  if (minutes < 60) return `${minutes} min`;
  const hours = Math.floor(minutes / 60);
  const remainder = minutes % 60;
  return remainder ? `${hours} hr ${remainder} min` : `${hours} hr`;
}

function currentMode() {
  const mode = snapshot?.mode;
  return Object.hasOwn(modeLabels, mode) ? mode : "unknown";
}

function updateList(id, signature, build) {
  if (listSnapshots.get(id) === signature) return;
  element(id).replaceChildren(...build());
  listSnapshots.set(id, signature);
}

function showEmpty(id, show, message) {
  const node = element(id);
  node.hidden = !show;
  if (show) setText(node, message);
}

function renderFeed() {
  const events = list(snapshot?.events);
  const latestNote = events.find(entry => entry.kind === "note" && text(entry.text));
  const [hypothesis, check, citations] = text(latestNote?.text).split("\n\n", 3);
  write("lab-note", hypothesis || (snapshot
    ? "No lab note has been recorded yet."
    : "Connect to the local worker to read its lab notes."));
  showEmpty("note-check", !!check, check);
  showEmpty("note-citations", !!citations, citations);
  setTime(element("note-time"), readDate(latestNote?.at));
  showEmpty("event-empty", events.length === 0, snapshot
    ? "No research activity has been recorded yet."
    : "Activity is unavailable until the worker connects.");
  const shown = events.slice(0, 14);
  updateList("event-list", JSON.stringify(shown), () => shown.map(entry => {
    const row = create("li", "event");
    const kind = Object.hasOwn(eventLabels, entry.kind) ? entry.kind : "system";
    row.dataset.kind = kind;
    const time = create("time");
    const date = readDate(entry.at);
    if (date) {
      time.dateTime = date.toISOString();
      time.title = dateFormat.format(date);
      setText(time, timeFormat.format(date));
    }
    const cycle = hasNumber(entry.cycle) && entry.cycle > 0 ? ` · ${numberFormat.format(entry.cycle)}` : "";
    row.append(time, create("p", "event-title", eventLabels[kind] + cycle),
      create("p", "event-copy", text(entry.text) || "No activity details recorded."));
    return row;
  }));
}

function sourceUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
  } catch {
    return null;
  }
}

function paperRow(paper, rank) {
  const row = create("li", rank ? "paper" : "paper paper-unranked");
  if (rank) {
    const rankLabel = create("span", "paper-rank", numberFormat.format(rank));
    rankLabel.setAttribute("aria-label", `Rank ${rank}`);
    row.append(rankLabel);
  }
  const body = create("div");
  const title = create("h3", "paper-title");
  const titleText = text(paper.title) || "Untitled source";
  const url = sourceUrl(paper.url);
  if (url) {
    const link = create("a", "", titleText);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    title.append(link);
  } else {
    title.textContent = titleText;
  }
  body.append(title);
  const meta = create("p", "paper-meta");
  const source = text(paper.source);
  if (source) meta.append(create("span", "", source));
  if (text(paper.provider) && paper.provider !== source) meta.append(create("span", "", paper.provider));
  if (hasNumber(paper.year) || text(paper.year)) meta.append(create("span", "", String(paper.year)));
  if (rank && hasNumber(paper.score)) {
    meta.append(create("span", "", `Relevance ${numberFormat.format(paper.score)}`));
  }
  if (meta.textContent) body.append(meta);
  const abstract = text(paper.abstract);
  if (abstract) body.append(create("p", "paper-abstract", abstract));
  row.append(body);
  return row;
}

function renderPapers() {
  if (snapshot?.source_archive && element("paper-view").value !== "ranked") {
    if (activeView === "papers") renderSourceArchive();
    return;
  }
  element("paper-pages").hidden = true;
  const papers = list(snapshot?.papers);
  const query = element("paper-filter").value.trim().toLocaleLowerCase();
  const ranked = papers.map((paper, index) => ({ paper, rank: index + 1 }));
  const matches = ranked.filter(({ paper }) =>
    [paper.title, paper.source, paper.provider, paper.year, paper.abstract]
      .join(" ").toLocaleLowerCase().includes(query));
  const count = numberFormat.format(matches.length);
  const total = numberFormat.format(papers.length);
  const summary = query ? `${count} of ${total} ranked sources` : `${total} ranked source${papers.length === 1 ? "" : "s"}`;
  write("paper-count", snapshot ? summary : "");
  let emptyMessage = "Sources are unavailable until the worker connects.";
  if (papers.length) emptyMessage = "No saved sources match that filter.";
  else if (snapshot) emptyMessage = "Source records will appear here after a search finds relevant papers.";
  showEmpty("paper-empty", matches.length === 0, emptyMessage);
  updateList("paper-list", JSON.stringify(matches), () =>
    matches.map(({ paper, rank }) => paperRow(paper, rank)));
}

function renderSourceArchive() {
  const q = element("paper-filter").value.trim();
  const url = `/api/sources?offset=${archiveOffset}&q=${encodeURIComponent(q)}`;
  const key = `${url}:${snapshot.stats?.papers}`;
  if (archivePage?.key === key) {
    const { papers, total, offset, limit } = archivePage;
    const range = total ? `${numberFormat.format(offset + 1)}–${numberFormat.format(offset + papers.length)} of ` : "";
    write("paper-count", `${range}${numberFormat.format(total)} ${q ? "matching" : "saved"} sources`);
    updateList("paper-list", JSON.stringify(papers), () => papers.map(paper => paperRow(paper)));
    showEmpty("paper-empty", !total, q ? "No saved sources match that filter." : "No sources have been saved yet.");
    element("paper-pages").hidden = offset === 0 && total <= limit;
    element("papers-previous").disabled = offset === 0;
    element("papers-next").disabled = offset + limit >= total;
    return;
  }
  if (!connected || archiveRequest?.key === key) return;
  if (archivePage?.url !== url) {
    write("paper-count", "Loading saved sources…");
    updateList("paper-list", "archive-loading", () => []);
    element("paper-empty").hidden = true;
    element("paper-pages").hidden = true;
  }
  const request = { key };
  archiveRequest = request;
  fetch(url, { cache: "no-store", signal: AbortSignal.timeout(7000) })
    .then(response => {
      if (!response.ok) throw new Error("Source library unavailable");
      return response.json();
    })
    .then(page => {
      if (archiveRequest !== request) return;
      archivePage = { ...page, key, url };
      if (archiveOffset && archiveOffset >= page.total) archiveOffset = 0;
      renderPapers();
    })
    .catch(() => {
      if (archiveRequest === request && element("paper-view").value !== "ranked") {
        write("paper-count", "Could not load the source library. Retrying…");
      }
    })
    .finally(() => {
      if (archiveRequest === request) archiveRequest = null;
    });
}

function checkName(check) {
  const name = text(check.name);
  const catalogName = text(list(snapshot?.tools).find(tool => tool.id === name)?.name);
  if (catalogName) return catalogName;
  return Object.hasOwn(checkNames, name) ? checkNames[name] : name || "Unnamed check";
}

function checkStatus(check) {
  return check.status === "pass" ? "Passed" : check.status === "fail" ? "Failed" : "Status unknown";
}

function displayedChecks() {
  const checks = list(snapshot?.tests);
  const loadedIds = new Set(checks.map(check => check.id));
  return checks.concat([...checkHistory.values()].filter(check => !loadedIds.has(check.id)))
    .sort((a, b) => (b.id || 0) - (a.id || 0));
}

function renderTests() {
  const tests = displayedChecks();
  const report = snapshot?.report;
  write("report-status", `Research question · ${(text(report?.status) || "open").toLowerCase()}`);
  write("report-finding", text(report?.finding) || (snapshot
    ? "No research assessment has been recorded."
    : "The assessment is unavailable until the worker connects."));
  write("report-outcome", text(report?.outcome));
  showEmpty("test-empty", tests.length === 0, snapshot
    ? "Verification checks will appear here after the sandbox runs."
    : "Sandbox results are unavailable until the worker connects.");
  const more = element("checks-more");
  more.hidden = !earlierChecksRemain || !hasNumber(snapshot?.stats?.checks) || snapshot.stats.checks <= tests.length;
  more.disabled = !connected || checksPending;
  const visibleIds = new Set(tests.map(check => check.id));
  for (const id of plotStates.keys()) {
    if (!visibleIds.has(id)) plotStates.delete(id);
  }
  const signature = JSON.stringify([tests, [...plotStates], connected]);
  updateList("test-list", signature, () => {
    plotObserver?.disconnect();
    visiblePlots.clear();
    return tests.map(check => {
      const row = create("li", "check");
      const title = create("div", "check-title");
      const badge = create("span", "check-status", checkStatus(check));
      badge.dataset.status = text(check.status);
      title.append(create("h3", "", checkName(check)), badge);
      row.append(title);
      const date = readDate(check.at);
      const metadata = create("div", "check-meta");
      if (date) {
        const time = create("time");
        setTime(time, date);
        metadata.append(time);
      }
      if (check.manual === true) metadata.append(create("span", "", "Manual calculation"));
      if (Number.isSafeInteger(check.followup_review)) metadata.append(create("span", "", `Follow-up to review #${check.followup_review}`));
      if (Number.isSafeInteger(check.cached_from)) metadata.append(create("span", "", `Reused result from check #${check.cached_from}`));
      if (typeof check.verification?.passed === "boolean") {
        metadata.append(create("span", "", check.verification.passed ? "Reference matched" : "Reference check failed"));
      }
      if (metadata.textContent) row.append(metadata);
      if (text(check.detail)) row.append(richParagraph("", check.detail));
      if (check.plot && Number.isSafeInteger(check.id) && check.id > 0) row.append(plotPanel(check));
      return row;
    });
  });
  requestVisibleFigure();
}

async function loadEarlierChecks() {
  if (checksPending || !connected) return;
  const before = displayedChecks().at(-1)?.id;
  if (!Number.isSafeInteger(before)) return;
  checksPending = true;
  renderTests();
  showEmpty("checks-feedback", true, "Loading earlier checks…");
  try {
    const response = await fetch(`/api/checks?before=${before}`, { cache: "no-store", signal: AbortSignal.timeout(7000) });
    if (!response.ok) throw new Error("Check history unavailable");
    const page = await response.json();
    for (const check of list(page.tests)) checkHistory.set(check.id, check);
    earlierChecksRemain = page.more === true;
    showEmpty("checks-feedback", false);
  } catch {
    showEmpty("checks-feedback", true, "Could not load earlier checks. Try again.");
  } finally {
    checksPending = false;
    renderTests();
  }
}

function plotUrl(check, candidate) {
  return candidate === `/api/plots/${check.id}.png` ? candidate : null;
}

function plotPanel(check) {
  const wrapper = create("div", "check-plot");
  const state = plotStates.get(check.id) || {};
  const ready = plotUrl(check, state.url) || plotUrl(check, check.plot.url);
  const figure = create("figure", "check-figure");
  figure.id = `figure-${check.id}`;
  if (ready) {
    const image = create("img");
    image.src = ready;
    image.alt = text(check.plot.title) || "Model prediction for the saved sandbox check";
    image.decoding = "async";
    image.loading = "lazy";
    figure.append(image, create("figcaption", "", text(check.plot.caption)));
  } else {
    const status = create("p", "figure-feedback", state.message || "Figure will appear here when the renderer is ready.");
    wrapper.append(status);
    wrapper.dataset.check = String(check.id);
    plotObserver?.observe(wrapper);
    return wrapper;
  }
  wrapper.append(figure);
  return wrapper;
}

function requestVisibleFigure() {
  if (!connected || plotInFlight || activeView !== "checks" || snapshot?.thermal?.hold_until) return;
  const now = Date.now();
  const check = displayedChecks().find(row => row.plot && (!plotObserver || visiblePlots.has(row.id)) &&
    !plotUrl(row, row.plot.url) && !plotStates.get(row.id)?.url && (plotStates.get(row.id)?.retryAt || 0) <= now);
  if (check) void requestFigure(check);
}

async function requestFigure(check) {
  plotInFlight = true;
  try {
    const response = await fetch("/api/plots", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Research-Console": "1" },
      body: JSON.stringify({ id: check.id }),
      signal: AbortSignal.timeout(20_000),
    });
    const result = await response.json();
    const url = plotUrl(check, result?.url);
    plotStates.set(check.id, response.ok && result?.ok && url
      ? { url }
      : { retryAt: Date.now() + (response.status === 409 ? 6000 : 60000),
          message: response.status === 409 ? "Figure queued. Waiting for the lab to finish its current task." :
            text(result?.message) || "Figure rendering is temporarily unavailable." });
  } catch {
    plotStates.set(check.id, { retryAt: Date.now() + 60000, message: "Figure rendering is temporarily unavailable." });
  } finally {
    plotInFlight = false;
  }
  renderTests();
}

function renderSchedule(mode) {
  const holdUntil = connected && mode !== "complete" ? readDate(snapshot?.thermal?.hold_until) : null;
  const next = holdUntil || (connected && mode !== "paused" && mode !== "complete" && mode !== "cooldown"
    ? readDate(snapshot?.next_run)
    : null);
  let relative = "Unavailable";
  if (connected) relative = "Unscheduled";
  if (mode === "paused") relative = "Paused";
  if (mode === "cooldown") relative = "On hold";
  if (mode === "complete") relative = "Research complete";
  if (connected && snapshot?.running && mode !== "paused") relative = "Cycle in progress";
  if (next) {
    const seconds = (next.getTime() - Date.now()) / 1_000;
    relative = seconds > 0 ? `In ${duration(seconds)}` : holdUntil ? "Waiting for the GPU to cool" : "Due";
  }
  write("schedule-label", holdUntil ? "Earliest restart" : "Next automatic scan");
  write("next-relative", relative);
  setTime(element("next-time"), next);
}

function renderControls() {
  const mode = currentMode();
  const health = snapshot?.health;
  const limit = snapshot?.execution?.cpu_limit;
  const cpu = health?.cpu_util;
  const canControl = connected && !actionPending && mode !== "offline" && mode !== "unknown";
  const toggle = element("toggle-action");
  toggle.disabled = !canControl || mode === "complete";
  setText(toggle, mode === "paused" ? "Resume" : "Pause");
  const busy = snapshot?.running || snapshot?.learning?.busy;
  let reason = "";
  if (!connected) reason = "Waiting for the local worker.";
  else if (mode === "paused") reason = "Resume research to run a cycle.";
  else if (mode === "complete") reason = "This research objective is closed.";
  else if (snapshot?.thermal?.hold_until) reason = "Searches restart automatically after the GPU cooldown.";
  else if (mode === "cooldown") reason = text(snapshot?.phase) || "Waiting for the resource guard.";
  else if (snapshot?.scan_requested) reason = "A search is already queued.";
  else if (!busy && health?.ac_power !== true) reason = "Searches require AC power.";
  else if (!busy && hasNumber(limit) && (!hasNumber(cpu) || cpu >= limit)) reason = "Waiting for CPU load to be within limits.";
  const run = element("run-action");
  run.disabled = !canControl || !!reason;
  setText(run, snapshot?.scan_requested ? "Scan queued" : busy ? "Queue next scan" : "Run cycle now");
  showEmpty("run-reason", !!reason, reason);
}

function renderResources(mode) {
  const health = snapshot?.health;
  const execution = snapshot?.execution;
  const thermal = snapshot?.thermal;
  const cpu = health?.cpu_util;
  const limit = execution?.cpu_limit;
  const measured = hasNumber(cpu);
  const highLoad = measured && hasNumber(limit) && cpu >= limit;
  let guard = "Unknown";
  let tone = "unknown";
  if (connected && (thermal?.hold_until || snapshot?.research?.cpu_heat?.cooling_until || health?.heat_hold)) {
    guard = "Cooling down";
    tone = "warn";
  } else if (connected && health?.ac_power === false) {
    guard = "On battery";
    tone = "warn";
  } else if (connected && highLoad) {
    guard = "CPU busy";
    tone = "warn";
  } else if (connected && mode === "cooldown") {
    guard = "On hold";
    tone = "warn";
  } else if (connected && measured && health?.ac_power === true) {
    guard = "Within limits";
    tone = "clear";
  } else if (!connected && health) {
    guard = "Last reading";
  }
  const guardStatus = element("guard-status");
  guardStatus.dataset.tone = tone;
  setText(guardStatus, guard);
  write("execution-mode", execution?.mode === "cpu" ? "CPU research scans" : "Execution mode unavailable");
  const reviewsAvailable = snapshot?.learning?.model?.available === true;
  showEmpty("inference-status", reviewsAvailable || execution?.model_enabled === false,
    reviewsAvailable ? "Automatic and on-demand GPU reviews" : "GPU review unavailable");
  write("cpu-usage", measured ? `${numberFormat.format(cpu)}%` : "Unknown");
  const track = element("cpu-track");
  track.hidden = !measured;
  track.dataset.tone = highLoad ? "warn" : "clear";
  if (measured) track.style.setProperty("--cpu-level", `${Math.max(0, Math.min(100, cpu))}%`);
  showEmpty("cpu-limit", hasNumber(limit), `Scan threshold ${numberFormat.format(limit)}%`);
  write("gpu-temperature", hasNumber(thermal?.temperature) ? `${thermal.temperature} °C` : "Unknown");
  showEmpty("gpu-limits", hasNumber(thermal?.resume_limit) && hasNumber(thermal?.stop_limit),
    `Stop at ${thermal?.stop_limit} °C · Resume below ${thermal?.resume_limit} °C`);
  write("power-state", health?.ac_power === true ? "Plugged in" : health?.ac_power === false ? "Battery" : "Unknown");
  const heat = snapshot?.research?.cpu_heat;
  write("cpu-heat", hasNumber(health?.cpu_limit)
    ? `${health.cpu_limit}%${heat?.cooling_until ? " · cooling" : health.cpu_limit < 100 ? " · slowed" : " · normal"}`
    : "Unknown");
  showEmpty("cpu-heat-limits", hasNumber(heat?.limit),
    `100% means no heat slowdown. Pause below ${heat?.limit}% · Resume above ${heat?.resume}%`);
}

function renderLiveActivity(mode) {
  const phase = text(snapshot?.phase);
  const [stageName, phaseDetail] = phase.split(" · ", 2);
  const stages = {
    Literature: ["search", "Searching papers"],
    "Physics and hypothesis": ["test", "Choosing a test"],
    Simulation: ["test", "Running a simulation"],
    Verification: ["verify", "Verifying the result"],
    Archive: ["verify", "Saving the findings"],
  };
  let state = "idle";
  let title = "Waiting for the next scan";
  let detail = phase;
  let stage = "";

  if (!connected) {
    title = snapshot ? "Worker disconnected" : "Connecting to the lab";
    detail = "";
  } else if (snapshot?.thermal?.hold_until || mode === "cooldown") {
    state = "hold";
    title = snapshot?.thermal?.hold_until ? "Cooling down" : "Research on hold";
  } else if (snapshot?.learning?.busy) {
    state = "active";
    stage = "review";
    title = "Qwen is working";
    detail = "on the GPU: a review, a paper for the map, or a journal entry.";
  } else if (mode === "paused") {
    title = "Research paused";
    detail = "";
  } else if (mode === "complete") {
    title = "Research complete";
  } else if (snapshot?.running || mode === "researching") {
    state = "active";
    [stage, title] = Object.hasOwn(stages, stageName) ? stages[stageName] : ["search", "Researching"];
    detail = phaseDetail || phase;
  } else if (stageName === "Skeptic and review") {
    title = "AI review queued";
    detail = phaseDetail;
  } else if (snapshot?.scan_requested) {
    title = "Search queued";
  }

  // Do not repeat the title in the detail line ("Waiting for the next scan · Waiting for the next research cycle").
  const letters = value => text(value).toLowerCase().replace(/[^a-z]/g, "");
  if (detail && letters(detail).startsWith(letters(title).slice(0, 14))) detail = "";
  element("live-activity").dataset.state = state;
  const pill = document.querySelector(".live-pill");
  if (pill) pill.dataset.state = !connected ? "off" : mode === "paused" ? "paused" : state;
  const learningBusy = connected && snapshot?.learning?.busy;
  document.body.dataset.mood = !connected || state === "hold" || mode === "paused" ? "resting"
    : learningBusy ? "writing"
    : stage === "search" ? "searching"
    : stage === "test" || stage === "verify" ? "thinking"
    : "idle";
  write("top-mood", title);
  write("live-title", title);
  showEmpty("live-detail", !!detail, detail);
  for (const key of ["search", "test", "verify", "review"]) {
    const item = element(`live-step-${key}`);
    if (key === stage) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  }
}

function selectedTool() {
  const selection = element("tool-select").value;
  return toolCatalog.find(tool => tool.id === selection);
}

function renderToolFields() {
  const tool = selectedTool();
  write("tool-description", text(tool?.description));
  toolInputs = new Map();
  const fields = list(tool?.fields).filter(field => text(field.key) && text(field.label));
  element("tool-fields").replaceChildren(...fields.map((field, index) => {
    const wrapper = create("div", "tool-field");
    const input = create("input");
    input.id = `tool-field-${index}`;
    input.type = "number";
    input.required = true;
    input.step = hasNumber(field.step) && field.step > 0 ? String(field.step) : "any";
    if (hasNumber(field.min)) input.min = String(field.min);
    if (hasNumber(field.max)) input.max = String(field.max);
    if (hasNumber(field.default)) input.value = String(field.default);
    const label = create("label", "", field.label);
    label.htmlFor = input.id;
    if (text(field.unit)) label.append(create("span", "tool-unit", ` (${field.unit})`));
    wrapper.append(label, input);
    toolInputs.set(field.key, input);
    return wrapper;
  }));
}

function renderToolControls() {
  const available = connected && !toolPending;
  const select = element("tool-select");
  select.disabled = !available || toolCatalog.length === 0;
  const action = element("tool-action");
  action.disabled = !available || !selectedTool();
  setText(action, toolPending ? "Running check…" : "Run check");
  for (const input of toolInputs.values()) input.disabled = !available;
}

function renderTools() {
  const entries = list(snapshot?.tools).filter(tool => text(tool.id) && text(tool.name));
  const signature = JSON.stringify(entries);
  if (signature !== toolSignature) {
    toolSignature = signature;
    toolCatalog = entries;
    const select = element("tool-select");
    const selection = select.value;
    const options = toolCatalog.map(tool => {
      const option = create("option", "", tool.name);
      option.value = tool.id;
      return option;
    });
    if (options.length === 0) {
      const placeholder = create("option", "", "No calculations available");
      placeholder.value = "";
      options.push(placeholder);
    }
    select.replaceChildren(...options);
    select.value = toolCatalog.some(tool => tool.id === selection) ? selection : options[0].value;
    renderToolFields();
  }
  renderToolControls();
}

function showToolResult(message, tone, check) {
  const result = element("tool-feedback");
  result.dataset.tone = tone;
  setText(result, message);
  write("tool-result-heading", check ? checkName(check) : "Result");
  const status = element("tool-result-status");
  status.hidden = !check;
  if (check) {
    status.dataset.status = text(check.status);
    setText(status, checkStatus(check));
  }
  const detail = text(check?.detail);
  showEmpty("tool-result-detail", !!detail && detail !== message, detail);
  const reference = element("tool-reference");
  const url = sourceUrl(check?.data?.source_url);
  reference.hidden = !url;
  if (url) reference.href = url;
  else reference.removeAttribute("href");
  element("tool-history").hidden = !check;
}

async function submitTool(event) {
  event.preventDefault();
  const tool = selectedTool();
  if (element("tool-action").disabled || !tool) return;
  const args = Object.fromEntries([...toolInputs].map(([key, input]) =>
    [key, input.value.trim() ? Number(input.value) : NaN]));
  if (!Object.values(args).every(hasNumber)) {
    showToolResult("Enter a number for each parameter.", "error");
    return;
  }
  toolPending = true;
  renderToolControls();
  showToolResult("Running the calculation…", "pending");
  try {
    const response = await fetch("/api/checks", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Research-Console": "1" },
      body: JSON.stringify({ tool: tool.id, args }),
      signal: AbortSignal.timeout(25_000),
    });
    const result = await response.json();
    const accepted = response.ok && result?.ok === true;
    const check = response.ok && result?.check && typeof result.check === "object" ? result.check : null;
    showToolResult(text(result?.message) || (accepted ? "Check saved." : "The calculation did not pass."),
      accepted ? "success" : "error", check);
  } catch {
    showToolResult("The worker did not confirm the result. Check the saved checks before retrying.", "error");
  } finally {
    await readInFlight;
    toolPending = false;
    await refresh();
  }
}

function selectedReviewCheck() {
  const selection = element("review-check").value;
  return reviewableChecks.find(check => String(check.id) === selection);
}

function renderReviewControls() {
  const learning = snapshot?.learning;
  const modelReady = learning?.model?.available === true;
  const retryAt = readDate(learning?.retry_after);
  const wait = retryAt ? (retryAt.getTime() - Date.now()) / 1_000 : 0;
  const check = selectedReviewCheck();
  const canEdit = connected && !reviewPending;
  const busy = learning?.busy === true;
  const action = element("review-action");
  element("review-check").disabled = !canEdit || reviewableChecks.length === 0;
  element("review-focus").disabled = !canEdit || !check;
  const cooling = !!snapshot?.thermal?.hold_until;
  action.disabled = !canEdit || !check || !modelReady || busy || wait > 0 || cooling;
  setText(action, reviewPending ? "Drafting review…" : "Draft review");
  write("review-check-detail", text(check?.detail));

  let availability = "";
  if (connected && !reviewPending) {
    if (!modelReady) availability = "The local model is unavailable.";
    else if (cooling) availability = "Reviews will be available after the GPU cooldown.";
    else if (busy) availability = "A review is already running.";
    else if (wait > 0) availability = `Another review can start in ${duration(wait)}.`;
    else if (!check) availability = "Run a calculation that passes to review it here.";
  }
  showEmpty("review-availability", !!availability, availability);
}

function learningMetadata(record, summary) {
  const metadata = create("p", "learning-meta");
  metadata.append(create("span", "", checkName({ name: record.tool })));
  const date = readDate(record.at);
  if (date) {
    const time = create("time");
    setTime(time, date);
    metadata.append(time);
  }
  if (summary) metadata.append(create("span", "", summary));
  return metadata;
}

function lessonEditor(review) {
  const form = create("form", "lesson-form");
  const input = create("textarea");
  input.id = `lesson-draft-${review.id}`;
  input.rows = 2;
  input.maxLength = 360;
  input.required = true;
  input.value = lessonEdits.get(review.id) ?? text(review.lesson).slice(0, 360);
  input.addEventListener("input", () => lessonEdits.set(review.id, input.value));
  const label = create("label", "", "Edit proposed lesson");
  label.htmlFor = input.id;
  const approve = create("button", "action", "Approve lesson");
  approve.type = "submit";
  form.addEventListener("submit", event => {
    event.preventDefault();
    const lesson = text(input.value);
    if (lesson && lesson.length <= 360) {
      return saveLesson({ action: "approve", review_id: review.id, text: lesson });
    }
    learningFeedback("lesson-feedback", "Enter a lesson of 1 to 360 characters.", "error");
    input.focus();
  });
  form.append(label, input, approve);
  return form;
}

function reviewRow(review) {
  const { approved } = review;
  const row = create("li", "learning-row");
  const heading = create("div", "section-heading");
  const title = create("h3", "", text(review.topic) || "Calculation review");
  title.id = `review-${review.id}`;
  title.tabIndex = -1;
  const badge = create("span", "check-status", approved ? "Lesson approved" : "Draft");
  if (approved) badge.dataset.status = "pass";
  heading.append(title, badge);
  const source = Number.isSafeInteger(review.check_id) ? `Check #${review.check_id}` : "";
  row.append(heading, learningMetadata(review, source));
  if (text(review.note)) row.append(create("p", "learning-copy", text(review.note)));
  for (const paper of list(review.source_pair)) {
    const entry = create("p", "learning-meta");
    const title = `Paper ${text(paper.label)} (${paper.year}) · ${text(paper.title)}`;
    const url = sourceUrl(paper.url);
    if (url) {
      const link = create("a", "", title);
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      entry.append(link);
    } else {
      entry.textContent = title;
    }
    row.append(entry);
  }
  if (text(review.next_check)) {
    const next = create("p", "learning-copy");
    next.append(create("strong", "", "Suggested check"), create("span", "", text(review.next_check)));
    row.append(next);
  }
  if (review.followup) {
    const run = create("button", "figure-action", "Run suggested check");
    run.type = "button";
    const status = create("p", "figure-feedback");
    status.setAttribute("role", "status");
    run.addEventListener("click", async () => {
      run.disabled = true;
      setText(status, "Running in the sandbox…");
      try {
        const result = await postLearning("/api/followups", { review_id: review.id }, 25_000);
        const check = result.check;
        setText(status, check
          ? `Check #${check.id} saved. ${checkStatus(check)}. ${text(check.verification?.summary)}`
          : text(result.message) || "The check could not start.");
        if (check) await refresh();
      } catch {
        setText(status, "The worker did not confirm the check. Look in Sandbox checks before retrying.");
      } finally {
        run.disabled = false;
      }
    });
    row.append(run, status);
  }
  const used = Array.isArray(review.used_lessons) ? review.used_lessons.length : 0;
  if (used) row.append(create("p", "learning-meta", `Used ${used} saved lesson${used === 1 ? "" : "s"}`));
  if (review.score && typeof review.score_fraction === "number") {
    const labels = { grounded: "grounded", novel_lesson: "new lesson", runnable: "runnable follow-up", followup_passed: "follow-up passed" };
    const parts = Object.entries(labels)
      .filter(([key]) => typeof review.score[key] === "boolean")
      .map(([key, label]) => `${review.score[key] ? "✓" : "✗"} ${label}`);
    const arm = { with_lessons: "with lessons", without_lessons: "without lessons" }[review.arm];
    row.append(create("p", "learning-meta",
      `Score ${Math.round(review.score_fraction * 100)}% · ${parts.join(" · ")}${arm ? ` · Experiment arm: ${arm}` : ""}`));
  }
  if (!approved && text(review.lesson)) row.append(lessonEditor(review));
  if (approved && text(review.lesson)) {
    const proposal = create("p", "learning-copy");
    proposal.append(create("strong", "", "Original proposed lesson"), create("span", "", text(review.lesson)));
    row.append(proposal);
  }
  return row;
}

function lessonRow(lesson) {
  const row = create("li", "learning-row");
  const header = create("div", "section-heading");
  const label = create("h3", "", checkName({ name: lesson.tool }));
  label.id = `lesson-${lesson.id}`;
  label.tabIndex = -1;
  const active = lesson.active === true;
  const badge = create("span", "check-status", active ? "Active" : "Archived");
  if (active) badge.dataset.status = "pass";
  header.append(label, badge);
  const uses = Number.isSafeInteger(lesson.uses) ? lesson.uses : 0;
  const date = create("time");
  setTime(date, readDate(lesson.at));
  const metadata = create("p", "learning-meta");
  metadata.append(date, create("span", "", `Used in ${uses} review${uses === 1 ? "" : "s"}`));
  row.append(header, metadata, create("p", "learning-copy", text(lesson.text)));
  if (active) {
    const archive = create("button", "figure-action", "Archive lesson");
    archive.type = "button";
    archive.addEventListener("click", () => saveLesson({ action: "archive", id: lesson.id }));
    row.append(archive);
  }
  return row;
}

function labelled(label, value, className = "") {
  const node = create("p", "learning-copy" + (className ? ` ${className}` : ""));
  const body = create("span", "");
  body.append(richText(value));
  node.append(create("strong", "", label), body);
  return node;
}

const isNone = value => text(value).toLowerCase().replace(/[.\s]/g, "") === "none";

// Verdict colours: green for a result that holds, red for ruled out or broken, amber for "cannot tell".
const VERDICT_TONES = {
  good: ["passes", "units ok", "within reach", "follows", "consistent", "possibly new"],
  bad: ["ruled out", "check failed", "wrong factor", "does not follow", "missing"],
  warn: ["outside known physics", "beyond today", "not testable", "simulated only", "quantum-only", "probably known"],
};
function verdictBadge(verdict) {
  const badge = create("span", "badge", verdict);
  const tone = Object.keys(VERDICT_TONES).find(key => VERDICT_TONES[key].includes(verdict.toLowerCase()));
  if (tone) badge.dataset.tone = tone;
  return badge;
}

function journalRow(item, compact = false) {
  const entry = item.entry || {};
  const row = create("li", "learning-row");
  const heading = create("div", "section-heading");
  heading.append(create(compact ? "h3" : "h2", "", `Entry ${item.id}`));
  const date = readDate(item.at);
  if (date) {
    const time = create("time");
    setTime(time, date);
    heading.append(time);
  }
  row.append(heading, labelled("What I learned", entry.learned));
  if (!compact) row.append(labelled("Open question", entry.open_question));
  row.append(labelled("Plan for next", entry.next_plan));
  if (!compact) row.append(create("p", "learning-meta", `Next search: ${text(entry.next_search)}`));
  if (text(entry.idea) && !isNone(entry.idea)) {
    const idea = labelled("Unverified idea", entry.idea, "idea");
    if (text(entry.idea_test)) {
      const test = create("span", "learning-meta");
      test.append(richText(`Ruled out if: ${text(entry.idea_test)}`));
      idea.append(test);
    }
    row.append(idea);
  }
  if (text(entry.idea_formula) && !isNone(entry.idea_formula)) {
    const formula = create("div", "learning-copy");
    formula.append(create("strong", "", "Formula"), formulaView(text(entry.idea_formula)));
    const verdict = text(item.idea_result?.formula?.verdict);
    if (verdict) formula.firstChild.append(verdictBadge(verdict));
    row.append(formula);
  }
  if (item.idea_result && text(item.idea_result.summary)) {
    const check = Number.isSafeInteger(item.idea_result.check_id) ? ` · check #${item.idea_result.check_id}` : "";
    const box = create("div", "learning-copy advice");
    box.append(create("strong", "", `Lab check of the idea${check}`), collapsible(text(item.idea_result.summary), ""));
    const verdict = text(item.idea_result.verdict);
    if (verdict) box.firstChild.append(verdictBadge(verdict));
    row.append(box);
  }
  // The paper passages the writer read, so each [P1] in the text can be traced to its source.
  const passages = list(item.context?.evidence_passages);
  if (!compact && passages.length) {
    const sources = create("div", "learning-copy sources");
    sources.append(create("strong", "", "Passages the writer read"));
    const listed = create("ol", "passage-list");
    passages.forEach(passage => {
      const row = create("li", "");
      row.append(create("span", "passage-ref", `[${text(passage.ref)}] `),
        create("span", "passage-source", `${text(passage.paper)} — ${text(passage.section)}`),
        collapsible(text(passage.text), "passage-text"));
      listed.append(row);
    });
    sources.append(listed);
    row.append(sources);
  }
  const feedback = item.context?.reviewer_feedback;
  if (!compact && feedback && text(feedback.advice)) {
    row.append(labelled(`Teacher's advice on the previous entry (${text(feedback.verdict)})`, feedback.advice, "advice"));
  }
  const position = list(snapshot?.ladder?.ideas).find(idea => idea.entry === item.id);
  if (position && !compact) {
    const ladderBox = create("div", "learning-copy advice");
    ladderBox.append(create("strong", "", "Idea ladder"), ladderView(position, true));
    row.append(ladderBox);
  }
  if (!compact) row.append(create("p", "learning-meta", `Verdict on the previous idea: ${text(entry.previous_idea_verdict)}`));
  return row;
}

function paperLink(paper, detail) {
  const row = create("li", "");
  const title = `${text(paper.title)}${paper.year ? ` (${paper.year})` : ""}`;
  const url = sourceUrl(paper.url);
  if (url) {
    const link = create("a", "", title);
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    row.append(link);
  } else {
    row.append(create("p", "", title));
  }
  row.append(create("p", "learning-meta", detail));
  return row;
}

const worthDetail = paper => `${text(paper.mechanism)} · obstacle: ${text(paper.blocker)} · needs: ${text(paper.requires)}`
  + (paper.corrected_by ? " · corrected by the teacher" : "");

function renderJournal() {
  const research = snapshot?.research;
  const entries = list(research?.journal);
  showEmpty("journal-empty", !entries.length, "The first entry appears after about an hour of research.");
  updateList("journal-list", JSON.stringify([entries, snapshot?.ladder?.ideas]), () => entries.map(item => journalRow(item)));

  // An idea's verdict is written by the next entry on its track (older entries: the entry right after it).
  const positions = list(snapshot?.ladder?.ideas);
  const judgeOf = (item, index) => entries.find(other => other.context?.previous_idea_entry === item.id)
    || (index > 0 && entries[index - 1].context?.previous_idea_entry === undefined ? entries[index - 1] : null);
  const ideas = entries.map((item, index) => ({
    id: item.id, idea: text(item.entry?.idea),
    track: trackOf(positions.find(row => row.source === "journal" && row.entry === item.id)),
    verdict: (text(judgeOf(item, index)?.entry?.previous_idea_verdict) || "open")
      + (item.idea_result ? ` · lab check: ${text(item.idea_result.verdict) || text(item.idea_result.status)}` : "")
      + (item.idea_result?.formula ? ` · formula: ${text(item.idea_result.formula.verdict)}` : ""),
  })).filter(item => item.idea && !isNone(item.idea) && inTrack(item));
  showEmpty("ideas-empty", !ideas.length, "No ideas yet.");
  updateList("ideas-list", JSON.stringify([ideas, trackFilter]), () => ideas.map(item => {
    const row = create("li", "");
    const idea = create("p", "", item.idea);
    idea.prepend(trackTag(item.track));
    row.append(idea, create("p", "learning-meta", `Entry ${item.id} · ${item.verdict}`));
    return row;
  }));

  const ledger = research?.ledger;
  write("ledger-summary", ledger
    ? "Every paper about travel or signalling into the past, sorted by approach and by the known obstacle it runs into. " +
      `Qwen has classified ${ledger.classified ?? 0} so far, one at a time` +
      (ledger.corrected ? `, and the teacher corrected ${ledger.corrected}.` : ".")
    : "No papers classified yet.");
  const groups = list(ledger?.by_mechanism);
  showEmpty("ledger-map-empty", !groups.length, "Nothing mapped yet. Qwen classifies one paper whenever the GPU is free.");
  updateList("ledger-map", JSON.stringify(groups), () => groups.map(group => {
    const row = document.createElement("tr");
    const cells = [text(group.mechanism), String(group.papers ?? 0), text(group.main_blocker), String(group.claims_to_avoid ?? 0)];
    cells.forEach((value, index) => {
      const cell = create("td", index === 1 || index === 3 ? "mono" : "", value);
      if (index === 0) cell.style.fontWeight = "500";
      row.append(cell);
    });
    return row;
  }));
  const recent = list(ledger?.recent);
  showEmpty("ledger-recent-empty", !recent.length, "No papers classified yet.");
  updateList("ledger-recent", JSON.stringify(recent), () => recent.map(paper => {
    let qwen = null;
    try { qwen = paper.qwen_answer ? JSON.parse(paper.qwen_answer) : null; } catch { qwen = null; }
    const detail = qwen
      ? `Teacher: ${text(paper.mechanism)} · ${text(paper.blocker)} — Qwen had said: ${text(qwen.mechanism)} · ${text(qwen.blocker)}`
      : `Qwen: ${text(paper.mechanism)} · ${text(paper.blocker)}`;
    return paperLink(paper, detail);
  }));
  const worth = list(ledger?.worth_reading);
  showEmpty("ledger-worth-empty", !worth.length, "None yet.");
  updateList("ledger-worth", JSON.stringify(worth), () => worth.map(paper => paperLink(paper, worthDetail(paper))));
  write("openalex-status", `OpenAlex: ${text(snapshot?.openalex?.detail) || "status unknown"}`);
  const queries = list(research?.queries);
  updateList("query-list", JSON.stringify(queries), () => queries.map(query => {
    const row = create("li", "");
    row.append(create("p", "mono small", text(query.text)),
      create("p", "learning-meta", `${query.active ? "" : "Retired · "}${text(query.source)} · ${query.runs} searches · ${query.new_records} new papers`));
    return row;
  }));

  const teacher = snapshot?.teacher;
  const rate = part => typeof part?.agree_rate === "number"
    ? `${Math.round(part.agree_rate * 100)}% agreement over the last ${Math.min(part.checks, 20)} checks` : "no checks yet";
  write("teacher-status", !teacher ? "Status unavailable." : !teacher.enabled ? text(teacher.status) :
    `${text(teacher.model)} · ${teacher.keys} key${teacher.keys === 1 ? "" : "s"} · Map: ${rate(teacher.agreement?.ledger)} · ` +
    `Journal: ${rate(teacher.agreement?.journal)}. ${text(teacher.status)}`);
  const saved = snapshot?.training;
  const bench = snapshot?.reliability;
  const runs = list(bench?.runs);
  const progress = bench?.in_progress;
  write("reliability-status", !bench ? "" : bench.running ? "Reliability test running (hidden answers)." :
    (progress ? `Reliability test in progress: ${progress.done} of ${progress.total} questions asked; it runs in parts on ` +
      "different days. " : "") +
    (!runs.length ? (progress ? "" : "Reliability test: not run yet. It runs weekly with hidden answers, with and without the lab's memory.") :
    `Last reliability test (hidden answers): ${Math.round(runs[0].with_memory * 100)}% with the lab's memory, ` +
    `${Math.round(runs[0].without_memory * 100)}% without` +
    (runs.length > 1 ? `; previous ${Math.round(runs[1].with_memory * 100)}% / ${Math.round(runs[1].without_memory * 100)}%.` : ".")));
  write("training-status", !saved ? "" :
    `Training examples for a later Qwen fine-tune: ${saved.journal} good journal and ${saved.ledger} map examples ` +
    `(goal about ${saved.goal}), ${saved.mistakes ?? 0} labelled mistakes and ${saved.pairs ?? 0} fixed drafts. ` +
    `${text(saved.readiness || "")} Nothing is trained yet.`);
  const judge = snapshot?.judge;
  write("judge-status", !judge ? "" : !judge.enabled ? `Gemini judge: ${text(judge.status)}` :
    `Gemini judge (${text(judge.model)}${judge.google_search === false ? ", without Google Search on this plan" : ""}): ` +
    `${judge.verdicts} verdicts so far. ` +
    `It only checks ideas that reach step 3 of the ladder. ${text(judge.status)}`);
  const checks = list(teacher?.recent);
  updateList("teacher-list", JSON.stringify(checks), () => checks.map(check => {
    const result = check.result || {};
    const detail = check.kind === "ledger"
      ? `${text(result.reason)} Teacher's answer: ${text(result.corrected?.mechanism)} · ${text(result.corrected?.blocker)} · ${text(result.corrected?.stance)}`
      : `Errors: ${text(result.physics_errors)} · Idea: ${text(result.idea_assessment)} · Advice: ${text(result.advice)}`;
    const row = create("li", "");
    const heading = create("p", "learning-meta", `${check.kind === "ledger" ? "Map entry" : `Journal entry #${check.ref}`}`);
    heading.append(verdictBadge(`teacher ${text(check.verdict)}s`));
    heading.lastChild.dataset.tone = check.verdict === "agree" ? "good" : "bad";
    // Whether the paper passages the entry cited really say what it claims.
    const citations = text(result.citations);
    if (citations && citations !== "none cited") {
      const badge = create("span", "badge", `citations ${citations}`);
      badge.dataset.tone = citations === "supported" ? "good" : citations === "partly supported" ? "warn" : "bad";
      heading.append(badge);
    }
    row.append(heading, collapsible(detail, "small"));
    return row;
  }));

  renderOverview(entries, ledger, teacher);
}

// Long machine-written results are clipped to three lines, with a button to show the rest.
function collapsible(content, className) {
  const wrap = create("div", `clamp ${className}`);
  const body = richParagraph("clamp-body", content);
  wrap.append(body);
  if (content.length > 220) {
    wrap.dataset.open = "false";
    const toggle = create("button", "link clamp-toggle", "Show details");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      const open = wrap.dataset.open !== "true";
      wrap.dataset.open = String(open);
      toggle.setAttribute("aria-expanded", String(open));
      toggle.textContent = open ? "Show less" : "Show details";
    });
    wrap.append(toggle);
  }
  return wrap;
}

function ladderView(position, compact = false) {
  const box = create("div", "ladder");
  const level = Number.isSafeInteger(position.level) ? position.level : 1;
  const bar = create("div", "ladder-bar");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `Step ${level} of 8`);
  for (let step = 1; step <= 8; step += 1) {
    const cell = create("span");
    cell.dataset.state = step <= level ? "done" : step > 5 ? "people" : "open";
    bar.append(cell);
  }
  // One coloured word says what happened: green worth showing, red stopped, amber known or waiting.
  // An idea stopped only because it is already known held up against physics, so it is amber, not red.
  const stopped = text(position.stopped);
  const known = /\b(well|probably) known\b/i.test(stopped);
  const outcome = position.worth_showing ? ["good", "worth showing a physicist"]
    : stopped ? (known ? ["warn", "already known"]
      : /outside known physics|below the Planck length/i.test(stopped) ? ["warn", "outside known physics"]
      : /ruled it out|ruled out/i.test(stopped) ? ["bad", "ruled out"] : ["bad", "stopped"])
    : text(position.waiting) ? ["warn", "waiting"] : ["", ""];
  box.dataset.outcome = outcome[0] || "open";
  const title = create("p", "ladder-title", `Step ${level} of 8 · ${text(position.name)}`);
  if (outcome[1]) {
    const word = create("span", "badge", outcome[1]);
    word.dataset.tone = outcome[0];
    title.append(word);
  }
  // The title already says where the idea stopped, so the explanation drops "Stopped at step 2:".
  const status = text(position.status).replace(/^(Stopped at step \d+|Step \d+ of 8)[^:]*:\s*/i, "");
  box.append(title, bar, collapsible(status, "ladder-status"));
  if (snapshot?.teacher?.enabled && position.source && Number.isSafeInteger(position.entry)) {
    const queued = list(snapshot?.reports?.pending).some(([source, ref]) => source === position.source && ref === position.entry);
    const button = create("button", "action", queued ? "Report queued…" : "Write an evidence report");
    button.type = "button";
    button.disabled = queued;
    const note = create("p", "learning-meta");
    note.setAttribute("role", "status");
    button.addEventListener("click", async () => {
      button.disabled = true;
      setText(note, "Queuing the report…");
      try {
        const result = await postLearning("/api/reports", { source: position.source, id: position.entry }, 10_000);
        setText(note, result.message || "The report could not be queued.");
      } catch {
        setText(note, "The worker did not confirm. Check Evidence reports on the Journal page.");
      }
    });
    box.append(button, note);
    const written = list(snapshot?.dossiers?.items).some(item => item.source === position.source && item.ref === position.entry
      && !["failed", "superseded"].includes(item.state));
    const waiting = list(snapshot?.dossiers?.pending).some(([source, ref]) => source === position.source && ref === position.entry);
    const long = create("button", "action", written ? "Dossier written or in progress" : waiting ? "Dossier queued…" : "Write a full evidence dossier");
    long.type = "button";
    long.disabled = written || waiting;
    const longNote = create("p", "learning-meta");
    longNote.setAttribute("role", "status");
    long.addEventListener("click", async () => {
      long.disabled = true;
      setText(longNote, "Queuing the dossier…");
      try {
        const result = await postLearning("/api/reports", { kind: "dossier", source: position.source, id: position.entry }, 10_000);
        setText(longNote, result.message || "The dossier could not be queued.");
      } catch {
        setText(longNote, "The worker did not confirm. Check Evidence dossiers on the Journal page.");
      }
    });
    box.append(long, longNote);
  }
  const gemini = position.judge;
  if (gemini) {
    box.append(collapsible(
      `Gemini judge${gemini.searched ? " (searched Google)" : ""}: ${gemini.idea_holds === "yes" ? "holds up" : "has a problem"} · ` +
      `${text(gemini.idea_is_known)}. ${text(gemini.reason)}` +
      (text(gemini.closest_work) ? ` Closest earlier work: ${text(gemini.closest_work)}` : ""), "learning-meta"));
    const sources = list(gemini.sources).slice(0, 3);
    if (sources.length) {
      const links = create("ul", "rows");
      sources.forEach(source => links.append(paperLink(source, "Web source found by Gemini")));
      box.append(links);
    }
  }
  if (!compact) {
    // The idea, then its formula, then how far it got.
    if (text(position.formula)) box.prepend(formulaView(text(position.formula)));
    box.prepend(richParagraph("", position.idea));
  }
  return box;
}

let trackFilter = "all";
const trackOf = item => ({ future: "future", "new physics": "new" })[text(item?.track)] || "past";
const TRACK_NAMES = { past: "Past", future: "Future", new: "New physics" };
const inTrack = item => trackFilter === "all" || trackOf(item) === trackFilter;
const trackTag = track => {
  const tag = create("span", "track-tag", TRACK_NAMES[track] || "Past");
  tag.dataset.track = track;
  return tag;
};

function renderLadder() {
  const data = snapshot?.ladder;
  const ideas = list(data?.ideas);
  for (const track of ["past", "future", "new"]) {
    const best = ideas.filter(idea => trackOf(idea) === track).reduce((top, idea) =>
      !top || idea.level > top.level || (idea.level === top.level && String(idea.at) > String(top.at)) ? idea : top, null);
    showEmpty(`best-${track}-empty`, !best, `No ${TRACK_NAMES[track].toLowerCase()} idea tested yet.`);
    updateList(`best-${track}`, JSON.stringify([best, snapshot?.reports?.pending, snapshot?.dossiers?.pending,
      list(snapshot?.dossiers?.items).map(item => [item.source, item.ref, item.state])]), () => best ? [(() => {
      const view = ladderView(best);
      view.prepend(create("p", "learning-meta", `From ${text(best.label) || `journal entry #${best.entry}`}`));
      return view;
    })()] : []);
  }
  const steps = list(data?.steps);
  updateList("ladder-steps", JSON.stringify(steps), () => steps.map(step =>
    create("li", "", `${text(step.name)}: ${text(step.meaning)}`)));
}

function renderReports() {
  const data = snapshot?.reports;
  const items = list(data?.items).filter(inTrack);
  const pending = Array.isArray(data?.pending) ? data.pending.length : 0;
  write("reports-status", `${pending ? `${pending} report${pending === 1 ? "" : "s"} being written. ` : ""}${text(data?.status)}`);
  showEmpty("reports-empty", !items.length, "No reports yet.");
  updateList("reports-list", JSON.stringify([items, trackFilter]), () => items.map(item => {
    const row = create("li", "");
    row.append(trackTag(trackOf(item)));
    const link = create("a", "", text(item.title));
    link.href = `/reports/${encodeURIComponent(text(item.html))}`;
    link.target = "_blank";
    link.rel = "noopener";
    const word = create("a", "", "Word document (.docx)");
    word.href = `/reports/${encodeURIComponent(text(item.docx))}`;
    row.append(link, create("p", "learning-meta",
      `${item.source === "scout" ? "Scout idea" : "Journal entry"} #${item.ref} · step ${item.level} of 8 · ` +
      `${item.sources} confirmed references · written by ${text(item.writer)}`), word);
    return row;
  }));
}

function renderDossiers() {
  const data = snapshot?.dossiers;
  const items = list(data?.items).filter(inTrack);
  const pending = Array.isArray(data?.pending) ? data.pending.length : 0;
  write("dossiers-status", `${pending ? `${pending} dossier${pending === 1 ? "" : "s"} queued. ` : ""}${text(data?.status)}`);
  showEmpty("dossiers-empty", !items.length, "No dossiers yet.");
  updateList("dossiers-list", JSON.stringify([items, trackFilter]), () => items.map(item => {
    const row = create("li", "");
    row.append(trackTag(trackOf(item)));
    const label = `${item.source === "scout" ? "Scout idea" : "Journal entry"} #${item.ref} · step ${item.level} of 8`;
    if (item.state === "done" || item.state === "superseded") {
      const link = create("a", "", text(item.title) + (item.state === "superseded" ? " (earlier version)" : ""));
      link.href = `/dossiers/${encodeURIComponent(text(item.html))}`;
      link.target = "_blank";
      link.rel = "noopener";
      const word = create("a", "", "Word document (.docx)");
      word.href = `/dossiers/${encodeURIComponent(text(item.docx))}`;
      row.append(link, create("p", "learning-meta", `${label} · ${Number(item.words || 0).toLocaleString()} words · written by ${text(item.writer)}`), word);
    } else {
      row.append(create("p", "", item.state === "failed" ? `Dossier stopped after repeated failures (${label})`
        : `Dossier being written (${label})`),
        create("p", "learning-meta", `${item.chapters_done} of ${item.chapters_total} chapters · ${Number(item.words || 0).toLocaleString()} words so far`));
    }
    return row;
  }));
}

function renderScout() {
  renderReports();
  renderDossiers();
  const data = snapshot?.scout;
  const next = readDate(data?.next_idea);
  write("scout-status", !data ? "Status unavailable." : !data.enabled ? "Off: the scout uses the same Groq keys as the teacher." :
    `${text(data.status) || "Ready."}${next ? ` Next idea around ${dateFormat.format(next)}.` : ""}`);
  const ideas = list(data?.ideas).filter(item => inTrack(item.entry));
  const ladders = list(snapshot?.ladder?.ideas).filter(row => row.source === "scout");
  showEmpty("scout-empty", !ideas.length, trackFilter === "all" ? "No scout ideas yet." : `No ${TRACK_NAMES[trackFilter].toLowerCase()} scout ideas yet.`);
  updateList("scout-list", JSON.stringify([ideas, ladders, trackFilter]), () => ideas.map(item => {
    const entry = item.entry || {};
    const row = create("li", "learning-row");
    const heading = create("div", "section-heading");
    const title = create("h2", "", `Scout idea ${item.id}`);
    title.prepend(trackTag(trackOf(entry)));
    heading.append(title);
    const date = readDate(item.at);
    if (date) { const time = create("time"); setTime(time, date); heading.append(time); }
    row.append(heading, labelled("Idea", entry.idea), labelled("Why it might work", entry.rationale));
    if (text(entry.idea_formula)) {
      const formula = create("div", "learning-copy");
      formula.append(create("strong", "", "Formula"), formulaView(text(entry.idea_formula)));
      row.append(formula);
    }
    if (item.novelty) {
      row.append(labelled(`Search for earlier work: ${text(item.novelty.idea_is_known)}`,
        `${text(item.novelty.closest_work)} ${text(item.novelty.reason)}`, "advice"));
    }
    if (item.idea_result && text(item.idea_result.summary)) row.append(labelled("Lab checks", item.idea_result.summary, "advice"));
    const position = ladders.find(ladderRow => ladderRow.entry === item.id);
    if (position) {
      const box = create("div", "learning-copy advice");
      box.append(create("strong", "", "Idea ladder"), ladderView(position, true));
      row.append(box);
    }
    const related = list(item.related).slice(0, 3);
    if (related.length) {
      const papers = create("ul", "rows");
      related.forEach(paper => papers.append(paperLink(paper, text(paper.abstract).slice(0, 140))));
      row.append(create("p", "learning-meta", "Closest papers found"), papers);
    }
    return row;
  }));
}

const SVG_NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs = {}) => {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
};
const GRAPH_COL = column => 64 + 320 * column;       // card left edge
const GRAPH_ROW = row => 80 + 240 * row;             // card top edge
const GRAPH_W = 240;
const GRAPH_H = 96;

function graphNodes() {
  const s = snapshot || {};
  const k = s.knowledge || {};
  const ledger = s.research?.ledger || {};
  const fmt = value => hasNumber(value) ? numberFormat.format(value) : "—";
  const worth = list(ledger.worth_reading).length;
  const ideas = list(s.ladder?.ideas);
  const top = ideas.reduce((best, idea) => !best || idea.level > best.level ? idea : best, null);
  const atFive = ideas.filter(idea => idea.level >= 5).length;
  const teacherChecks = (s.teacher?.agreement?.ledger?.checks || 0) + (s.teacher?.agreement?.journal?.checks || 0);
  return [
    { id: "sites", col: 0, row: 0, kind: "store", title: "Paper sites", sub: s.openalex?.available ? "Crossref · arXiv · OpenAlex" : "Crossref · arXiv (OpenAlex off)", page: "papers" },
    { id: "library", col: 1, row: 0, kind: "store", title: "Paper library", sub: `${fmt(s.stats?.papers)} papers saved`, page: "papers" },
    { id: "qwen", col: 2, row: 0, kind: "ai", title: "Qwen 4B · your GPU", sub: "sorts each time-travel paper", page: "proposals" },
    { id: "map", col: 3, row: 0, kind: "store", title: "Proposal map", sub: `${fmt(ledger.classified)} papers · ${worth} worth reading`, page: "proposals" },
    { id: "teacher", col: 4, row: 0, kind: "ai", title: "Teacher · gpt-oss-120b", sub: s.teacher?.enabled ? `${fmt(teacherChecks)} checks · ${fmt(ledger.corrected)} fixes` : "off (no Groq key)", page: "learning" },
    { id: "scout", col: 0, row: 1, kind: "ai", title: "Idea scout", sub: s.scout?.enabled ? `${fmt(k.scout)} ideas so far` : "off (no Groq key)", page: "journal" },
    { id: "idea", col: 1, row: 1, kind: "store", title: "New idea", sub: `${fmt(ideas.length)} ideas on the ladder`, page: "journal" },
    { id: "formula", col: 2, row: 1, kind: "check", title: "Formula check", sub: "units and sanity", page: "checks" },
    { id: "calc", col: 3, row: 1, kind: "check", title: "Calculators", sub: `${fmt(k.tools)} tools · ${fmt(s.stats?.checks)} checks`, page: "checks" },
    { id: "ladder", col: 4, row: 1, kind: "result", title: "Idea ladder", sub: top ? `best: step ${top.level} of 8` : "no ideas yet", page: "overview" },
    { id: "gemini", col: 5, row: 1, kind: "ai", title: "Gemini judge", sub: s.judge?.enabled ? `${fmt(s.judge.verdicts)} verdicts` : "off (no key)", page: "learning" },
    { id: "journal", col: 1, row: 2, kind: "ai", title: "Journal writer", sub: `Groq, nonstop · ${fmt(k.journal)} entries`, page: "journal" },
    { id: "memory", col: 2, row: 2, kind: "store", title: "Lab memory + lessons", sub: `${fmt(k.memory)} memories · ${fmt(k.lessons)} lessons`, page: "learning" },
    { id: "physicist", col: 4, row: 2, kind: "result", title: "Worth showing a physicist", sub: atFive ? `${atFive} idea${atFive === 1 ? "" : "s"} at step 5` : "none yet", page: "overview" },
  ];
}

const GRAPH_EDGES = [
  ["sites", "library", ""], ["library", "qwen", ""], ["qwen", "map", ""], ["teacher", "map", "corrects"],
  ["scout", "idea", ""], ["idea", "formula", ""], ["formula", "calc", ""], ["calc", "ladder", ""],
  ["gemini", "ladder", "checks"], ["teacher", "ladder", "checks ideas"], ["journal", "idea", "writes ideas"],
  ["formula", "memory", "ruled-out ideas"], ["memory", "journal", "reads"], ["ladder", "physicist", "step 5"],
];

function renderGraph() {
  const nodes = graphNodes();
  const signature = JSON.stringify(nodes.map(node => [node.id, node.sub]));
  if (listSnapshots.get("graph") === signature) return;
  listSnapshots.set("graph", signature);
  const svg = element("graph");
  const byId = Object.fromEntries(nodes.map(node => [node.id, node]));
  const defs = svgEl("defs");
  const marker = svgEl("marker", { id: "graph-head", orient: "auto", markerWidth: "6", markerHeight: "6", refX: "3", refY: "3" });
  marker.append(svgEl("path", { d: "M0 0 L6 3 L0 6 Z", class: "head" }));
  defs.append(marker);
  const parts = [defs];
  [["1 · READING THE RESEARCH", 0], ["2 · TESTING IDEAS", 1], ["3 · REMEMBERING", 2]].forEach(([label, row]) => {
    const lane = svgEl("text", { x: "64", y: String(GRAPH_ROW(row) - 18), class: "lane" });
    lane.textContent = label;
    parts.push(lane);
  });
  for (const [from, to, label] of GRAPH_EDGES) {
    const a = byId[from], b = byId[to];
    let x1, y1, x2, y2;
    if (a.row === b.row) {
      const right = b.col > a.col;
      y1 = y2 = GRAPH_ROW(a.row) + GRAPH_H / 2;
      x1 = right ? GRAPH_COL(a.col) + GRAPH_W : GRAPH_COL(a.col);
      x2 = right ? GRAPH_COL(b.col) - 6 : GRAPH_COL(b.col) + GRAPH_W + 6;
    } else {
      const down = b.row > a.row;
      x1 = x2 = GRAPH_COL(a.col) + GRAPH_W / 2;
      y1 = down ? GRAPH_ROW(a.row) + GRAPH_H : GRAPH_ROW(a.row);
      y2 = down ? GRAPH_ROW(b.row) - 6 : GRAPH_ROW(b.row) + GRAPH_H + 6;
    }
    parts.push(svgEl("line", { x1, y1, x2, y2, class: "edge", "marker-end": "url(#graph-head)" }));
    if (label) {
      const text = svgEl("text", a.row === b.row
        ? { x: String((x1 + x2) / 2), y: String(y1 - 12), "text-anchor": "middle", class: "edge-label" }
        : { x: String(x1 + 12), y: String((y1 + y2) / 2 + 5), class: "edge-label" });
      text.textContent = label;
      parts.push(text);
    }
  }
  for (const node of nodes) {
    const link = svgEl("a", { href: `#${node.page}`, class: "node", "data-kind": node.kind, "aria-label": `${node.title}: ${node.sub}. Open ${node.page}.` });
    const x = GRAPH_COL(node.col), y = GRAPH_ROW(node.row);
    link.append(svgEl("rect", { x, y, width: GRAPH_W, height: GRAPH_H, rx: "12" }));
    const title = svgEl("text", { x: String(x + GRAPH_W / 2), y: String(y + 40), "text-anchor": "middle", class: "title" });
    title.textContent = node.title;
    const sub = svgEl("text", { x: String(x + GRAPH_W / 2), y: String(y + 68), "text-anchor": "middle", class: "sub" });
    sub.textContent = node.sub.length > 30 ? node.sub.slice(0, 29) + "…" : node.sub;
    link.append(title, sub);
    parts.push(link);
  }
  svg.replaceChildren(...parts);
}

function renderKnowledgeGrid() {
  const ledger = snapshot?.research?.ledger;
  // list() keeps only objects; these are plain strings.
  const names = value => Array.isArray(value) ? value.filter(item => typeof item === "string") : [];
  const mechanisms = names(ledger?.mechanisms);
  const blockers = names(ledger?.blockers);
  const matrix = list(ledger?.matrix);
  const count = (m, b, key = "papers") => matrix.filter(row => row.mechanism === m && row.blocker === b)
    .reduce((sum, row) => sum + (row[key] || 0), 0);
  const label = value => text(value).replace(/^./, first => first.toUpperCase());
  updateList("grid-head", JSON.stringify(blockers), () => {
    const cells = [create("th", "", "Approach ↓ · Obstacle →")];
    blockers.forEach(blocker => cells.push(create("th", "", label(blocker))));
    cells.push(create("th", "", "Total"));
    cells.forEach(cell => cell.setAttribute("scope", "col"));
    return cells;
  });
  updateList("grid-body", JSON.stringify(matrix), () => mechanisms.map(mechanism => {
    const row = document.createElement("tr");
    const name = create("th", "", label(mechanism));
    name.setAttribute("scope", "row");
    row.append(name);
    let total = 0;
    blockers.forEach(blocker => {
      const n = count(mechanism, blocker);
      const avoid = count(mechanism, blocker, "claims_to_avoid");
      total += n;
      const cell = create("td", "cell", n ? String(n) : "·");
      cell.dataset.level = n === 0 ? "0" : n === 1 ? "1" : n <= 3 ? "2" : "3";
      if (avoid) cell.append(create("small", "", `${avoid} way around`));
      row.append(cell);
    });
    row.append(create("td", "mono", String(total)));
    return row;
  }));
  updateList("grid-foot", JSON.stringify(matrix), () => {
    const cells = [create("td", "", "Total per obstacle")];
    let all = 0;
    blockers.forEach(blocker => {
      const n = mechanisms.reduce((sum, mechanism) => sum + count(mechanism, blocker), 0);
      all += n;
      cells.push(create("td", "mono", String(n)));
    });
    cells.push(create("td", "mono", String(all)));
    return cells;
  });
  const byMechanism = mechanisms.map(m => [m, blockers.reduce((sum, b) => sum + count(m, b), 0)]).sort((a, b) => b[1] - a[1]);
  const byBlocker = blockers.map(b => [b, mechanisms.reduce((sum, m) => sum + count(m, b), 0)]).sort((a, b) => b[1] - a[1]);
  const total = byMechanism.reduce((sum, [, n]) => sum + n, 0);
  write("grid-summary", total
    ? `${total} time-travel papers mapped. Most are about ${byMechanism[0][0]} (${byMechanism[0][1]}); the most common obstacle is ` +
      `${byBlocker[0][0]} (${byBlocker[0][1]}). ${list(ledger?.worth_reading).length} claim a way around their obstacle.`
    : "Nothing mapped yet.");
}

function renderKnowledge() {
  renderGraph();
  renderKnowledgeGrid();
}

function renderHealth() {
  const items = list(snapshot?.lab_health);
  const shown = connected ? items : [{ level: "warn", text: "The dashboard cannot reach the lab worker." }];
  updateList("health-list", JSON.stringify(shown), () => shown.map(item => {
    const row = create("li", "", text(item.text));
    row.dataset.level = text(item.level);
    return row;
  }));
  const awake = snapshot?.health?.keep_awake;
  write("keep-awake", awake === true ? "Kept awake while research runs" : awake === false ? "Normal sleep" : "Unknown");
}

// The case for and against travel to the past: each argument, how firm it is, and the journal's latest verdict.
function renderCase() {
  const data = snapshot?.case;
  if (!data) return;
  write("case-answer", text(data.answer));
  write("case-progress", `${data.examined} of ${data.total} arguments examined so far`);
  const rows = list(data.against);
  updateList("case-against", JSON.stringify(rows), () => rows.map(row => {
    const tr = create("tr", "");
    const name = create("td", "");
    name.append(create("strong", "", text(row.name)), create("p", "learning-meta", text(row.claim)));
    const verdict = create("td", "");
    if (row.verdict) {
      const word = create("span", "badge", row.verdict);
      word.dataset.tone = row.verdict === "has a loophole" ? "good" : row.verdict === "holds" ? "bad" : "warn";
      verdict.append(word, create("p", "learning-meta",
        `Journal entry #${row.entry}${row.checked ? " · checker agreed" : " · not yet confirmed by the checker"}`));
      if (row.loophole) {
        // A claimed loophole, against what experiments allow.
        const bound = create("p", "small", `Against measurements: ${text(row.loophole.status)}`);
        verdict.append(bound);
        if (text(row.loophole.detail)) verdict.append(collapsible(text(row.loophole.detail), "learning-meta"));
      }
    } else {
      verdict.append(create("span", "muted small", "Not examined yet"));
    }
    tr.append(name, create("td", "small", text(row.standing)), create("td", "small", text(row.assumptions)), verdict);
    return tr;
  }));
  const side = (id, items) => updateList(id, JSON.stringify(items), () => items.map(item => {
    const li = create("li", "");
    li.append(create("strong", "", text(item.name)), create("p", "small", text(item.claim)),
      create("p", "learning-meta", `${text(item.standing)} · ${list(item.sources).join("; ")}`));
    return li;
  }));
  side("case-for", list(data.for));
  side("case-observations", list(data.observations));
}

function renderOverview(entries, ledger, teacher) {
  renderCase();
  renderHealth();
  renderKnowledge();
  renderScout();
  renderLadder();
  write("ov-proposals", ledger ? numberFormat.format(ledger.classified ?? 0) : "—");
  write("ov-journal", entries.length ? numberFormat.format(Math.max(...entries.map(item => item.id || 0))) : snapshot ? "0" : "—");
  const agreement = [teacher?.agreement?.ledger, teacher?.agreement?.journal].filter(part => part?.checks);
  const checks = agreement.reduce((sum, part) => sum + Math.min(part.checks, 20), 0);
  const agreed = agreement.reduce((sum, part) => sum + part.agree_rate * Math.min(part.checks, 20), 0);
  write("ov-teacher", !teacher?.enabled ? "off" : checks ? `${Math.round(agreed / checks * 100)}%` : "no checks yet");
  const latest = entries.slice(0, 1);
  showEmpty("ov-latest-empty", !latest.length, "The first entry appears after about an hour of research.");
  updateList("ov-latest", JSON.stringify(latest), () => latest.map(item => {
    const row = journalRow(item, true);
    row.className = "plain-entry";
    return row;
  }));
  const worth = list(ledger?.worth_reading).slice(0, 3);
  showEmpty("ov-worth-empty", !worth.length, "None yet. Qwen is still classifying papers.");
  updateList("ov-worth", JSON.stringify(worth), () => worth.map(paper => paperLink(paper, worthDetail(paper))));

  const health = snapshot?.health;
  const thermal = snapshot?.thermal;
  const cpuText = hasNumber(health?.cpu_util)
    ? `CPU ${health.cpu_util}%${hasNumber(health?.cpu_limit) ? ` · limit ${health.cpu_limit}%` : ""}` : "CPU —";
  write("top-cpu", cpuText);
  element("top-cpu").dataset.tone = health?.heat_hold || (hasNumber(health?.cpu_limit) && health.cpu_limit < 100) ? "warn" : "";
  write("top-gpu", hasNumber(thermal?.temperature) ? `GPU ${thermal.temperature} °C` : "GPU —");
  element("top-gpu").dataset.tone = thermal?.hold_until ? "warn" : "";
  write("top-power", health?.ac_power === true ? "Plugged in" : health?.ac_power === false ? "On battery" : "Power —");
  element("top-power").dataset.tone = health?.ac_power === false ? "warn" : "";
}

function renderAutoLearning() {
  const auto = snapshot?.learning?.auto;
  write("auto-status", auto ? `${auto.on ? "On" : "Off"}. ${text(auto.reason)}` : "Status unavailable.");
  const toggle = element("auto-toggle");
  const userOff = auto && !auto.on && text(auto.reason).startsWith("Turned off");
  setText(toggle, auto?.on || !userOff ? "Turn off" : "Turn on");
  toggle.disabled = !connected || lessonPending || !auto || (!auto.on && !userOff);
  const memories = list(snapshot?.learning?.memory);
  showEmpty("memory-empty", !memories.length,
    "Nothing remembered yet. Entries appear when an idea is ruled out or the teacher gives advice.");
  updateList("memory-list", JSON.stringify(memories), () => memories.map(memory => {
    const row = create("li", "");
    row.append(create("p", "", text(memory.text)),
      create("p", "learning-meta", `${text(memory.kind)} · from ${text(memory.source)} · used ${memory.uses} times`
        + (memory.active ? "" : " · forgotten")));
    if (memory.active) {
      const forget = create("button", "action", "Forget");
      forget.type = "button";
      forget.addEventListener("click", () => saveLesson({ action: "forget", id: memory.id }));
      row.append(forget);
    }
    return row;
  }));
}

function renderLearning() {
  renderAutoLearning();
  const learning = snapshot?.learning;
  const model = learning?.model;
  write("review-model", text(model?.name) || "Local model");
  const status = element("review-model-status");
  status.dataset.status = model?.available === true ? "pass" : "";
  setText(status, model?.available === true ? "Available" : "Unavailable");
  write("review-model-detail", text(model?.detail) || "Model status is unavailable.");

  reviewableChecks = list(snapshot?.tests).filter(check =>
    check.status === "pass" && Number.isSafeInteger(check.id) && check.id > 0);
  const select = element("review-check");
  const selection = selectedReviewCheck() || reviewableChecks[0];
  const checks = reviewableChecks.map(check => ({
    value: String(check.id),
    label: `#${check.id} ${checkName(check)} (${check.manual === true ? "Manual" : "Automatic"})`,
  }));
  if (!checks.length) checks.push({ value: "", label: "No passed checks saved" });
  updateList("review-check", JSON.stringify(checks), () => checks.map(({ label, value }) => {
    const option = create("option", "", label);
    option.value = value;
    return option;
  }));
  const value = selection ? String(selection.id) : "";
  if (select.value !== value) select.value = value;
  renderReviewControls();

  element("learning-history").disabled = !connected || lessonPending;
  const lessons = list(learning?.lessons).filter(lesson => Number.isSafeInteger(lesson.id) && lesson.id > 0);
  const approvedIds = new Set(lessons.map(lesson => lesson.review_id));
  const reviews = list(learning?.reviews).filter(review => Number.isSafeInteger(review.id) && review.id > 0)
    .map(review => ({
      ...review,
      approved: approvedIds.has(review.id) || (Number.isSafeInteger(review.lesson_id) && review.lesson_id > 0),
    }));
  const experiment = learning?.experiment?.arms;
  if (experiment) {
    const describe = (label, arm) => `${label}: ${arm?.reviews ?? 0} reviews` +
      (typeof arm?.mean_score === "number" ? `, mean score ${Math.round(arm.mean_score * 100)}%` : "");
    write("experiment-summary", `${describe("With lessons", experiment.with_lessons)} · ` +
      `${describe("Without lessons", experiment.without_lessons)}. ${text(learning.experiment.detail)}`);
  }
  showEmpty("review-empty", !reviews.length, "Draft a review to add it to the history.");
  showEmpty("lesson-empty", !lessons.length, "Approve an edited lesson to save it here.");
  updateList("review-list", JSON.stringify(reviews), () => reviews.map(reviewRow));
  updateList("lesson-list", JSON.stringify(lessons), () => lessons.map(lessonRow));
}

function learningFeedback(id, message, tone) {
  const node = element(id);
  node.dataset.tone = tone;
  setText(node, message);
}

async function postLearning(path, payload, timeout) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Research-Console": "1" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(timeout),
  });
  const result = await response.json();
  return { ok: response.ok && result?.ok === true, message: text(result?.message), check: result?.check };
}

async function submitReview(event) {
  event.preventDefault();
  const check = selectedReviewCheck();
  if (element("review-action").disabled || !check) return;
  const focus = element("review-focus");
  reviewPending = true;
  renderReviewControls();
  learningFeedback("review-feedback", "Qwen is drafting a review on your GPU.", "pending");
  try {
    const result = await postLearning("/api/reviews", { check_id: check.id, focus: text(focus.value) }, 75_000);
    if (result.ok) focus.value = "";
    learningFeedback("review-feedback", result.message || (result.ok ? "Review saved." : "The review could not start."),
      result.ok ? "success" : "error");
  } catch {
    learningFeedback("review-feedback", "The worker did not confirm the review. Check the history before retrying.", "error");
  } finally {
    await readInFlight;
    reviewPending = false;
    await refresh();
  }
}

async function saveLesson(payload) {
  if (!connected || lessonPending) return;
  lessonPending = true;
  element("learning-history").disabled = true;
  learningFeedback("lesson-feedback", "Saving lesson…", "pending");
  let saved = false;
  try {
    const result = await postLearning("/api/lessons", payload, 7_000);
    saved = result.ok;
    if (saved && payload.action === "approve") lessonEdits.delete(payload.review_id);
    learningFeedback("lesson-feedback", result.message || (saved ? "Lesson updated." : "The lesson could not be saved."),
      saved ? "success" : "error");
  } catch {
    learningFeedback("lesson-feedback", "The worker did not confirm the update. Check the saved lessons before retrying.", "error");
  } finally {
    await readInFlight;
    lessonPending = false;
    await refresh();
  }
  if (saved && (payload.action === "approve" || payload.action === "archive") && !element("learning-page").hidden) {
    const target = payload.action === "approve" ? `review-${payload.review_id}` : `lesson-${payload.id}`;
    element(target)?.focus({ preventScroll: true });
  }
}

function render() {
  const connection = element("connection-status");
  connection.dataset.status = connected ? "connected" : "disconnected";
  setText(connection, connected ? "Connected" : "Disconnected");
  element("disconnection").hidden = connected;
  if (!connected) {
    write("connection-detail", lastRead
      ? `Connection to the local worker was interrupted. Showing the data received at ${dateFormat.format(lastRead)}.`
      : "The local worker is unreachable. The console will keep trying to connect.");
  }

  const mode = currentMode();
  const workerMode = element("worker-mode");
  workerMode.dataset.mode = connected ? mode : "offline";
  setText(workerMode, connected ? modeLabels[mode] || "Unknown" : "Unavailable");
  write("worker-phase", connected ? text(snapshot?.phase) || "Phase unavailable." : "Waiting for a worker response.");
  write("focus-title", text(snapshot?.focus?.title) || "Research focus unavailable");
  write("focus-summary", text(snapshot?.focus?.summary));

  for (const key of ["cycles", "papers", "checks"]) {
    const total = snapshot?.stats?.[key];
    write(`stat-${key}`, hasNumber(total) ? numberFormat.format(total) : "—");
  }
  renderSchedule(connected ? mode : "unknown");
  renderResources(mode);
  renderLiveActivity(mode);
  renderControls();
  renderFeed();
  renderPapers();
  renderTests();
  renderTools();
  renderLearning();
  renderJournal();
}

async function readState() {
  try {
    const response = await fetch("/api/state", {
      cache: "no-store",
      // The lab can be slow to answer while a job holds its database; 7 s showed "disconnected" when it was not.
      signal: AbortSignal.timeout(20_000),
    });
    if (!response.ok) throw new Error("State request failed");
    const next = await response.json();
    if (!next || typeof next.mode !== "string" || typeof next.running !== "boolean") {
      throw new Error("Invalid worker state");
    }
    snapshot = next;
    connected = true;
    lastRead = new Date();
  } catch {
    connected = false;
  }
  render();
}

function refresh() {
  clearTimeout(pollTimer);
  if (!readInFlight) {
    readInFlight = readState().finally(() => {
      readInFlight = null;
      pollTimer = setTimeout(refresh, pollDelay);
    });
  }
  return readInFlight;
}

function actionFeedback(message, tone) {
  const node = element("action-feedback");
  node.dataset.tone = tone;
  node.hidden = !message;
  setText(node, message);
}

async function sendAction(action) {
  const button = action === "run" ? element("run-action") : element("toggle-action");
  if (button.disabled || actionPending) return;
  actionPending = true;
  actionFeedback("Sending command…", "pending");
  renderControls();
  try {
    const response = await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Research-Console": "1" },
      body: JSON.stringify({ action }),
      signal: AbortSignal.timeout(7_000),
    });
    const result = await response.json();
    const accepted = response.ok && result?.ok === true;
    actionFeedback(text(result?.message) || (accepted ? "Command received." : "Command declined."),
      accepted ? "success" : "error");
  } catch {
    actionFeedback("The command could not be confirmed. Check the worker status before retrying.", "error");
  } finally {
    await readInFlight;
    actionPending = false;
    await refresh();
  }
}

function selectPage(key, moveFocus = false, remember = true) {
  if (!pages.includes(key)) return;
  activeView = key;
  for (const page of pages) {
    element(`${page}-page`).hidden = page !== key;
  }
  for (const button of document.querySelectorAll(".nav[data-page]")) {
    if (button.dataset.page === key) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (remember && typeof history !== "undefined") history.replaceState(null, "", `#${key}`);
  if (moveFocus) element("content").focus({ preventScroll: true });
  window.scrollTo?.({ top: 0 });
  if (key === "papers") renderPapers();
  if (key === "checks") requestVisibleFigure();
  if (key === "results") loadResults();
}

// ---------------------------------------------------------------- results
const setupNames = {
  plain: "Plain prompt (baseline)",
  raw: "Lab prompt, no checks",
  fix_basic: "+ check and fix (basic)",
  fix_full: "+ check and fix (all checks)",
  fix_self: "+ self-check",
};
const percent = value => hasNumber(value) ? `${Math.round(value * 100)} %` : "—";
const range = pair => Array.isArray(pair) && pair.length === 2 ? `${numberFormat.format(pair[0])} to ${numberFormat.format(pair[1])}` : "too few cases";

async function loadResults() {
  const status = element("results-status");
  status.hidden = false;
  status.textContent = "Loading results…";
  try {
    const response = await fetch("/api/results", { cache: "no-store", signal: AbortSignal.timeout(30_000) });
    if (!response.ok) throw new Error("Results request failed");
    const data = await response.json();
    renderAblation(data.ablation);
    renderHarness(list(data.harness));
    renderBench(list(data.bench));
    status.hidden = true;
  } catch {
    status.textContent = "The results could not be loaded. Check that the lab is running, then open this page again.";
  }
}

function renderAblation(report) {
  const chart = element("ablation-chart");
  const rows = element("ablation-rows");
  const configs = report && report.configs ? Object.keys(setupNames).filter(key => report.configs[key]) : [];
  chart.replaceChildren();
  rows.replaceChildren();
  element("ablation-empty").hidden = configs.length > 0;
  chart.hidden = configs.length === 0;
  element("ablation-table").hidden = configs.length === 0;
  element("ablation-count").textContent = configs.length
    ? `${report.contexts} situation${report.contexts === 1 ? "" : "s"}${report.contexts < 40 ? " · too few to trust yet" : ""}`
    : "";
  if (!configs.length) return;

  // One scale for every row: from 0 to the largest interval end, rounded up to a whole number.
  const top = Math.max(1, Math.ceil(Math.max(...configs.map(key => {
    const item = report.configs[key];
    return Array.isArray(item.ci95) ? item.ci95[1] : item.mean_score;
  }))));
  const at = value => `${Math.min(100, Math.max(0, (value / top) * 100))}%`;
  for (const key of configs) {
    const item = report.configs[key];
    const row = create("div", "results-row");
    row.tabIndex = 0;
    const tip = `${setupNames[key]}: score ${numberFormat.format(item.mean_score)} (95 % interval ${range(item.ci95)})`;
    row.title = tip;
    row.setAttribute("aria-label", tip);
    row.append(create("span", key === "plain" ? "results-label baseline" : "results-label", setupNames[key]));
    const track = create("span", "results-track");
    if (Array.isArray(item.ci95)) {
      const whisker = create("span", "results-whisker");
      whisker.style.left = at(item.ci95[0]);
      whisker.style.width = `calc(${at(item.ci95[1])} - ${at(item.ci95[0])})`;
      track.append(whisker);
    }
    const dot = create("span", "results-dot");
    dot.style.left = at(item.mean_score);
    track.append(dot);
    row.append(track, create("span", "results-value mono", numberFormat.format(item.mean_score)));
    chart.append(row);

    const line = create("tr");
    const cut = item.fewer_than_plain;
    line.append(
      create("th", "", setupNames[key]),
      create("td", "mono", `${numberFormat.format(item.mean_score)} (${range(item.ci95)})`),
      create("td", "mono", cut ? `${numberFormat.format(cut.mean)} (${range(cut.ci95)})` : "—"),
      create("td", "mono", numberFormat.format(item.mean_mistakes)),
      create("td", "mono", percent(item.no_idea_share)),
      create("td", "mono", percent(item.clean_share)),
      create("td", "mono", numberFormat.format(item.mean_extra_calls)),
    );
    line.firstChild.scope = "row";
    rows.append(line);
  }
  const axis = create("div", "results-row results-axis");
  axis.setAttribute("aria-hidden", "true");
  const ticks = create("span", "results-track");
  for (let value = 0; value <= top; value += top > 6 ? 2 : 1) {
    const tick = create("span", "results-tick mono", String(value));
    tick.style.left = at(value);
    ticks.append(tick);
  }
  axis.append(create("span", "results-label"), ticks, create("span", "results-value"));
  const caption = create("div", "results-row results-axis");
  caption.setAttribute("aria-hidden", "true");
  caption.append(create("span", "results-label"), create("span", "muted small", "Score per entry (lower is better); line = 95 % interval"), create("span"));
  chart.append(axis, caption);
}

function renderHarness(rounds) {
  const body = element("harness-rows");
  body.replaceChildren();
  const finished = rounds.filter(round => round.status !== "running" && round.status !== "stale");
  element("harness-empty").hidden = finished.length > 0;
  const labels = { passed: "Passed", failed: "Did not pass", kept: "Kept current guidance", adopted: "Adopted" };
  for (const round of finished) {
    const line = create("tr");
    const now = round.current && hasNumber(round.current.mean_score) ? numberFormat.format(round.current.mean_score) : "—";
    const fresh = round.candidate && hasNumber(round.candidate.mean_score) ? numberFormat.format(round.candidate.mean_score) : "—";
    line.append(
      create("td", "mono", String(round.round)),
      create("td", "", labels[round.status] || round.status),
      create("td", "mono", `${now} → ${fresh}`),
      create("td", "mono", hasNumber(round.mean_drop) ? `${numberFormat.format(round.mean_drop)} (${numberFormat.format(round.lower_95)})` : "—"),
      create("td", "small", Array.isArray(round.reasons) && round.reasons.length
        ? round.reasons.join("; ") : "Mistakes fell by more than noise."),
    );
    body.append(line);
  }
}

function renderBench(runs) {
  const body = element("bench-rows");
  body.replaceChildren();
  element("bench-empty").hidden = runs.length > 0;
  for (const run of runs) {
    const line = create("tr");
    const when = text(run.at) ? dateFormat.format(new Date(run.at)) : "—";
    line.append(
      create("td", "", when),
      create("td", "mono", hasNumber(run.with_memory) ? percent(run.with_memory) : "—"),
      create("td", "mono", hasNumber(run.without_memory) ? percent(run.without_memory) : "—"),
      create("td", "mono", hasNumber(run.memorisation_gap) ? percent(run.memorisation_gap) : "—"),
    );
    body.append(line);
  }
}

for (const button of document.querySelectorAll("[data-page], [data-go]")) {
  button.addEventListener("click", () => selectPage(button.dataset.page || button.dataset.go, !!button.dataset.go));
}

// Light is the designed default; dark is only used when chosen with the toggle.
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === "dark" ? "dark" : "light";
}
applyTheme("light");
try { applyTheme(localStorage.getItem("lab-theme")); } catch { /* Storage can be unavailable. */ }
element("theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("lab-theme", next); } catch { /* Keep the choice for this visit only. */ }
});

for (const id of ["paper-filter", "paper-view"]) {
  element(id).addEventListener(id === "paper-filter" ? "input" : "change", () => {
    archiveOffset = 0;
    renderPapers();
  });
}
element("papers-previous").addEventListener("click", () => {
  archiveOffset = Math.max(0, archiveOffset - archivePage.limit);
  renderPapers();
});
element("papers-next").addEventListener("click", () => {
  archiveOffset += archivePage.limit;
  renderPapers();
});
element("tool-select").addEventListener("change", () => {
  renderToolFields();
  renderToolControls();
});
element("tool-form").addEventListener("submit", submitTool);
element("tool-history").addEventListener("click", () => selectPage("checks", true));
element("checks-more").addEventListener("click", loadEarlierChecks);
element("review-check").addEventListener("change", renderReviewControls);
element("review-form").addEventListener("submit", submitReview);
for (const button of document.querySelectorAll("[data-track-filter]")) {
  button.addEventListener("click", () => {
    trackFilter = button.dataset.trackFilter;
    for (const other of document.querySelectorAll("[data-track-filter]")) {
      other.setAttribute("aria-checked", String(other === button));
    }
    try { localStorage.setItem("lab-track", trackFilter); } catch { /* Keep it for this visit only. */ }
    render();
  });
}
try {
  const saved = localStorage.getItem("lab-track");
  if (["all", "past", "future", "new"].includes(saved)) {
    trackFilter = saved;
    for (const button of document.querySelectorAll("[data-track-filter]")) {
      button.setAttribute("aria-checked", String(button.dataset.trackFilter === saved));
    }
  }
} catch { /* Storage can be unavailable. */ }
element("auto-toggle").addEventListener("click", () => {
  const on = snapshot?.learning?.auto?.on === true;
  saveLesson({ action: "auto", enabled: !on });
});
element("run-action").addEventListener("click", () => sendAction("run"));
element("toggle-action").addEventListener("click", () =>
  sendAction(currentMode() === "paused" ? "resume" : "pause"));

if (typeof location !== "undefined") {
  const openLinkedView = () => {
    const hash = location.hash.slice(1);
    const view = { notebook: "overview", sources: "papers", tools: "checks", tests: "checks" }[hash] || hash;
    if (pages.includes(view)) selectPage(view, false, false);
  };
  openLinkedView();
  window.addEventListener("hashchange", openLinkedView);
}
void refresh();
