"use strict";

const $ = id => document.getElementById(id);
const number = (x, decimals = 0) => Number(x).toLocaleString("ru-RU", { maximumFractionDigits: decimals });
const exampleLabels = {
  comparison: "Сравнение",
  temporal: "Хронология",
  inference: "Вывод",
  null: "Без ответа"
};
const modeHints = {
  rank: "Модель ранжирует статьи по признакам графа, ключевым словам и векторам.",
  feedback: "Модель также учитывает похожие размеченные вопросы только из обучающей части.",
  final: "Веса признаков графа и текстового поиска заданы вручную."
};
let response, selectedTab = "hybrid", pending, pinned;
let showAll = false;
let nodes = new Map(), links = [];

function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

async function request(path, options) {
  const result = await fetch(path, options);
  if (!result.ok) {
    const details = await result.json().catch(() => null);
    throw new Error(details?.error || "Ошибка сервера, код " + result.status);
  }
  return result.json();
}

function showError(message, retry) {
  $("status").textContent = "";
  $("error").replaceChildren(message);
  if (retry) {
    const button = element("button", "Повторить");
    button.onclick = retry;
    $("error").append(button);
  }
  $("error").hidden = false;
  syncQuestion();
}

function syncQuestion() {
  const field = $("query");
  field.style.height = "auto";
  field.style.height = field.scrollHeight + 1 + "px";
  field.setCustomValidity("");
  for (const button of $("examples").children) {
    button.setAttribute("aria-pressed", button.title === field.value.trim());
  }
  const mode = $("search").elements.mode.value;
  $("mode-hint").textContent = modeHints[mode];
  const changed = response && (!$("error").hidden || response.query !== field.value.trim() ||
    response.k !== Number($("k").value) || response.mode !== mode);
  $("previous").hidden = !changed;
  if (changed) {
    const name = $("mode").querySelector('input[value="' + response.mode + '"] + span').textContent;
    $("previous").textContent = "Показан предыдущий поиск (" + name + ", топ " + response.k + ") — " + response.query;
  }
}

async function init() {
  $("error").hidden = true;
  try {
    const {stats, examples, generation, gateway} = await request("/api/info");
    $("gateway-option").hidden = !gateway;
    $("llm-option").hidden = !generation;
    const labels = {articles: "Статей", passages: "Фрагментов", entities: "Сущностей", edges: "Связей"};
    for (const [key, name] of Object.entries(labels)) {
      const row = element("div");
      row.append(element("dt", name), element("dd", number(stats[key])));
      $("stats").append(row);
    }
    for (const {query, type} of examples) {
      const button = element("button", exampleLabels[type.replace(/_query$/, "")] || type);
      button.type = "button";
      button.title = query;
      button.onclick = () => {
        $("query").value = query;
        $("query").scrollTop = 0;
        syncQuestion();
        search();
      };
      $("examples").append(button);
    }
    $("status").textContent = "";
    if (!pending && !response && !$("query").value && examples.length) {
      const first = examples.find(e => e.type.startsWith("comparison")) || examples[0];
      $("query").value = first.query;
      syncQuestion();
      await search();
    }
  } catch {
    showError("Не удалось открыть индекс. Проверьте локальный сервер.", init);
  }
}

// Aborting fetch cannot cancel an inference request already sent by the server.
function lockGeneration(locked) {
  $("search").setAttribute("aria-busy", locked);
  for (const field of $("search").elements) field.disabled = locked;
}

async function search(provider = "local") {
  if ($("search").getAttribute("aria-busy") === "true") return;
  const query = $("query").value.trim();
  if (!query) {
    $("query").setCustomValidity("Введите вопрос.");
    $("query").reportValidity();
    return;
  }
  const k = Number($("k").value);
  const mode = $("search").elements.mode.value;
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const generate = provider === "gateway" || (!$("llm-option").hidden && $("generate").checked);
  if (generate) lockGeneration(true);
  const model = provider === "gateway" ? "bonsai2-27b" : "Qwen";
  $("status").textContent = generate ? "Ищу статьи и готовлю ответ с " + model + "…" : "Ищу статьи…";
  $("error").hidden = true;
  $("bonsai").disabled = true;
  $("go").disabled = true;
  try {
    const data = await request("/api/search", {
      method: "POST",
      body: JSON.stringify({query, k, mode, generate, provider}),
      headers: {"Content-Type": "application/json"},
      signal: controller.signal
    });
    if (pending !== controller) return;
    response = {...data, k, mode, provider};
    pinned = null;
    showAll = false;
    $("status").textContent = "";
    $("answer").hidden = false;
    syncQuestion();
    renderOutcome();
    renderGraph();
    renderList("hybrid");
  } catch (error) {
    if (error.name === "AbortError") return;
    if (provider === "gateway") {
      showError("Не удалось получить результат. " + error.message +
        " Шлюз мог уже принять запрос. Для повтора нажмите «Ответить с bonsai2-27b».");
    } else {
      showError("Поиск не выполнен. " + error.message, () => search());
    }
  } finally {
    if (pending === controller) {
      pending = null;
      if (generate) lockGeneration(false);
      $("bonsai").disabled = false;
      $("go").disabled = false;
    }
  }
}

function renderOutcome() {
  const {abstain, null_score, threshold, tokens, elapsed_ms} = response;
  $("outcome").classList.toggle("reject", abstain);
  $("decision").textContent = abstain ? "Недостаточно данных" : "Контекст гибрида собран";
  $("detail").textContent = "Обученный фильтр отказов общий для всех режимов.";
  $("network").querySelector("h2").textContent = abstain ? "Кандидаты гибрида до отказа" : "Граф гибридной выдачи";
  let score = number(null_score, 4);
  if (null_score > 0 && null_score < 0.0001) score = "< 0,0001";
  if (null_score < 1 && null_score > 0.9999) score = "> 0,9999";
  $("score").textContent = score;
  $("score").title = String(null_score);
  $("threshold").textContent = number(threshold, 4);
  const g = response.generation;
  $("generation").hidden = !g && !response.generation_error;
  const model = response.provider === "gateway" ? "bonsai2-27b" : "Qwen";
  $("generation").querySelector("h2").textContent = g?.status === "skipped"
    ? "Генерация пропущена" : (response.generation_error ? "Ошибка вызова " : "Ответ ") + model;
  $("generation").querySelector("small").hidden = !g || g.status === "skipped";
  $("generated-text").textContent = response.generation_error || g?.text || "";
  $("usage").textContent = g
    ? `Вход ${g.prompt_tokens} · Выход ${g.completion_tokens} · Всего ${g.total_tokens} ток. · ${number(g.elapsed_ms)} мс`
    : "";
  if (g?.status === "length") $("usage").textContent += " · Достигнут лимит";
  $("tokens").textContent = number(tokens);
  $("time").textContent = number(elapsed_ms, 1);
  const bar = document.querySelector(".bar");
  bar.hidden = Math.min(null_score, threshold) < 0 || Math.max(null_score, threshold) > 1;
  bar.style.setProperty("--threshold", threshold * 100 + "%");
  bar.firstElementChild.style.width = null_score * 100 + "%";
}

function revealRow(row) {
  if (!row) return;
  const box = row.getBoundingClientRect();
  const panel = $("list").getBoundingClientRect();
  if (box.bottom > panel.bottom || box.top < panel.top) $("list").scrollTop += box.top - panel.top;
}

function renderList(tab) {
  selectedTab = tab;
  const list = $("list");
  list.replaceChildren();
  list.scrollTop = 0;
  list.classList.toggle("baseline", tab === "bm25");
  for (const button of document.querySelectorAll(".tabs button")) {
    button.setAttribute("aria-pressed", button.id === tab);
  }
  if (tab === "context") {
    const text = response.context;
    const block = element("div", undefined, "copy");
    if (text && navigator.clipboard) {
      const copy = element("button", "Скопировать контекст");
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(text);
          copy.textContent = "Скопировано";
        } catch {
          copy.textContent = "Выделите текст и скопируйте вручную";
        }
      };
      block.append(copy);
    }
    block.append(element("p", text || "Контекст пуст. Поиск остановлен до подготовки ответа."));
    list.append(block);
    return;
  }
  const docs = tab === "hybrid" ? response.results : response.baseline;
  if (!docs.length) list.append(element("p", "Подходящих статей нет.", "copy"));
  if (tab === "bm25") {
    list.append(element("p", "Здесь показана выдача BM25 для сравнения. Граф, контекст, ответ и расход токенов относятся к гибридному поиску.", "copy hint"));
  }
  docs.forEach((doc, index) => {
    const row = element("details");
    const head = element("summary");
    row.dataset.node = "d" + doc.id;
    const title = element("div");
    const meta = element("div", undefined, "meta");
    meta.append(element("span", doc.source), element("span", doc.date.slice(0, 10)), element("span", "d" + doc.id));
    title.append(element("div", doc.title, "headline"), meta);
    head.append(element("span", index + 1, "rank"), title);
    const body = element("div", undefined, "snippet");
    if (doc.snippet) body.append(element("p", doc.snippet));
    const tags = doc.entities || [];
    if (tags.length) body.append(element("p", tags.join(", "), "hint"));
    body.append(element("p", (tab === "hybrid" ? "Оценка гибрида " : "Оценка BM25 ") + number(doc.score, 4), "hint"));
    if (/^https?:\/\//i.test(doc.url)) {
      const link = element("a", "Открыть публикацию");
      link.href = doc.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      body.append(link);
    }
    row.append(head, body);
    row.onmouseenter = () => highlight(row.dataset.node);
    row.onmouseleave = () => highlight(pinned);
    row.ontoggle = () => {
      if (!row.isConnected) return;
      if (row.open) {
        for (const other of list.querySelectorAll("details[open]")) {
          if (other !== row) other.open = false;
        }
        pin(nodes.has(row.dataset.node) ? row.dataset.node : null);
        revealRow(row);
      } else if (pinned === row.dataset.node) pin(null);
    };
    list.append(row);
  });
  highlight(pinned);
}

// Sort the outer columns by the average rank of each node's neighbours.
// The graph always uses hybrid ranks, even in the BM25 pane.
function renderGraph() {
  const {graph, results} = response;
  const rank = new Map(results.map((doc, i) => ["d" + doc.id, i + 1]));
  const all = new Map(graph.nodes.map(n => [n.id, {...n, adjacent: []}]));
  for (const edge of graph.edges) {
    all.get(edge.source)?.adjacent.push(edge.target);
    all.get(edge.target)?.adjacent.push(edge.source);
  }
  const columns = [[], [], []];
  for (const node of all.values()) {
    const ranks = node.adjacent.map(id => rank.get(id)).filter(Boolean);
    node.order = rank.get(node.id) || ranks.reduce((total, x) => total + x, 0) / (ranks.length || 1);
    const column = node.type === "article" ? 1 : node.type === "entity" ? 2 : 0;
    columns[column].push(node);
  }
  let hidden = 0;
  for (const col of [columns[0], columns[2]]) {
    if (col.length > 10) {
      hidden += col.length - 10;
      if (!showAll) {
        col.sort((a, b) => b.adjacent.length - a.adjacent.length || a.order - b.order);
        col.length = 10;
      }
    }
  }
  $("expand").hidden = hidden === 0;
  $("expand").textContent = showAll ? "Свернуть" : "Ещё узлов — " + hidden;
  $("nodes").replaceChildren();
  $("edges").replaceChildren();
  nodes = new Map();
  $("canvas").style.height = Math.max(columns[0].length * 37, columns[1].length * 53, columns[2].length * 37) + "px";
  columns.forEach((col, column) => {
    col.sort((a, b) => a.order - b.order);
    col.forEach((node, i) => {
      const button = element("button", undefined, "node");
      node.button = button;
      nodes.set(node.id, node);
      button.type = "button";
      button.title = node.label;
      button.style.left = ["16%", "50%", "84%"][column];
      button.style.top = (i + 0.5) * 100 / col.length + "%";
      if (column === 1) {
        button.classList.add("rank");
        button.textContent = rank.get(node.id) || node.label;
        button.setAttribute("aria-label", "Статья " + button.textContent + ". " + node.label);
      } else {
        button.style.width = "32%";
        if (column === 0) button.classList.add("meta-node");
        button.append(element("i", undefined, node.type), element("span", node.label));
      }
      button.onclick = () => {
        pin(pinned === node.id ? null : node.id);
        revealRow($("list").querySelector("details.match"));
      };
      button.onmouseenter = button.onfocus = () => highlight(node.id);
      button.onmouseleave = button.onblur = () => highlight(pinned);
      $("nodes").append(button);
    });
  });
  links = [];
  for (const edge of graph.edges) {
    if (!nodes.has(edge.source) || !nodes.has(edge.target)) continue;
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("class", "link");
    $("edges").append(path);
    links.push({...edge, path});
  }
  if (!nodes.has(pinned)) pinned = null;
  drawLinks();
  highlight(pinned);
}

function drawLinks() {
  const box = $("canvas").getBoundingClientRect();
  const points = new Map();
  for (const [id, {button}] of nodes) {
    const pos = (button.querySelector("i") || button).getBoundingClientRect();
    points.set(id, [pos.left + pos.width / 2 - box.left, pos.top + pos.height / 2 - box.top]);
  }
  for (const {source, target, path} of links) {
    const [x, y] = points.get(source);
    const [u, v] = points.get(target);
    const mid = (x + u) / 2;
    path.setAttribute("d", "M" + x + " " + y + " C " + [mid, y, mid, v, u, v].join(" "));
  }
}

function pin(id) {
  pinned = id;
  highlight(id);
}

function highlight(id) {
  const active = nodes.get(id);
  const related = new Set([id, ...(active?.adjacent || [])]);
  for (const [name, node] of nodes) {
    node.button.classList.toggle("lit", !!active && related.has(name));
    node.button.classList.toggle("dim", !!active && !related.has(name));
    node.button.setAttribute("aria-pressed", pinned === name);
  }
  for (const {source, target, path} of links) {
    const connected = source === id || target === id;
    path.classList.toggle("active", connected);
    path.classList.toggle("dim", !!active && !connected);
  }
  for (const row of $("list").querySelectorAll("details")) {
    row.classList.toggle("match", !!active && related.has(row.dataset.node));
  }
  $("clear").hidden = !pinned;
  let info = "Номер статьи — её место в гибридной выдаче. Выберите узел, чтобы подсветить связи.";
  if (active) {
    const title = active.type === "article" ? response.results.find(doc => "d" + doc.id === id)?.title : active.label;
    const total = active.adjacent.length;
    const relation = {entity: "статей с упоминанием", date: "публикаций за день", source: "публикаций издания", article: "связей"};
    info = (title || active.label) + ". В подграфе " + relation[active.type] + " — " + total;
  } else if (id && selectedTab === "bm25") info = "Этой статьи нет в гибридной выдаче.";
  $("focus-label").textContent = info;
}

$("bonsai").onclick = () => search("gateway");
$("generate").onchange = () => { if ($("query").value.trim()) search(); };
$("search").onsubmit = e => { e.preventDefault(); search(); };
$("query").oninput = syncQuestion;
$("query").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    search();
  }
};
$("mode").onchange = $("k").onchange = () => {
  syncQuestion();
  if ($("query").value.trim()) search();
};
$("clear").onclick = () => pin(null);
$("expand").onclick = () => { showAll = !showAll; renderGraph(); };
for (const button of document.querySelectorAll(".tabs button")) button.onclick = () => renderList(button.id);
document.addEventListener("keydown", e => { if (e.key === "Escape") pin(null); });
window.addEventListener("resize", syncQuestion);
new ResizeObserver(drawLinks).observe($("canvas"));
syncQuestion();
init();
