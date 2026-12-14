const byId = (id) => document.getElementById(id);
const stop = new Set(("vreau episodul toate episoadele gasesc cauta caut cu de la pe din " +
  "in unde despre gluma faza momentul cand se vorbeste vorbesc discutati discuta spune zic care a si niste vad " +
  "era ce o un au fost sa imi amintesc povestea comentati discutia gaseste arata mi as vrea te rog stiu poti exista apare ala").split(" "));
const words = (text) => text.match(/[\p{L}\p{N}_]+/gu) ?? [];
const normalize = (text) => text.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
const termsOf = (text) => words(normalize(text)).filter((word) => !stop.has(word));
const element = (tag, text) => Object.assign(document.createElement(tag), {textContent: text});
const label = (episode) => `#${episode.number} · ${episode.title}`;

async function load(file, type = "json") {
  const res = await fetch(new URL(`./archive/${file}`, import.meta.url));
  if (!res.ok) throw new Error(`${file}: ${res.status}`);
  return res[type]();
}

function videoLink(episode, start, text) {
  const url = new URL("https://www.youtube.com/watch");
  url.searchParams.set("v", episode.id);
  url.searchParams.set("t", `${Math.floor(start)}s`);
  const seconds = Math.floor(start);
  const stamp = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map((part) => String(part).padStart(2, "0")).join(":");
  return Object.assign(element("a", text ?? stamp), {href: url.href});
}

function episodeSummary(episode) {
  const summary = element("div", "");
  summary.className = "summary";
  for (const line of (episode.summary ?? "Rezumat în așteptare.").split("\n")) {
    if (!line.trim()) continue;
    const match = line.match(/^- \*\*\[([\d:]+)\]\(https:\/\/www\.youtube\.com\/watch\?v=[\w-]+&t=(\d+)s\) · (.+?)\*\*(.*)$/);
    if (!match) {
      summary.append(element("p", line));
      continue;
    }
    const paragraph = element("p", "");
    paragraph.append(videoLink(episode, Number(match[2]), match[1]), " · ",
      element("strong", match[3]), match[4]);
    summary.append(paragraph);
  }
  return summary;
}

const catalog = load("catalog.json?v=350").then(rows => Promise.all(rows.reverse().map(async row => {
  if (row.title && row.number != null) return row;
  const {number, title} = await read(row);
  return {...row, number, title};
})));
const cache = new Map();
function read(entry) {
  if (!cache.has(entry.transcript)) {
    cache.set(entry.transcript, load(entry.transcript).catch(error => {
      cache.delete(entry.transcript);
      throw error;
    }));
  }
  return cache.get(entry.transcript);
}
let archive;
function allEpisodes() {
  return archive ??= catalog.then(rows => Promise.all(rows.map(async entry => {
    const episode = await read(entry);
    const passages = [];
    for (let i = 0; i < episode.segments.length; i += 4) {
      const rows = episode.segments.slice(i, i + 6);
      const text = rows.map(row => row.text).join(" ");
      passages.push({episode, offset: i, start: rows[0].start, text});
    }
    return {...episode, passages, index: entry.index};
  }))).catch(error => { archive = undefined; throw error; });
}

let selected;
function pane(browse) {
  byId("find").setAttribute("aria-pressed", String(!browse));
  byId("browse").setAttribute("aria-pressed", String(browse));
  byId("searchPane").hidden = browse;
  byId("episodePane").hidden = !browse;
}
byId("find").onclick = () => { pane(false); byId("query").focus(); };
byId("browse").onclick = () => { pane(true); byId("filter").focus(); };

function highlight(text, terms) {
  const fragment = document.createDocumentFragment();
  for (const part of text.split(/([\p{L}\p{M}\p{N}_]+)/gu)) {
    fragment.append(terms.includes(normalize(part)) ? element("mark", part) : part);
  }
  return fragment;
}
function drawList(rows) {
  const list = byId("episodes");
  list.replaceChildren();
  const filter = normalize(byId("filter").value.trim());
  for (const entry of rows) {
    if (!normalize(label(entry)).includes(filter)) continue;
    const button = element("button", label(entry));
    if (entry.number === selected) button.setAttribute("aria-current", "true");
    button.onclick = () => openEpisode(entry);
    list.append(button);
  }
  if (!list.childElementCount) list.textContent = "Niciun episod găsit.";
}
let request = 0;
async function openEpisode(entry, terms = [], focus = true) {
  const ticket = ++request;
  selected = entry.number;
  const detail = byId("detail");
  detail.textContent = "Se încarcă episodul…";
  drawList(await catalog);
  if (focus) { detail.focus(); detail.scrollIntoView({block:"start"}); }
  try {
    const episode = await read(entry);
    if (ticket !== request) return;
    const transcript = element("details", "");
    transcript.append(element("summary", "Transcriere cu timestampuri"));
    transcript.ontoggle = () => {
      if (!transcript.open || transcript.querySelector("ul")) return;
      const list = element("ul", "");
      list.className = "transcript";
      for (const row of episode.segments) {
        const item = element("li", "");
        item.append(videoLink(episode, row.start), " · ", row.speaker ? row.speaker + " — " : "",
          terms.length ? highlight(row.text, terms) : row.text);
        list.append(item);
      }
      transcript.append(list);
    };
    detail.replaceChildren(element("h2", label(episode)), videoLink(episode, 0, "Vezi pe YouTube"),
      transcript, element("h3", "Rezumat"), episodeSummary(episode));
  } catch {
    if (ticket === request) detail.textContent = "Episodul nu s-a încărcat. Selectează-l din nou.";
  }
}
catalog.then(rows => {
  byId("count").textContent = rows.length + " episoade indexate";
  byId("filter").oninput = () => drawList(rows);
  if (rows.length) openEpisode(rows[0], [], false);
}).catch(() => { byId("count").textContent = "Arhiva nu a putut fi încărcată."; });

let extractor;
async function score(episodes, query) {
  extractor ??= import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/+esm")
    .then(({env, pipeline}) => {
      env.allowLocalModels = false;
      env.backends.onnx.wasm.numThreads = 1;
      return pipeline("feature-extraction", "Xenova/multilingual-e5-small", {device: "wasm", dtype: "q8"});
    }).catch((error) => {
      extractor = undefined;
      throw error;
    });
  const clean = query;
  const vector = (await (await extractor)(`query: ${clean}`, {pooling: "mean", normalize: true})).data;
  await Promise.all(episodes.map(async (episode) => {
    episode.vectors ??= new Float32Array(await load(episode.index, "arrayBuffer"));
  }));
  return episodes.flatMap((episode) => episode.passages.map((passage, i) => {
    let similarity = 0;
    for (let j = 0; j < vector.length; j++) similarity += vector[j] * episode.vectors[i * vector.length + j];
    return {passage, similarity};
  })).sort((a, b) => b.similarity - a.similarity);
}

function showGroup(container, heading, passages, terms, limit = Infinity) {
  const groups = new Map();
  for (const passage of passages) {
    const {number} = passage.episode;
    if (!groups.has(number) && groups.size < limit) groups.set(number, []);
    const group = groups.get(number);
    if (group && group.length < 3 && group.every((row) => Math.abs(row.start - passage.start) >= 20)) {
      group.push(passage);
    }
  }
  if (!groups.size) return;
  container.append(element("h3", heading + " · " + groups.size));
  for (const group of groups.values()) {
    const headingRow = element("h4", "");
    const button = element("button", label(group[0].episode) + " →");
    button.onclick = async () => {
      const entry = (await catalog).find(row => row.number === group[0].episode.number);
      byId("filter").value = "";
      pane(true);
      openEpisode(entry, terms);
      byId("detail").scrollIntoView({block:"start"});
      const list = byId("episodes");
      const active = list.querySelector("[aria-current]");
      if (active) list.scrollTop += active.getBoundingClientRect().top - list.getBoundingClientRect().top;
    };
    headingRow.append(button);
    container.append(headingRow);
    const list = element("ul", "");
    for (const {episode, start, text, offset} of group) {
      const match = episode.segments.slice(offset, offset + 6).find(row =>
        words(normalize(row.text)).some(token => terms.includes(token)));
      const row = element("li", "");
      row.append(videoLink(episode, match?.start ?? start), " · ", highlight(text, terms));
      list.append(row);
    }
    container.append(list);
  }
}

let searchId = 0;
byId("search").addEventListener("submit", async (event) => {
  event.preventDefault();
  const id = ++searchId;
  const query = byId("query").value.trim();
  const status = byId("status");
  const results = byId("results");
  results.replaceChildren();
  status.textContent = "";
  if (!query) return;
  const terms = termsOf(query);
  if (!terms.length) terms.push(...words(normalize(query)));
  if (!terms.length) { status.textContent = "Introdu un cuvânt."; return; }
  let episodes;
  try {
    status.textContent = "Se caută în transcrieri…";
    episodes = await allEpisodes();
  } catch {
    if (id === searchId) status.textContent = "Arhiva nu a putut fi încărcată.";
    return;
  }
  if (id !== searchId) return;
  const exact = episodes.flatMap((episode) => episode.passages).filter(
    (passage) => {
      const tokens = words(normalize(passage.text));
      return terms.every(term => tokens.includes(term));
    },
  );
  const message = exact.length ? "" : "Nicio potrivire de text în episoadele indexate.";
  showGroup(results, "Potriviri de text", exact, terms);
  status.textContent = message;
  if (!byId("semantic").checked) return;
  status.textContent = "Se încarcă sugestiile semantice… Prima căutare descarcă modelul.";
  try {
    const ranked = await score(episodes, query);
    if (id !== searchId) return;
    const exactEpisodes = new Set(exact.map(({episode}) => episode.number));
    const cutoff = Math.max(0.81, (ranked[0]?.similarity ?? 0) - 0.018);
    const related = ranked.filter(({passage, similarity}) =>
      similarity >= cutoff && !exactEpisodes.has(passage.episode.number)).map(({passage}) => passage);
    showGroup(results, "Sugestii semantice", related, terms, 8);
    status.textContent = related.length ? message : `${message} Nicio sugestie semantică.`.trim();
  } catch {
    if (id === searchId) status.textContent = `${message} Sugestiile semantice nu sunt disponibile.`.trim();
  }
});
