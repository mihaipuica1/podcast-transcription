const byId = (id) => document.getElementById(id);
const stop = new Set(("vreau episodul toate episoadele gasesc cauta caut cu de la pe din " +
  "in unde despre gluma faza momentul cand se vorbeste vorbesc discutati discuta spune zic care a si niste vad " +
  "era ce o un au fost sa imi amintesc povestea comentati discutia").split(" "));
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

const archive = load("catalog.json").then((catalog) => Promise.all(catalog.map(async (entry) => {
  const episode = await load(entry.transcript);
  const passages = [];
  for (let i = 0; i < episode.segments.length; i += 4) {
    const rows = episode.segments.slice(i, i + 6);
    const text = rows.map((row) => row.text).join(" ");
    passages.push({episode, start: rows[0].start, text, words: new Set(words(normalize(text)))});
  }
  return {...episode, passages, index: entry.index};
})));

archive.then((episodes) => {
  byId("count").textContent = `${episodes.length} episoade indexate`;
  for (const [i, episode] of episodes.entries()) {
    byId("episode").add(new Option(label(episode), String(i)));
  }
}).catch(() => { byId("count").textContent = "Arhiva nu a putut fi încărcată."; });

byId("episode").addEventListener("change", async (event) => {
  const index = event.target.value;
  const detail = byId("detail");
  detail.replaceChildren();
  if (index === "") return;
  const episode = (await archive)[Number(index)];
  const list = element("ul", "");
  list.className = "transcript";
  for (const row of episode.segments) {
    const item = element("li", "");
    item.append(videoLink(episode, row.start), ` · ${row.speaker ? row.speaker + " — " : ""}${row.text}`);
    list.append(item);
  }
  detail.append(videoLink(episode, 0, "Deschide episodul pe YouTube"), episodeSummary(episode), element("h3", "Transcriere"), list);
});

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
  const clean = words(query).filter((word) => !stop.has(normalize(word))).join(" ") || query;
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

function showGroup(container, heading, passages, limit = Infinity) {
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
  container.append(element("h3", heading));
  for (const group of groups.values()) {
    container.append(element("h4", label(group[0].episode)));
    const list = element("ul", "");
    for (const {episode, start, text} of group) {
      const row = element("li", "");
      row.append(videoLink(episode, start), ` · ${text}`);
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
  let episodes;
  try {
    episodes = await archive;
  } catch {
    if (id === searchId) status.textContent = "Arhiva nu a putut fi încărcată.";
    return;
  }
  if (id !== searchId) return;
  const exact = episodes.flatMap((episode) => episode.passages).filter(
    (passage) => terms.length && terms.every((term) => passage.words.has(term)),
  );
  const message = exact.length ? "" : "Nicio potrivire de text în episoadele indexate.";
  showGroup(results, "Potriviri de text", exact);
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
    showGroup(results, "Sugestii semantice", related, 8);
    status.textContent = related.length ? message : `${message} Nicio sugestie semantică.`.trim();
  } catch {
    if (id === searchId) status.textContent = `${message} Sugestiile semantice nu sunt disponibile.`.trim();
  }
});
