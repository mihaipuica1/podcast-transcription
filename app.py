import json
import os
import re
import unicodedata
from pathlib import Path

import gradio as gr
import numpy as np

from archive_index import Embedder, chunks

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / os.getenv("EPISODE_FOLDER", "data/episodes")
STOP = set("vreau episodul toate episoadele gasesc cauta caut cu de la pe din "
           "in unde despre gluma faza momentul cand se vorbeste vorbesc discutati discuta spune zic care a si niste vad "
           "era ce o un au fost sa imi amintesc povestea comentati discutia".split())


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFD", text.casefold())
                   if not unicodedata.combining(char))


def stamp(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def load_archive():
    episodes = {episode["number"]: episode for path in sorted(FOLDER.glob("*.json"))
                if (episode := json.loads(path.read_text()))}
    passages = [(number, start, text) for number, episode in episodes.items()
                for start, text in chunks(episode["segments"])]
    if not passages:
        return episodes, passages, None, None
    model = Embedder()
    vectors = model.encode(["passage: " + text for _, _, text in passages])
    return episodes, passages, model, vectors


EPISODES, PASSAGES, MODEL_INSTANCE, VECTORS = load_archive()
PASSAGE_WORDS = [set(re.findall(r"\w+", normalize(text))) for _, _, text in PASSAGES]


def youtube(episode, start=0):
    return f"https://www.youtube.com/watch?v={episode['id']}&t={int(start)}s"


def search(query):
    if not query.strip():
        return "Scrie ce îți amintești din episod."
    if VECTORS is None:
        return "Arhiva nu are încă episoade transcrise."
    terms = set(re.findall(r"\w+", normalize(query))) - STOP
    semantic_query = " ".join(word for word in re.findall(r"\w+", query)
                              if normalize(word) not in STOP) or query
    embedding = MODEL_INSTANCE.encode(["query: " + semantic_query])[0]
    scores = VECTORS @ embedding
    ranked = []
    semantic_cutoff = max(0.81, float(scores.max()) - 0.018)
    for index in range(len(PASSAGES)):
        words = PASSAGE_WORDS[index]
        literal = bool(terms) and terms <= words
        if literal or scores[index] >= semantic_cutoff:
            ranked.append((literal, float(scores[index]), index))
    ranked.sort(reverse=True)
    exact = {}
    related = {}
    for literal, score, index in ranked:
        number, start, text = PASSAGES[index]
        group = exact if literal else related
        matches = group.setdefault(number, [])
        if len(matches) < 3 and all(abs(start - old_start) >= 20 for old_start, _ in matches):
            matches.append((start, text))
    lines = [] if exact else ["Nicio potrivire de text în episoadele indexate."]
    if len(terms) == 1 and not exact:
        return lines[0]
    for matches, heading in [(exact, "Potriviri de text"), (related, "Sugestii semantice")]:
        numbers = list(matches) if matches is exact else [n for n in matches if n not in exact][:8]
        if not numbers:
            continue
        lines.append(f"## {heading}")
        for number in numbers:
            episode = EPISODES[number]
            lines.append(f"### #{number} · {episode['title']}")
            for start, text in matches[number]:
                lines.append(f"- [{stamp(start)}]({youtube(episode, start)}) · {text}")
    return "\n\n".join(lines)


def view_episode(number):
    if number is None:
        return "", ""
    episode = json.loads((FOLDER / f"{int(number):03}.json").read_text())
    summary = episode.get("summary", "Rezumat în așteptare.")
    lines = []
    for row in episode["segments"]:
        speaker = f"{row['speaker']} — " if row.get("speaker") else ""
        lines.append(f"[{stamp(row['start'])}] {speaker}{row['text']}")
    transcript = "\n".join(lines)
    return f"[Deschide episodul pe YouTube]({youtube(episode)})\n\n{summary}", transcript


with gr.Blocks(title="Între Showuri · Arhivă") as demo:
    gr.Markdown(f"# Între Showuri\n{len(EPISODES)} episoade indexate")
    with gr.Tab("Caută o fază"):
        query = gr.Textbox(label="Ce îți amintești?", placeholder="Episodul cu gluma cu pizza")
        button = gr.Button("Caută", variant="primary")
        results = gr.Markdown()
        query.submit(search, query, results)
        button.click(search, query, results, api_name="search_archive")
    with gr.Tab("Episoade"):
        chosen = gr.Dropdown([(f"#{n} · {e['title']}", n) for n, e in EPISODES.items()],
                             label="Episod")
        summary = gr.Markdown()
        transcript = gr.Textbox(label="Transcript", lines=20, interactive=False)
        chosen.change(view_episode, chosen, [summary, transcript], api_name="episode_detail")


if __name__ == "__main__":
    demo.launch()
