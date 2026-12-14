"""Export finished transcripts and search indexes to the GitHub Pages directory."""

import hashlib
import json
from pathlib import Path

from archive_index import MODEL, Embedder, chunks

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "episodes"
OUTPUT = ROOT / "docs" / "archive"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    embedder = None
    catalog = []
    for path in sorted(SOURCE.glob("*.json")):
        episode = json.loads(path.read_text(encoding="utf-8"))
        segments = episode["segments"]
        if not segments:
            continue
        passages = list(chunks(segments))
        digest = hashlib.sha256(json.dumps([MODEL, passages]).encode()).hexdigest()[:16]
        index_name = f"{path.stem}-{digest}.f32"
        index_path = OUTPUT / index_name
        if not index_path.is_file():
            if embedder is None:
                embedder = Embedder()
            vectors = embedder.encode(["passage: " + text for _, text in passages])
            temporary = index_path.with_suffix(".tmp")
            temporary.write_bytes(vectors.astype("<f4", copy=False).tobytes())
            temporary.replace(index_path)
        public = {key: episode[key] for key in ("number", "id", "title", "segments")}
        public["segments"] = [
            {key: row[key] for key in ("start", "text", "speaker") if key in row}
            for row in segments
        ]
        if episode.get("summary"):
            public["summary"] = episode["summary"]
        write_json(OUTPUT / path.name, public)
        catalog.append({"transcript": path.name, "index": index_name,
                        "number": episode["number"], "title": episode["title"]})
    write_json(OUTPUT / "catalog.json", catalog)
    keep = {entry[key] for entry in catalog for key in ("transcript", "index")}
    for path in OUTPUT.iterdir():
        if path.name != "catalog.json" and path.suffix in {".json", ".f32"} and path.name not in keep:
            path.unlink()
    print(f"{len(catalog)} episoade exportate în {OUTPUT}")


if __name__ == "__main__":
    main()
