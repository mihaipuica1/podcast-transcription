# Între Showuri — arhivă pilot

Pilotul integral include episoadele 50 și 150 din [playlistul 99 Entertainment](https://www.youtube.com/playlist?list=PL65uIBBwQVTjZtaA6lS3tHTSNrfypdjLF). Episodul live #300 este în catalog și are MP3-ul descărcat pentru o probă ulterioară. Catalogul din `episodes.json` controlează episoadele disponibile. Rularea se reia pe baza MP3-urilor și a etapelor intermediare salvate în `data/`.

Pe Mac cu Apple Silicon, Python 3.12, uv, Node și FFmpeg:

```sh
uv venv --python 3.12
uv pip install -r requirements-local.txt
./setup-models.sh
.venv/bin/python pipeline.py 50 --seconds 120
.venv/bin/python pipeline.py 50 --seconds 120 --backend faster --asr-only
.venv/bin/python pipeline.py 50 150
uv run --isolated --python 3.12 --with mlx-lm==0.32.2 python summarize.py
GRADIO_SERVER_PORT=7870 .venv/bin/python app.py
```

Arhiva locală este disponibilă la http://127.0.0.1:7870. Interfața caută cu embeddings multilingve și arată toate episoadele indexate care conțin termenii căutați în același fragment. Sugestiile semantice sunt ordonate după similaritate. Fiecare fragment trimite la minutul din YouTube. Pentru a testa doar fragmentele de două minute, folosește `summarize.py --folder clip-120` și pornește aplicația cu `EPISODE_FOLDER=data/clip-120`.

Pe primele două minute din #50, modelul Whisper Large V3 Turbo a rulat în 14,7 s cu MLX și 53,5 s cu faster-whisper pe CPU. Am măsurat cu modelele deja descărcate, cu marcajele pe cuvinte activate și fără etapa de diarizare.

Etichetele vocilor sunt locale fiecărui episod. Separarea este automată până la șase voci. Dacă știi numărul corect, folosește `--speakers 2` până la `--speakers 6`. Episodul 50 pornește cu cinci voci, pe baza celor trei gazde și a celor doi invitați. Pentru episoadele live, publicul și replicile suprapuse pot afecta etichetarea.

Pentru găzduire, aplicația poate rula separat de pipeline pe un server CPU, cu `app.py`, `archive_index.py`, `requirements.txt` și fișierele finale JSON din `data/episodes/`. MP3-urile, modelele de transcriere și fișierele intermediare rămân locale. Un deployment public face vizibile transcrierile incluse.

## Rezultatele pilotului

| Episod | Durată | Transcriere MLX | Separare voci | Etichete de voce |
| --- | ---: | ---: | ---: | ---: |
| 50 | 41:51 | 3:47 | 4:39 | 5 |
| 150 | 36:00 | 4:13 | 8:32 | 6 |

Timpii sunt măsurați pe Mac-ul folosit pentru pilot. Pentru #150, timpul de separare include a doua trecere cu o limită de șase voci. Numărul de etichete descrie ieșirea modelului. Fragmentele fără suprapunere sigură primesc eticheta „Voce incertă”.

## GitHub Pages

Site-ul static este în `docs/`. În GitHub, la Settings → Pages, alege
„Deploy from a branch”, ramura `main` și directorul `/docs`.

După finalizarea transcrierilor în `data/episodes/`, rulează:

```sh
.venv/bin/python publish_pages.py
git add -A docs/archive
git commit -m "Actualizează arhiva de episoade"
git push
```

Exportul include transcrierile, rezumatele disponibile și indexurile de căutare.
Indexurile fragmentelor neschimbate sunt refolosite. Fișierele exportate în
`docs/archive/` sunt publice. Căutarea după cuvinte e disponibilă imediat după
încărcarea arhivei. Sugestiile semantice sunt opționale și descarcă modelul în
browser la prima utilizare.

Pentru test local, pornește `python3 -m http.server 8000 --directory docs` și
deschide http://localhost:8000.
