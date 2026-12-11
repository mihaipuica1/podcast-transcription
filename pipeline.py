import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EPISODES = json.loads((ROOT / "episodes.json").read_text())
MODEL = "mlx-community/whisper-large-v3-turbo"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def download(number, episode):
    audio = DATA / "audio" / f"{number:03}.mp3"
    if not audio.exists():
        subprocess.run(
            ["uvx", "--from", "yt-dlp[default]", "yt-dlp", "--js-runtimes", "node",
             "--no-playlist", "-x", "--audio-format", "mp3", "--audio-quality", "64K",
             "-o", str(audio.with_suffix(".%(ext)s")),
             "https://www.youtube.com/watch?v=" + episode["id"]],
            check=True,
        )
    return audio


def samples(audio, seconds=None):
    import numpy as np

    limit = ["-t", str(seconds)] if seconds else []
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(audio), *limit,
         "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    )
    return np.frombuffer(raw, dtype="<f4").copy()


def transcribe(waveform, backend):
    if backend == "mlx":
        import mlx_whisper

        return mlx_whisper.transcribe(
            waveform, path_or_hf_repo=MODEL, language="ro",
            word_timestamps=True, condition_on_previous_text=False, verbose=None,
        )["segments"]

    from faster_whisper import WhisperModel

    model = WhisperModel("turbo", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        waveform, language="ro", word_timestamps=True, beam_size=1,
        condition_on_previous_text=False,
    )
    return [{"start": s.start, "end": s.end, "text": s.text,
             "words": [asdict(w) for w in s.words or []]} for s in segments]


def diarize(waveform, count):
    import sherpa_onnx as sherpa

    models = ROOT / "models"
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(models / "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"),
                window_shift_ratio=0.25,
            ),
            num_threads=4,
        ),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(models / "speaker.onnx"), num_threads=2,
        ),
        clustering=sherpa.FastClusteringConfig(num_clusters=count, threshold=0.5),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Verifică modelele ONNX din models/.")
    engine = sherpa.OfflineSpeakerDiarization(config)
    return [[turn.start, turn.end, turn.speaker]
            for turn in engine.process(waveform).sort_by_start_time()]


def assign_speakers(segments, turns):
    from bisect import bisect_left

    starts = [turn[0] for turn in turns]
    prefix_end = []
    for _, end, _ in turns:
        prefix_end.append(max(end, prefix_end[-1] if prefix_end else 0))
    result = []
    for segment in segments:
        words = segment.get("words") or [{**segment, "word": segment["text"]}]
        for word in words:
            start, end = word["start"], word["end"]
            candidates = turns[bisect_left(prefix_end, start):bisect_left(starts, end)]
            overlap, speaker = max(
                ((min(end, b) - max(start, a), label) for a, b, label in candidates),
                default=(0, -1),
            )
            speaker = f"Vocea {speaker + 1}" if overlap > 0 else "Voce incertă"
            if (result and result[-1]["speaker"] == speaker
                    and start - result[-1]["end"] <= 1.0 and end - result[-1]["start"] <= 20):
                result[-1]["text"] += word["word"]
                result[-1]["end"] = end
            else:
                result.append({"start": start, "end": end, "speaker": speaker,
                               "text": word["word"]})
    return [{**row, "text": row["text"].strip()} for row in result if row["text"].strip()]


def run(number, episode, args):
    folder = DATA / (f"clip-{args.seconds}" if args.seconds else "episodes")
    working = folder / "cache" / f"{number:03}"
    output = folder / f"{number:03}.json"
    start = perf_counter()
    count = args.speakers or episode.get("speakers", -1)

    diar_path = working / f"voices-shift25-{count}.json"
    asr_path = working / f"{args.backend}.json"
    separate_speakers = args.speakers is not None or episode.get("separate_speakers", True)
    needs_audio = not asr_path.exists() or (
        separate_speakers and not args.asr_only and not diar_path.exists()
    )
    waveform = samples(download(number, episode), args.seconds) if needs_audio else None
    if not asr_path.exists():
        print(f"#{number}: transcriere {args.backend}", flush=True)
        tick = perf_counter()
        segments = transcribe(waveform, args.backend)
        save(asr_path, {"segments": segments, "seconds": perf_counter() - tick,
                        "duration": len(waveform) / 16000})
    asr = json.loads(asr_path.read_text())
    print(f"#{number} ASR {args.backend}: {asr['seconds']:.1f} s", flush=True)
    if args.asr_only:
        return
    if separate_speakers:
        if not diar_path.exists():
            print(f"#{number}: separarea vocilor", flush=True)
            tick = perf_counter()
            turns = diarize(waveform, count)
            if count == -1 and len({turn[2] for turn in turns}) > 6:
                turns = diarize(waveform, 6)
            save(diar_path, {"turns": turns, "seconds": perf_counter() - tick})
        voices = json.loads(diar_path.read_text())
        segments = assign_speakers(asr["segments"], voices["turns"])
        diarization_seconds = voices["seconds"]
    else:
        segments = [
            {"start": row["start"], "end": row["end"], "text": row["text"].strip()}
            for row in asr["segments"] if row["text"].strip()
        ]
        diarization_seconds = 0.0
    duration = asr.get("duration") or args.seconds or episode.get("source_duration")
    document = {**episode, "number": number, "duration": duration,
                "segments": segments, "backend": args.backend,
                "asr_seconds": asr["seconds"], "diarization_seconds": diarization_seconds}
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get("segments") == segments and previous.get("summary"):
            document["summary"] = previous["summary"]
    save(output, document)
    print(f"#{number}: {len(segments)} intervenții, {perf_counter() - start:.1f} s în rularea curentă",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", nargs="+", type=int, choices=sorted(map(int, EPISODES)))
    parser.add_argument("--backend", choices=["mlx", "faster"], default="mlx")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--speakers", type=int, choices=range(2, 7))
    parser.add_argument("--asr-only", action="store_true")
    args = parser.parse_args()
    for episode_number in args.episodes:
        run(episode_number, EPISODES[str(episode_number)], args)
