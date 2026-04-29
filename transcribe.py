#!/usr/bin/env python3
"""
Professional meeting transcription with speaker diarization.

Pipeline: faster-whisper (GPU) → wav2vec2 alignment → pyannote diarization → merged output

Usage:
    python transcribe.py <audio_file> [options]

Example:
    python transcribe.py "Mitschnitt Vorstandssitzung.wav" --min-speakers 4 --max-speakers 8
"""

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import srt
import torch


def fmt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_hf_token(cli_token: str | None) -> str | None:
    """Resolve HuggingFace token from CLI arg, env var, or cached login."""
    if cli_token:
        return cli_token
    if token := os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return token
    cache_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_path.exists():
        token = cache_path.read_text().strip()
        if token:
            return token
    return None


def check_hf_token_or_exit(token: str | None) -> str:
    """Ensure we have a HF token, or print setup instructions and exit."""
    if token:
        return token
    print(
        "\nERROR: HuggingFace token not found. Speaker diarization requires it.\n"
        "\nSetup steps (one-time):\n"
        "  1. Create account:  https://huggingface.co/join\n"
        "  2. Accept license:  https://huggingface.co/pyannote/speaker-diarization-3.1\n"
        "  3. Accept license:  https://huggingface.co/pyannote/segmentation-3.0\n"
        "  4. Create token:    https://huggingface.co/settings/tokens  (Read scope)\n"
        "  5. Login:           ./venv/bin/huggingface-cli login\n"
        "     Or pass token:   --hf-token hf_xxxxxxxxxxxxx\n"
    )
    sys.exit(1)


def write_txt(segments: list, output_path: Path, metadata: dict) -> None:
    """Write human-readable transcript grouped by speaker turns."""
    lines = [
        f"Transkription: {metadata['file']}",
        f"Erstellt: {metadata['processed_at']}",
        f"Dauer: {fmt_time(metadata['duration_seconds'])}",
        f"Sprache: {metadata['language']}",
        f"Modell: {metadata['model']}",
        f"Erkannte Sprecher: {metadata['speakers_detected']}",
        "",
        "=" * 70,
        "",
    ]

    current_speaker = None
    current_start = None
    current_end = None
    current_text_parts = []

    def flush_block():
        if current_speaker is not None and current_text_parts:
            lines.append(f"[{fmt_time(current_start)} - {fmt_time(current_end)}] {current_speaker}")
            lines.append(" ".join(current_text_parts).strip())
            lines.append("")

    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg.get("text", "").strip()
        if not text:
            continue

        if speaker != current_speaker:
            flush_block()
            current_speaker = speaker
            current_start = seg["start"]
            current_text_parts = [text]
        else:
            current_text_parts.append(text)

        current_end = seg["end"]

    flush_block()

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  TXT: {output_path}")


def write_json(segments: list, output_path: Path, metadata: dict) -> None:
    """Write structured JSON with full word-level data."""
    data = {"metadata": metadata, "segments": segments}
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  JSON: {output_path}")


def write_srt(segments: list, output_path: Path) -> None:
    """Write SRT subtitle file with speaker labels."""
    subtitles = []
    for i, seg in enumerate(segments, 1):
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg.get("text", "").strip()
        if not text:
            continue
        subtitles.append(
            srt.Subtitle(
                index=i,
                start=timedelta(seconds=seg["start"]),
                end=timedelta(seconds=seg["end"]),
                content=f"[{speaker}] {text}",
            )
        )
    output_path.write_text(srt.compose(subtitles), encoding="utf-8")
    print(f"  SRT: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker diarization using WhisperX."
    )
    parser.add_argument("audio_file", help="Path to the audio file (WAV, MP3, etc.)")
    parser.add_argument("--model", default="large-v3",
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
                        help="Whisper model size (default: large-v3)")
    parser.add_argument("--language", default="de",
                        help="Audio language code (default: de)")
    parser.add_argument("--hf-token", default=None,
                        help="HuggingFace token for pyannote models")
    parser.add_argument("--min-speakers", type=int, default=None,
                        help="Minimum number of speakers (optional hint)")
    parser.add_argument("--max-speakers", type=int, default=None,
                        help="Maximum number of speakers (optional hint)")
    parser.add_argument("--compute-type", default="float16",
                        choices=["float16", "int8"],
                        help="Compute precision (default: float16; use int8 to save VRAM)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Transcription batch size (default: 16; reduce if OOM)")
    parser.add_argument("--output-dir", default="./output",
                        help="Output directory (default: ./output)")
    parser.add_argument("--vocabulary", default=None,
                        help="Pfad zu einer TXT-Datei mit priorisierten Wörtern (ein Wort pro Zeile)")
    args = parser.parse_args()

    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        print(f"ERROR: Audio file not found: {audio_path}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = audio_path.stem.replace(" ", "_")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n=== Transkription: {audio_path.name} ===")
    print(f"  Gerät: {device.upper()}", end="")
    if device == "cuda":
        print(f" ({torch.cuda.get_device_name(0)})", end="")
        free_vram = (torch.cuda.get_device_properties(0).total_memory
                     - torch.cuda.memory_allocated(0)) / 1024**3
        print(f"  |  Freies VRAM: {free_vram:.1f} GB")
    else:
        print("\n  WARNUNG: Keine GPU gefunden — CPU-Modus ist sehr langsam")
    print(f"  Modell: {args.model} ({args.compute_type})")
    print(f"  Sprache: {args.language}")

    # Load vocabulary
    hotwords = None
    if args.vocabulary:
        vocab_path = Path(args.vocabulary)
        if not vocab_path.exists():
            print(f"ERROR: Vokabular-Datei nicht gefunden: {vocab_path}")
            sys.exit(1)
        hotwords = [w.strip() for w in vocab_path.read_text(encoding="utf-8").splitlines() if w.strip()]
        print(f"  Vokabular: {len(hotwords)} Wörter aus {vocab_path.name}")
    print()

    # Resolve HuggingFace token
    hf_token = check_hf_token_or_exit(get_hf_token(args.hf_token))

    import whisperx

    # Stage 1: Load audio
    print("[1/5] Lade Audio...")
    audio = whisperx.load_audio(str(audio_path))
    duration = len(audio) / 16000  # whisperx resamples to 16kHz
    print(f"      Dauer: {fmt_time(duration)}")

    # Stage 2: Transcription
    print(f"\n[2/5] Transkription mit {args.model}...")
    asr_options = {"hotwords": " ".join(hotwords)} if hotwords else None
    model = whisperx.load_model(
        args.model, device, compute_type=args.compute_type, language=args.language,
        asr_options=asr_options,
    )
    result = model.transcribe(audio, batch_size=args.batch_size, language=args.language)
    detected_language = result.get("language", args.language)
    segment_count = len(result["segments"])
    print(f"      {segment_count} Segmente transkribiert (Sprache: {detected_language})")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: Word-level alignment
    print(f"\n[3/5] Wort-Alignment (wav2vec2, Sprache: {detected_language})...")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=detected_language, device=device
    )
    result = whisperx.align(
        result["segments"], align_model, align_metadata, audio, device,
        return_char_alignments=False,
    )
    print(f"      Alignment abgeschlossen.")

    del align_model
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 4: Speaker diarization
    print("\n[4/5] Sprecher-Diarisierung (pyannote)...")
    if args.min_speakers:
        print(f"      Sprecher-Bereich: {args.min_speakers}–{args.max_speakers or '?'}")
    from whisperx.diarize import DiarizationPipeline
    diarize_model = DiarizationPipeline(token=hf_token, device=device)
    diarize_kwargs = {}
    if args.min_speakers:
        diarize_kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers:
        diarize_kwargs["max_speakers"] = args.max_speakers
    diarize_segments = diarize_model(audio, **diarize_kwargs)

    # Stage 5: Assign speakers to words/segments
    print("\n[5/5] Sprecher werden Segmenten zugewiesen...")
    result = whisperx.assign_word_speakers(diarize_segments, result)

    speakers = sorted({
        seg.get("speaker", "UNKNOWN")
        for seg in result["segments"]
        if seg.get("speaker")
    })
    print(f"      {len(speakers)} Sprecher erkannt: {', '.join(speakers)}")

    # Build metadata
    metadata = {
        "file": audio_path.name,
        "duration_seconds": round(duration, 2),
        "language": detected_language,
        "model": args.model,
        "compute_type": args.compute_type,
        "speakers_detected": len(speakers),
        "speakers": speakers,
        "processed_at": datetime.now().isoformat(timespec="seconds"),
    }

    # Write outputs
    print(f"\n=== Ausgabe → {output_dir}/ ===")
    write_txt(result["segments"], output_dir / f"{stem}.txt", metadata)
    write_json(result["segments"], output_dir / f"{stem}.json", metadata)
    write_srt(result["segments"], output_dir / f"{stem}.srt")

    print(f"\nFertig. Dauer der Aufnahme: {fmt_time(duration)}")
    print(f"Erkannte Sprecher: {', '.join(speakers)}")
    print(
        "\nHinweis: Die Sprecher-Labels (SPEAKER_00, SPEAKER_01, ...) sind anonym.\n"
        "         Zum Umbenennen einfach Suchen & Ersetzen in der TXT/JSON-Datei verwenden."
    )


if __name__ == "__main__":
    main()
