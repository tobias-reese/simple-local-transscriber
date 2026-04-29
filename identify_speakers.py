#!/usr/bin/env python3
"""
Interaktive Sprecher-Identifikation für Transkriptions-Ausgaben.

Liest die JSON-Ausgabe von transcribe.py, zeigt Sprechblöcke zur Identifikation
und ersetzt die anonymen Labels (SPEAKER_XX) in TXT, JSON und SRT.

Usage:
    python identify_speakers.py <stem> [--output-dir ./output]

Example:
    python identify_speakers.py Mitschnitt_Vorstandssitzung
"""

import argparse
import json
import sys
from pathlib import Path


def fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def truncate(text: str, max_len: int = 100) -> str:
    text = text.strip()
    return text if len(text) <= max_len else text[:max_len - 1] + "…"


def identify_speaker(speaker_id: str, speaker_index: int, total: int, segments: list) -> str | None:
    """Interaktiv einen Namen für einen Sprecher ermitteln. Gibt None zurück wenn übersprungen."""
    blocks = [s for s in segments if s.get("speaker") == speaker_id]
    if not blocks:
        return None

    page_size = 5
    offset = 0
    print(f"\nSprecher {speaker_index}/{total}: {speaker_id}")
    print("─" * 60)

    while True:
        page = blocks[offset: offset + page_size]
        for seg in page:
            print(f"  [{fmt_time(seg['start'])}]  {truncate(seg['text'])}")

        offset += page_size
        if offset >= len(blocks):
            offset = 0  # wrap around
            print(f"  (alle {len(blocks)} Blöcke gezeigt — fange wieder von vorne an)")

        print()
        try:
            name = input("  Name eingeben (Enter = nächste 5 Blöcke, '-' = überspringen): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if name == "-":
            return None
        if name:
            return name
        # Empty input → show next page
        print()


def apply_replacements(data: dict, mapping: dict) -> dict:
    """Ersetzt Speaker-Labels im JSON in-place und gibt das aktualisierte Dict zurück."""
    for seg in data.get("segments", []):
        old = seg.get("speaker")
        if old and old in mapping:
            seg["speaker"] = mapping[old]
        for word in seg.get("words", []):
            old_w = word.get("speaker")
            if old_w and old_w in mapping:
                word["speaker"] = mapping[old_w]

    # Update metadata speakers list
    if "metadata" in data and "speakers" in data["metadata"]:
        data["metadata"]["speakers"] = [
            mapping.get(s, s) for s in data["metadata"]["speakers"]
        ]

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Interaktive Sprecher-Benennung für Transkriptions-Ausgaben."
    )
    parser.add_argument("stem", help="Dateiname ohne Endung, z.B. Mitschnitt_Vorstandssitzung")
    parser.add_argument("--output-dir", default="./output", help="Ausgabe-Verzeichnis (default: ./output)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    json_path = output_dir / f"{args.stem}.json"
    txt_path = output_dir / f"{args.stem}.txt"
    srt_path = output_dir / f"{args.stem}.srt"

    if not json_path.exists():
        print(f"ERROR: Datei nicht gefunden: {json_path}")
        sys.exit(1)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    speakers = data.get("metadata", {}).get("speakers", [])
    segments = data.get("segments", [])

    if not speakers:
        print("Keine Sprecher in der JSON-Datei gefunden.")
        sys.exit(1)

    print(f"\n=== Sprecher-Identifikation: {args.stem} ===")
    print(f"  {len(speakers)} Sprecher gefunden: {', '.join(speakers)}")
    print("\nFür jeden Sprecher werden Sprechblöcke angezeigt.")
    print("Namen eingeben zum Zuweisen, Enter für mehr Blöcke, '-' zum Überspringen.\n")

    mapping = {}
    for i, speaker_id in enumerate(speakers, 1):
        name = identify_speaker(speaker_id, i, len(speakers), segments)
        if name:
            mapping[speaker_id] = name
        else:
            print(f"  → {speaker_id} wird nicht umbenannt.")

    if not mapping:
        print("\nKeine Ersetzungen vorgenommen.")
        sys.exit(0)

    # Summary
    print("\n" + "─" * 60)
    print("Folgende Ersetzungen werden vorgenommen:")
    for old, new in mapping.items():
        print(f"  {old} → {new}")
    skipped = [s for s in speakers if s not in mapping]
    for s in skipped:
        print(f"  {s} → (unverändert)")

    print()
    try:
        confirm = input("Fortfahren? [J/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nAbgebrochen.")
        sys.exit(0)

    if confirm not in ("", "j", "ja", "y", "yes"):
        print("Abgebrochen.")
        sys.exit(0)

    # Apply to JSON
    data = apply_replacements(data, mapping)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Aktualisiert: {json_path}")

    # Apply to TXT
    if txt_path.exists():
        txt = txt_path.read_text(encoding="utf-8")
        for old, new in mapping.items():
            txt = txt.replace(old, new)
        txt_path.write_text(txt, encoding="utf-8")
        print(f"  Aktualisiert: {txt_path}")

    # Apply to SRT
    if srt_path.exists():
        srt_content = srt_path.read_text(encoding="utf-8")
        for old, new in mapping.items():
            srt_content = srt_content.replace(f"[{old}]", f"[{new}]")
        srt_path.write_text(srt_content, encoding="utf-8")
        print(f"  Aktualisiert: {srt_path}")

    print("\nFertig.")


if __name__ == "__main__":
    main()
