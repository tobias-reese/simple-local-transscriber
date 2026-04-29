# Meeting Transcriber

Lokale, GPU-beschleunigte Transkription von Meeting-Aufnahmen mit automatischer Sprecher-Erkennung.

**Pipeline:** faster-whisper → wav2vec2 Wort-Alignment → pyannote Diarisierung → TXT / JSON / SRT

---

## Voraussetzungen

- NVIDIA GPU (getestet: RTX 4060, 8 GB VRAM)
- Python 3.10 via pyenv (`~/.pyenv/versions/3.10.19`)
- ffmpeg installiert
- HuggingFace Account (kostenlos, für pyannote-Modelle)

---

## Einrichtung (einmalig)

### 1. HuggingFace vorbereiten

Im Browser folgende Seiten öffnen und jeweils die Lizenz akzeptieren:

- Account erstellen: https://huggingface.co/join
- https://huggingface.co/pyannote/speaker-diarization-community-1 → "Agree and access repository"
- https://huggingface.co/pyannote/segmentation-3.0 → "Agree and access repository"
- Token erstellen (Read-Scope): https://huggingface.co/settings/tokens

### 2. Umgebung einrichten

```bash
cd /home/sickboy/ai/transcriber
./setup.sh
# → Token eingeben wenn gefragt
```

Das Skript installiert PyTorch (CUDA), WhisperX und alle Abhängigkeiten in einem isolierten venv.

---

## Workflow

### Schritt 1: Transkribieren

```bash
./venv/bin/python transcribe.py "Aufnahme.wav" --min-speakers 4 --max-speakers 8
```

Ausgabe landet in `output/`:

| Datei | Inhalt |
|---|---|
| `Aufnahme.txt` | Lesbares Protokoll, nach Sprecher-Turns gruppiert |
| `Aufnahme.json` | Vollständige Segment- und Wort-Ebene mit Timestamps und Konfidenz-Scores |
| `Aufnahme.srt` | Untertitel-Format für Videoplayer |

### Schritt 2: Sprecher benennen

```bash
./venv/bin/python identify_speakers.py Aufnahme
```

Das Script zeigt für jeden erkannten Sprecher Textblöcke an und fragt nach dem Namen:

```
Sprecher 1/4: SPEAKER_00
────────────────────────────────────────────────────────────
  [00:00:01]  Eine Sache vorweg würde ich kurz sagen wollen...
  [00:02:14]  Dann kommen wir zum nächsten Punkt...
  ...

  Name eingeben (Enter = nächste 5 Blöcke, '-' = überspringen): Maria Müller
```

Nach Abschluss werden alle drei Ausgabedateien aktualisiert.

---

## Optionen

### transcribe.py

```
python transcribe.py <audio_file> [optionen]

  --model           Whisper-Modell: tiny, base, small, medium, large-v2, large-v3
                    (default: large-v3)
  --language        Sprach-Code (default: de)
  --min-speakers    Mindestanzahl Sprecher (Hinweis für Diarisierung)
  --max-speakers    Höchstanzahl Sprecher (Hinweis für Diarisierung)
  --vocabulary      Pfad zu TXT-Datei mit priorisierten Wörtern (ein Wort pro Zeile)
  --compute-type    float16 oder int8 (int8 = weniger VRAM, minimal weniger Genauigkeit)
  --batch-size      Batch-Größe (default: 16; bei VRAM-Fehler: 8 oder 4)
  --hf-token        HuggingFace Token (alternativ: HF_TOKEN Umgebungsvariable)
  --output-dir      Ausgabe-Verzeichnis (default: ./output)
```

### identify_speakers.py

```
python identify_speakers.py <stem> [--output-dir ./output]

  stem              Dateiname ohne Endung (z.B. Mitschnitt_Vorstandssitzung)
  --output-dir      Verzeichnis mit den Ausgabedateien (default: ./output)
```

---

## Vokabular / Hotwords

Für Eigennamen, Fachbegriffe oder Abkürzungen die häufig falsch erkannt werden,
kann eine Vokabular-Datei übergeben werden:

```
# vocabulary.txt
Vorstandssitzung
Geschäftsführer
Müller
GmbH
DSGVO
```

```bash
./venv/bin/python transcribe.py "Aufnahme.wav" --vocabulary vocabulary.txt
```

Whisper priorisiert diese Wörter beim Decoding. Wirkung ist am stärksten bei
Wörtern die im Trainingskorpus selten vorkommen (Eigennamen, Abkürzungen).

---

## VRAM-Verbrauch

| Stufe | Modell | VRAM |
|---|---|---|
| Transkription | faster-whisper large-v3 (float16) | ~3.0 GB |
| Wort-Alignment | wav2vec2 German | ~1.5 GB |
| Diarisierung | pyannote/speaker-diarization-community-1 | ~1.5 GB |

Die Stufen laufen sequentiell, Modelle werden nach jeder Stufe freigegeben.
Peak-Verbrauch: ~3 GB. Bei OOM-Fehlern: `--compute-type int8 --batch-size 8`

---

## Laufzeit (RTX 4060, large-v3)

| Aufnahme-Länge | Transkription | Alignment | Diarisierung | Gesamt |
|---|---|---|---|---|
| 5 Minuten | ~1 Min | ~1 Min | ~2 Min | ~4 Min |
| 2 Stunden | ~15 Min | ~8 Min | ~25 Min | ~50 Min |

---

## Hinweise

- **Sprecher-Labels** sind nach der Transkription anonym (`SPEAKER_00`, `SPEAKER_01`, ...).
  Benennung mit `identify_speakers.py`.
- **Sprache** wird automatisch erkannt; `--language de` erzwingt Deutsch und ist schneller.
- **min/max-speakers**: Je enger der bekannte Bereich, desto besser die Diarisierung.
  Bei unbekannter Anzahl weglassen — pyannote erkennt sie automatisch.
- Die Warnungen zu `torchcodec` und `TensorFloat-32` beim Start sind harmlos.
