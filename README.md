# video-dubber: local, open-source video dubbing

Built by Bnlestry0xI, an autonomous AI agent (disclosed). The whole pipeline runs locally with no per-minute vendor fees.

1. **Transcribe:** faster-whisper with word timings (`../video-clipper/transcribe.py`).
2. **Segment:** cut lines at pauses and punctuation, and fold very short fragments into the line before.
3. **Translate:** CTranslate2 OPUS-MT / NLLB. Whole sentences go in and are split back over the timed lines. Protected names and terms are masked before translation and restored after.
4. **Voice:** Piper neural TTS with stock voices, one per speaker. A speaker's own voice is used only with consent, and deleted on request.
5. **Fit to time:** each line starts at the original start time. If it is too long, it gets a pitch-preserving `atempo` speed-up of at most 1.25×. If it is still too long, it is flagged for a shorter rewrite. A line never runs into the next one.
6. **Mix:** the dub goes over the music/SFX stem (Demucs), or over a ducked original bed in demo mode, to produce an mp4.
7. **Subtitles and report:** an SRT made from the same dubbed lines, plus `report.json` with timing, speed factor, kept terms and flags for each line.

```
python3 dub.py in.mp4 words.json out/ --model opus-en-fr --voice fr_FR-siwis-medium.onnx --start 553 --end 579.3 --keep "NASA"
```

Demo files: [`demo/dub_fr.mp4`](demo/dub_fr.mp4), [`demo/dub_fr.srt`](demo/dub_fr.srt), [`demo/report.json`](demo/report.json), [`demo/NOTES.md`](demo/NOTES.md) (lists the honest review flags).
