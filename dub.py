#!/usr/bin/env python3
"""Local, open-source video dubbing.

faster-whisper word timings -> lines -> CTranslate2 OPUS-MT translation (protected terms kept)
-> Piper TTS stock voice -> each line fitted into its original slot (atempo <= 1.25x, never overlapping
the next line) -> mix -> mp4 + SRT + report.

Usage: python3 dub.py VIDEO WORDS.json OUTDIR --model opus-en-fr --voice voices/fr_FR-siwis-medium.onnx
                      [--start S --end E] [--keep "NASA,Rice"] [--bg-db -20] [--stems music.wav]
  --stems: a music/SFX stem from Demucs (production). Without it the demo ducks the original
           speech under the dub (bg-db), which keeps music and SFX audible but at a lower level.
"""
import argparse, json, os, re, subprocess, wave
import numpy as np

FF = "ffmpeg"


def lines_from_words(words, s0, s1, gap=0.6, max_len=9.0):
    ws = [w for w in words if w["s"] >= s0 and w["e"] <= s1]
    out, cur = [], []
    for i, w in enumerate(ws):
        cur.append(w)
        nxt = ws[i + 1] if i + 1 < len(ws) else None
        brk = (nxt is None or nxt["s"] - w["e"] >= gap or re.search(r"[.!?,;]$", w["w"].strip()) and cur[-1]["e"] - cur[0]["s"] > 3.5
               or cur[-1]["e"] - cur[0]["s"] >= max_len)
        if brk:
            out.append({"s": cur[0]["s"], "e": cur[-1]["e"], "src": "".join(x["w"] for x in cur).strip()})
            cur = []
    merged = []  # fold very short fragments into the previous line so no dub line is too short to voice
    for l in out:
        if merged and (l["e"] - l["s"] < 1.5) and l["s"] - merged[-1]["e"] < 1.2:
            merged[-1]["e"] = l["e"]; merged[-1]["src"] += " " + l["src"]
        else:
            merged.append(l)
    return merged


def translate(lines, model_dir, keep):
    """Translate whole sentences (better than fragments), then split each translation back
    over its source lines in proportion to their spoken duration, so timing is preserved."""
    import ctranslate2, sentencepiece as spm
    tr = ctranslate2.Translator(model_dir, device="cpu", compute_type="int8")
    sp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir, "source.spm"))
    tp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir, "target.spm"))
    groups, cur = [], []
    for i, l in enumerate(lines):
        cur.append(l)
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if nxt is None or re.search(r"[.!?]$", l["src"]) or nxt["s"] - l["e"] > 1.0:
            groups.append(cur); cur = []
    for g in groups:
        txt = " ".join(l["src"] for l in g)
        masks = {}
        for k, term in enumerate(keep):  # protected names/terms are swapped for placeholders and restored
            if term and re.search(r"\b" + re.escape(term) + r"\b", txt, re.I):
                ph = f"ZZ{k}"
                masks[ph] = term
                txt = re.sub(r"\b" + re.escape(term) + r"\b", ph, txt, flags=re.I)
        toks = sp.encode(txt, out_type=str)
        r = tr.translate_batch([toks], beam_size=4, no_repeat_ngram_size=4, max_decoding_length=int(len(toks) * 2 + 10))
        out = tp.decode(r[0].hypotheses[0])
        for ph, term in masks.items():
            out = out.replace(ph, term)
        out = re.sub(r"\.{2,}", ".", out).strip()
        tw = out.split()
        durs = [max(0.3, l["e"] - l["s"]) for l in g]
        tot, pos = sum(durs), 0
        CONJ = {"et", "mais", "parce", "que", "qui", "car", "y", "pero", "porque", "and", "but", "und", "aber", "weil", "l'un", "l'autre"}
        acc = 0.0
        for j, l in enumerate(g):
            if j == len(g) - 1:
                end_i = len(tw)
            else:
                acc += durs[j]
                t = round(len(tw) * acc / tot)
                cands = range(max(pos + 1, t - 4), min(len(tw) - 1, t + 4) + 1)
                # prefer clause boundaries (after a comma, before a conjunction) near the proportional point
                end_i = min(cands, key=lambda p: abs(p - t) - (3 if tw[p - 1].endswith((",", ";", ":")) else 0)
                            - (1.5 if tw[p].lower().strip(",") in CONJ else 0)) if cands else t
            l["tgt"] = " ".join(tw[pos:end_i]).strip() or "…"
            l["terms_kept"] = [x for x in masks.values() if x.lower() in l["tgt"].lower()]
            pos = end_i
    return lines


def tts(text, voice, path):
    subprocess.run(["python3", "-m", "piper", "-m", voice, "-f", path, "--", text], check=True, capture_output=True)
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


def fit(path, dur, slot, out):
    """Speed up (pitch-preserving) to fit the slot, capped at 1.25x. Returns (factor, new_duration)."""
    f = 1.0 if dur <= slot else min(1.25, dur / slot)
    subprocess.run([FF, "-loglevel", "error", "-i", path, "-filter:a", f"atempo={f:.3f}", "-ar", "24000", "-ac", "1", "-y", out], check=True)
    return f, dur / f


def srt_time(t):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("words"); ap.add_argument("outdir")
    ap.add_argument("--model", required=True); ap.add_argument("--voice", required=True)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--keep", default=""); ap.add_argument("--bg-db", type=float, default=-20)
    ap.add_argument("--stems"); ap.add_argument("--lang", default="fr")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    words = json.load(open(a.words))["words"]
    end = min(a.end, words[-1]["e"] + 1)
    lines = translate(lines_from_words(words, a.start, end), a.model, [k.strip() for k in a.keep.split(",") if k.strip()])
    base = a.start
    seg_len = end - a.start
    sr = 24000
    track = np.zeros(int(seg_len * sr) + sr, np.float32)
    report = {"language": a.lang, "lines": [], "background": "Demucs music/SFX stem" if a.stems else f"original audio ducked to {a.bg_db} dB under the dub (demo mode)"}
    for i, l in enumerate(lines):
        nxt = lines[i + 1]["s"] if i + 1 < len(lines) else end
        slot = (nxt - l["s"]) - 0.05  # never run into the next line
        raw = os.path.join(a.outdir, f"_l{i}.wav"); fitp = os.path.join(a.outdir, f"_f{i}.wav")
        d, _ = tts(l["tgt"], a.voice, raw)
        f, nd = fit(raw, d, slot, fitp)
        with wave.open(fitp) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        maxn = int(slot * sr)
        overflow = len(pcm) > maxn
        pcm = pcm[:maxn] if overflow else pcm
        if overflow:  # fade the clipped tail; flagged in the report for a shorter rewrite
            n = min(len(pcm), int(0.08 * sr)); pcm[-n:] *= np.linspace(1, 0, n)
        o = int((l["s"] - base) * sr)
        track[o:o + len(pcm)] += pcm
        report["lines"].append({"start": round(l["s"], 2), "end": round(l["s"] + min(nd, slot), 2), "original": l["src"], "dubbed": l["tgt"],
                                "start_offset_s": 0.0, "speed_factor": round(f, 2), "terms_kept": l["terms_kept"],
                                "flag": "dub longer than slot even at 1.25x: tail trimmed, shorter rewrite needed" if overflow else ""})
        os.remove(raw); os.remove(fitp)
    dub = os.path.join(a.outdir, "_dub.wav")
    with wave.open(dub, "w") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
    # SRT from the same dubbed lines
    srt = os.path.join(a.outdir, f"dub_{a.lang}.srt")
    with open(srt, "w") as fh:
        for k, l in enumerate(report["lines"], 1):
            fh.write(f"{k}\n{srt_time(l['start'] - base)} --> {srt_time(l['end'] - base)}\n{l['dubbed']}\n\n")
    out = os.path.join(a.outdir, f"dub_{a.lang}.mp4")
    if a.stems:
        fc = "[2:a]volume=1.0[bg];[1:a]volume=1.6[d];[bg][d]amix=inputs=2:duration=first:normalize=0[a]"
        inputs = ["-i", a.stems]
    else:
        # duck the original under the dub with a sidechain compressor, plus a fixed bed level
        fc = (f"[0:a]volume={10 ** (a.bg_db / 20):.3f}[bg0];[1:a]asplit[d][sc];"
              f"[bg0][sc]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=300[bg];"
              f"[bg][d]amix=inputs=2:duration=first:normalize=0[a]")
        inputs = []
    subprocess.run([FF, "-loglevel", "error", "-ss", f"{a.start:.2f}", "-t", f"{seg_len:.2f}", "-i", a.video, "-i", dub, *inputs,
                    "-filter_complex", fc, "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", "-y", out], check=True)
    os.remove(dub)
    json.dump(report, open(os.path.join(a.outdir, "report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
