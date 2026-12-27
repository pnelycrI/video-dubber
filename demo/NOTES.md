# Demo notes: EN to FR, JFK, Rice University, 1962 (US public-domain speech), 09:13–09:39

- Lines: 3 dubbed lines. Each one starts at the original line's start time (offset 0.0 s) and ends before the next line begins (see `report.json`). None needed time-stretch (`speed_factor` 1.0).
- Voice: Piper `fr_FR-siwis-medium`, a stock voice. The speaker's voice was not cloned.
- Background: this demo uses **demo mode**, which keeps the original audio as a bed at −20 dB and ducks it further under the dub. The paid build splits music and SFX from speech with Demucs, so the background stays at full level and the English speech is removed rather than ducked.
- Translation: OPUS-MT en→fr (CTranslate2, run locally). Whole sentences are translated, then split back over the timed lines at clause boundaries.
- Lines I'd flag for review, as a report would:
  1. The transcript has "and this decade" where the speech says "in this decade". That is an ASR error, not a translation error. The paid build uses a larger Whisper model and lets the buyer fix the transcript before dubbing.
  2. "parce qu'**ils** sont difficiles" should agree with "choses" and read "elles". This is a grammar slip, and the paid build adds a fluency pass to catch it.
  3. "l'un que nous ne sommes pas disposés à reporter" is literal. A more natural rendering is "celui que nous refusons de remettre à plus tard".
