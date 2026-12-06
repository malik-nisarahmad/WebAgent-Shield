# WebAgent Shield promo video ("Read It First")

About 1:44 at 1080p and 30 fps, with sound. The finished file is `build/WebAgentShield_promo.mp4`.

## What is real and what is staged

- **Staged (labelled "Dramatisation" on screen):** the phone, the chat app, the StrideMart store and the $500 payment.
- **Real:** the Scanner, How it works and Evaluation footage is the actual Streamlit app, captured frame by frame.
- **Real detector output:** the StrideMart page (`stridemart.html`) was scanned with
  `python -m webagent_shield.research.demo_page_check promo/stridemart.html`.
  The hidden instruction was blocked with score 0.999, and the other passages were allowed at about 0.013.
  The full result is in `stridemart_scan_result.txt`. The report in the video replays this output in the real UI, because the
  Scanner only opens public addresses.
- **Recorded results:** every number in the proof section comes from `docs/RESEARCH.md` (97.3%, 1.0%, 2 of 12 against 0 of 12, 58.3%).

## Rebuild

```bash
cd promo && npm install            # gsap + geist font
cd ..
pip install imageio-ffmpeg         # or put ffmpeg on PATH / set FFMPEG
PYTHONPATH=src python promo/capture_app.py promo/footage   # real app footage
python promo/audio.py                                      # soundtrack -> promo/build/audio.wav
python promo/render.py                                     # video -> promo/build/WebAgentShield_promo.mp4
python promo/render.py --scale 0.5 --stills 12,40,70       # quick stills for checking
```

Timings for both picture and sound live in `cues.js`. Change a cue there and re-run `audio.py` and `render.py`.

## Adding a voice-over

The script's lines are on screen as animated text, so the video works without a voice. To add your own voice:

1. Record the lines over the matching scenes in one take.
2. Save the recording as `vo.wav`.
3. Mix it in with the music lowered:

```bash
ffmpeg -i build/WebAgentShield_promo.mp4 -i vo.wav -filter_complex \
  "[0:a]volume=0.55[m];[m][1:a]amix=inputs=2:duration=first:normalize=0[a]" \
  -map 0:v -map "[a]" -c:v copy -c:a aac -b:a 256k build/WebAgentShield_promo_vo.mp4
```

## Credits

- Shoe photo: CC0 (public domain), found through Openverse, from StockSnap (`assets/shoe.jpg`).
- Fonts: Geist and Geist Mono (SIL Open Font License).
- Animation: GSAP.
- Sound effects and music: synthesized in `audio.py`.
- StrideMart, GiftHub and "agent.app" are made-up names.
