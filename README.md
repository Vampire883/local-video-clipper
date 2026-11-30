# Local Video Clipper

**Local auto-clipper for interviews, podcasts, tutorials, gameplay and other videos.** It finds highlights, cuts vertical 9:16 Shorts, and can burn in hook titles and customizable word-timed captions. Use a video file or paste a YouTube link.

Requires **Python 3.10+** and **FFmpeg**. Run `python -m pip install -r requirements.txt` to add local speech recognition, face-aware framing, and YouTube downloads. Local files can still be scanned and exported without those packages.

---

## Quick start

```bash
python local_video_clipper.py               # opens the dashboard in your browser
python local_video_clipper.py interview.mp4 # or go straight to the CLI
```

### The dashboard

A local editing workspace with light and dark themes (served on `127.0.0.1`, protected by a per-launch token):

1. In **Your media**, click **Import media** to open the system file picker. Choose a video, then click **Scan for highlights**. The arrow beside **Import media** also offers **Paste a file path** and **YouTube link**.
2. To find clips beyond the scan picks, open **Highlights → Find clips by prompt**. Search the full transcript for a topic, name, or quote. Use **Watch** to play a result in the source, then **Add clip** to include it in the draft. The search uses local word matching by default, and can reuse Gemini or OpenRouter for ranking when selected. It transcribes the source first if needed.
3. Select a highlight in the **Timeline** or **Clips** panel. Drag its trim handles, enter start and end times in seconds, or use **Set start here / Set end here** (**I / O**) at the playhead. Use the frame buttons or **← / →** to step through footage, and enable **Snap to playhead** to snap a dragged edge near the playhead.

   Use **Split here** to cut the selected part, or scrub to unused source footage and choose **Add part here**. Use **Move earlier**, **Move later**, and **Remove part** to set playback order. The checkboxes under **Highlights** choose what to export.
4. Change the title in **Clips** and choose the aspect ratio and crop in **Format**. In 9:16, **Follow speaker** uses local face and mouth motion to pan toward the visible speaker. It uses the manual crop position during gaps in tracking and **Blur fill** when it finds no face. **Auto frame** centers reliably detected solo faces and keeps the entire picture in wider shots. **Export preview** shows the rendered parts with their crop, title, and burned captions. The optional **Safe-area guide** is visible only while editing.
5. In **Captions**, edit the timed text for the selected clip and press Enter to insert a line break. If the source hasn't been transcribed yet, click **Generate captions**. The same cues follow the part order in the preview, burned captions, and optional `.srt` download. **Universal** applies Pop, Yellow, Bottom, and Outline on; use **Burn captions into video** to turn burning on separately.
6. Wait for **Saved**, then reopen the draft from **Your media → Projects**, including after restarting the app. **Undo / Redo** (**Ctrl+Z / Ctrl+Shift+Z**) work during the current editing session. Click **Export** to render the checked highlights and find the MP4s, publishing copy, and enabled SRT downloads in **Exports**.

Projects reference the original source file. Keep it unchanged at the same path and launch the dashboard with the same output folder to reopen a draft. Browser preview works best with H.264 `.mp4` recordings. Other formats can still be scanned and exported.

### Rank highlights with Gemini or OpenRouter Free

Before scanning, open **Clips → Scan settings → Highlight ranking** and choose a provider:

| Provider | API key | Default model |
|---|---|---|
| **Gemini (free tier)** | [Google AI Studio](https://aistudio.google.com/apikey) · `GEMINI_API_KEY` | `gemini-3.1-flash-lite` |
| **OpenRouter Free** | [OpenRouter keys](https://openrouter.ai/settings/keys) · `OPENROUTER_API_KEY` | `openrouter/free` |

Paste the key in the dashboard or set the corresponding environment variable before launching Local Video Clipper. Leave **Model** blank to use the default. For Gemini, use a project on the Free Tier to avoid charges. OpenRouter also accepts a specific model ID ending in `:free`.

Keep **Speech-aware scan** on with `faster-whisper` installed to rank dialogue using transcript excerpts. The app sends excerpts and audio/scene summaries to the selected provider. Its top clips are checked under **Highlights**. If the key is missing, quota is exhausted, or the provider is unavailable, the scan uses local ranking and shows the reason.

After scanning, select a clip and open **Why this highlight?** to see the scan excerpt and ranking reason. Open **Compare rankings** and run Gemini or OpenRouter Free to see their picks alongside Local from the same scan. You can review the picks or use a provider’s selection while keeping your existing clips and edits. **Avoid repeat ideas** and **Favor complete thoughts** are on by default in **Scan settings**.

### Generate publishing copy after export

In **Exports → Publishing copy**, set **Publishing provider** to Gemini or OpenRouter Free. **Follow scan settings** reuses the provider and model from **Clips → Scan settings**. Use a session key from either panel or the provider environment variable from the table above. Pasted keys are not saved with the draft.

Each finished clip gets a **YouTube title**, **YouTube description**, and **social caption**, with individual copy buttons and a `.txt` download. The provider receives the final clip's available transcript (including corrections) and title context. If needed, Local Video Clipper transcribes the kept footage locally. If a provider fails or no key is available, the MP4 still exports with local publishing copy, and the result shows why. You can export with local ranking and cloud publishing copy, or the other way around.

---

## Features

| | |
|---|---|
| **Vertical framing** | Follow speaker pans toward the visible speaker. Auto frame, Blur fill, manual Crop, and Fit are also available. |
| **Prompt discovery** | Search the complete timed transcript and add matching clips to the draft. |
| **Multi-part clips** | Split, trim, reorder, or remove source ranges that play as one clip. |
| **Animated captions** | Word-timed captions burned into the MP4 (`--captions`); optional `.srt` files (`--srt`) |
| **Hook overlay** | Outlined title at the top, optional watermark, and a progress bar along the bottom |
| **Speech-aware scan** | Favors dialogue and phrase boundaries over brief transitions when usable speech is detected |
| **Optional AI ranking** | Gemini or OpenRouter Free ranks the locally detected clips before the top highlights are selected |
| **Publishing copy** | Automatically generates three post fields per exported clip with Gemini, OpenRouter Free, or a local template |
| **Content-aware titles** | Uses a spoken excerpt when available, or the video title and timestamp. Optional rewrites via local Ollama. |
| **Adaptive length** | `--adaptive` varies clip length up to the selected maximum |
| **Global ranking** | `--global-top 10` picks the best 10 across a whole folder |
| **Much faster** | Audio analysis via FFmpeg (no Python loops), scene detection on a small proxy, analysis cached, parallel export, auto GPU encoder (NVENC / VideoToolbox / QSV) |
| **Loudness + polish** | Loudness-normalised audio (−14 LUFS), fades, thumbnails, `--resume` |
| **Neon `index.html`** | Clip vault with a copy button for each publishing field |

## CLI

```bash
# 5 best 30 s clips, blur-fill layout (defaults)
python local_video_clipper.py interview.mp4

# Download a single YouTube video and export with animated captions
python local_video_clipper.py "https://youtu.be/VIDEO_ID" --captions --srt

# Best 10 moments across a folder, variable length, animated captions, branded
python local_video_clipper.py ./recordings --global-top 10 --adaptive --captions --watermark "@yourhandle"

# Just list what it would cut
python local_video_clipper.py session1.mp4 --dry-run

# AI titles from a local Ollama model, re-run without redoing finished clips
python local_video_clipper.py session1.mp4 --llm-model llama3.2 --resume

# Signal-only scan for a video with music and no speech
python local_video_clipper.py concert.mp4 --no-speech-analysis

# Use OpenRouter Free for highlight ranking (set OPENROUTER_API_KEY first)
python local_video_clipper.py interview.mp4 --ranking-provider openrouter --dry-run

# Use local ranking, face-aware vertical framing, and Gemini publishing copy (set GEMINI_API_KEY first)
python local_video_clipper.py interview.mp4 --layout auto --metadata-provider gemini
```

### Options

| Group | Flag | Default | Notes |
|---|---|---|---|
| **Selection** | `--num-clips N` | 5 | per video |
| | `--clip-length S` | 30 | target seconds; dialogue can end earlier at a phrase break |
| | `--lead-in S` | 5 | seconds of build-up before a signal-based peak |
| | `--no-speech-analysis` | speech on | skip transcribing the full source; rank audio and scene changes |
| | `--ranking-provider local\|gemini\|openrouter` | local | optionally rank candidates with an API key from the environment |
| | `--ranking-model ID` | provider default | model override; OpenRouter accepts only its free router or `:free` IDs |
| | `--no-distinct-ideas` / `--no-prefer-context` | both on | allow repeated ideas or turn off the mid-thought penalty |
| | `--adaptive` / `--min-length S` | off / 15 | variable-length clips |
| | `--global-top N` | 0 | best N across a folder, comparing local scores across videos |
| **Look** | `--layout blur\|auto\|follow\|crop\|fit` | `blur` | 9:16 layout |
| | `--focus left\|center\|right\|0-100` | center | manual crop position; fallback position in Follow speaker |
| | `--no-vertical` | | keep 16:9 |
| | `--no-titles` | | hides the burned-in hook title |
| | `--captions` / `--srt` | off | burned-in captions / `.srt` files |
| | `--watermark TEXT` | | e.g. `@handle` |
| | `--no-progress-bar` `--no-fades` `--no-loudnorm` `--no-thumbs` | | switch features off |
| **Speed** | `--encoder auto\|cpu\|nvenc\|videotoolbox\|qsv` | auto | auto tests which actually works |
| | `--jobs N` | 2 | parallel exports |
| | `--resume` | off | skip clips that already exist |
| **Text** | `--game` `--city` `--hashtags` | `#Shorts #Clips` | add optional topic and location tags, or set your own tags |
| | `--metadata-provider ranking\|local\|gemini\|openrouter` | `ranking` | provider for YouTube and social copy after each clip renders |
| | `--metadata-model ID` | ranking model or provider default | publishing model override; OpenRouter accepts free models only |
| | `--llm-model NAME` `--llm-url URL` | off | Ollama titles |
| | `--whisper-model tiny\|base\|small` | tiny | caption accuracy vs. speed |
| **Other** | `--config FILE` | | JSON settings; CLI flags win |
| | `--dry-run` | | list only |
| | `--ui` `--port N` `--no-browser` | | dashboard |

All options also work in a config file — see `config.example.json`.

## Optional extras

- **Speech and captions:** `python -m pip install faster-whisper`. The selected model downloads on first use; transcription runs locally and is cached per video and model. The preview and Activity panel show the current scan step. For a quicker scan using audio levels and scene cuts, turn off **Speech-aware scan**.
- **Face-aware framing:** `python -m pip install opencv-python-headless` enables **Auto frame** and **Follow speaker**. Face detection runs locally.
- **YouTube:** `python -m pip install -U "yt-dlp[default]"` and install a recent Node.js or Deno for YouTube playback challenges. Single-video watch, Shorts, and share links work with videos available for download. Downloads are cached in the output folder under `.cache/youtube/`.
- **AI titles:** install [Ollama](https://ollama.com), `ollama pull llama3.2`, then `--llm-model llama3.2`. It receives the video title and a short transcript excerpt. If Ollama isn't running, Local Video Clipper uses its normal titles.

## How highlight detection works

1. **With speech:** Local Video Clipper ranks sustained dialogue using word timing, favors phrase boundaries, and demotes clips that start mid-thought. It filters near-duplicate transcript wording across different timestamps. Cloud ranking considers candidates throughout the source and can also flag repeated ideas phrased differently. Hook titles come from the clip transcript when available.
2. **Without usable speech:** Local Video Clipper ranks loudness, surges and scene changes. Titles come from the source name or metadata. For videos without audio, it uses scene changes alone.
3. **Review:** Use the dashboard timeline to adjust start, end and title. Turn off **Speech-aware scan** if you want to look for visual or audio highlights in a mixed video. **Animated captions** can still be enabled for export.

## Output

```
clips/
├── session1_clip01_00-15.mp4    # 1080×1920, H.264/AAC, −14 LUFS
├── session1_clip01_00-15.jpg    # thumbnail
├── session1_clip01_00-15.txt    # YouTube title, description, and social caption
├── session1_clip01_00-15.srt    # with --srt
├── session1_clips.json          # full report per source video
├── index.html                   # neon clip vault with copy buttons
├── .cache/                      # cached analysis, transcripts and YouTube downloads
└── .projects/                   # dashboard drafts, in the output folder used to launch the app
```

## Install

1. **Python 3.10+** — [python.org](https://www.python.org/downloads/) (tick "Add Python to PATH" on Windows).
2. **FFmpeg** — Windows `winget install Gyan.FFmpeg` · macOS `brew install ffmpeg` · Linux `sudo apt install ffmpeg`. Reopen your terminal.
3. Clone or download this repository. Optional: `sh install.sh` adds a `local-video-clipper` command (macOS/Linux).

## Testing

```bash
python tests.py             # scoring, input validation, captions, layouts, caching and export
python make_test_video.py   # builds test_input/test_gameplay.mp4 (bursts at ~20 s, ~50 s, ~75 s)
```

## Troubleshooting

- **`FFmpeg not found`** — reopen the terminal after installing; check `ffmpeg -version`.
- **`python` opens the Microsoft Store (Windows)** — use `py local_video_clipper.py`.
- **Dashboard doesn't open** — copy the `http://127.0.0.1:…/?token=…` URL printed in the terminal into a browser. The token is required and changes each launch.
- **Titles use the wrong font** — overlays use the system "Arial" via libass; any installed sans font is substituted automatically.
- **Captions are missing** — check the **Activity** log. Install `faster-whisper` if it is missing. If no speech was recognized, try a larger Whisper model such as `small`.
- **YouTube requires sign-in or says a video is unavailable** — the app can fetch videos that YouTube makes available to the downloader. Use **Local file** if you have a copy.
- **Everything scores low** — your recording may have flat or muted audio; try `--clip-length 15`, or pick moments by hand in the dashboard.
- **A video fails in a folder run** — it's logged as `✗ Failed on …` and the rest continue. Try `ffmpeg -i broken.mp4 -c copy fixed.mp4`.
- **GPU encoder ignored** — `--encoder auto` only uses a hardware encoder if a real test encode succeeds; otherwise it falls back to CPU.

## Privacy

The dashboard listens on `127.0.0.1` only. FFmpeg, Whisper, prompt matching, face tracking, and the default highlight ranking run on your machine. Optional Gemini and OpenRouter ranking sends candidate timestamps, transcript excerpts, audio/scene summaries, and your search prompt (for prompt discovery) to the selected provider. Ranking does not use 2short or upload the video or audio. Cloud publishing copy sends only the final clip transcript and title context. Keys pasted into the dashboard are not saved by the app. YouTube imports and first-time model downloads need internet access. Keep Ollama pointed at localhost if you want title generation to stay local.

## Files

| File | Purpose |
|---|---|
| `local_video_clipper.py` | Engine + CLI + dashboard server (stdlib + FFmpeg) |
| `dashboard.html` | The dashboard UI |
| `tests.py` | Test suite |
| `make_test_video.py` | Synthetic 90 s test video |
| `config.example.json` | All settings |
| `install.sh` | Optional `local-video-clipper` command |
