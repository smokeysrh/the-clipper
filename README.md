# The Clipper: a free, open-source AI video clipper for streams and long videos

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

The Clipper is a free, open-source AI video clipper. It turns streams and long videos into vertical 9:16 clips for YouTube Shorts, TikTok and Instagram Reels, with burned-in captions, on your own computer. It finds the moments worth a clip, cuts them, and holds every clip for your approval, so nothing posts without your say. MIT licensed.

![The Clipper, a free, open-source AI video clipper, shown as a tiny robot barber giving a three-hour stream a haircut in eight steps: transcribes every word, finds the best moments, trims the pauses, joins the good parts, makes it vertical, burns in captions, writes the title, waits for your yes](docs/media/demo.gif)

*The whole job, in the order it happens.*

- **Free and MIT licensed.** No fee, and nothing goes to a server of ours.
- **Runs on your own computer.** You bring your own AI account (Claude Code or Codex) or OpenRouter key.
- **You decide what posts.** The Shorts pipeline holds every clip in a review queue until a person says yes. The desktop app posts only a clip you pick, or clips you put in an Automations queue for the daily times you set.
- **Two ways in.** A desktop clip app for video files, YouTube links and public Twitch VODs, and a `shorts/` pipeline built for finished stream recordings.

## What does The Clipper do?

- Finds the moments worth a Short. The pipeline's picker is tuned for stream recordings: a setup and its payoff, the energy, what's on screen.
- Cuts vertical 9:16 clips with burned-in captions, trims the pauses and joins the good parts with jump cuts.
- Draws a hook card with the title, and can add sound effects and emoji pops.
- Writes each Short's title and its own YouTube and TikTok words with an AI command line you already have (Claude Code or Codex), guided by a built-in hook guide.
- Puts every Short in a review queue. Nothing posts until a person approves it.
- Posts approved Shorts through Zernio if you want it to. Or post them yourself.
- Say "clip that" on stream right after a moment, and that moment becomes a Short for sure. The clips are cut from the finished recording.

## How do I set it up?

**With your AI agent (the easy way).** Clone the repo and ask your agent to set it up:

```bash
git clone https://github.com/smokeysrh/the-clipper
cd the-clipper
```

> Set up The Clipper for me. Read `AGENTS.md` and `shorts/AGENTS.md`, ask me what you need, and check each step.

The guides tell your agent what to ask you (where your recordings live, which platforms, your look, your sounds), how to install and test, and what every error means. Keys never go in chat: you type them into the env file yourself.

**By hand.** The desktop app:

```bash
python3.12 -m venv engine/.venv
engine/.venv/bin/pip install --require-hashes -r engine/requirements.lock
npm ci
npm run dev
```

The Shorts pipeline (Linux):

```bash
cd shorts
export SHORTS_ENGINE_DIR="$PWD/.."        # the engine lives at the repo root
bash ../scripts/setup-local-whisper.sh    # local speech-to-text, once (downloads the model)
cp config.example.json config.json        # fill it in
python3 review.py list --status all       # the config loads and the queue opens
python3 clip_job.py --source ~/recordings/stream.mp4
python3 review.py list                    # then: show, approve or reject each Short
```

The full config reference, the engine paths it needs and the daily run are in [`shorts/AGENTS.md`](shorts/AGENTS.md).

## What does it need?

| | Desktop app | Shorts pipeline |
|---|---|---|
| Systems | macOS and Linux for development; Windows is experimental | Linux with a systemd user session |
| Software | Node.js 22, Python 3.12, FFmpeg with the `ass` filter | Python 3.10 or newer, the engine checkout, FFmpeg with the `ass` and `drawtext` filters |
| AI | Your own OpenRouter key | Claude Code or Codex, installed and signed in by you |
| Speech to text | Through OpenRouter | Local Whisper on your machine (a model download of about 1.6 GB; it uses an NVIDIA GPU when there is one, the CPU otherwise) |

It runs from source. There are no signed installers; see [docs/RELEASING.md](docs/RELEASING.md) to package your own.

## Which part do I want?

### The desktop app (repo root): long video or Twitch VOD to Shorts

An Electron app with a Python clipping engine. Drop in a video file, a YouTube link or a public Twitch VOD. It transcribes the audio, finds the strongest moments, cuts them to 9:16 and burns in word by word captions in one of nine styles, each with a live preview. Finished clips land in the Library; Jobs shows what's running. You can connect social accounts through Zernio and post or schedule a clip you pick, to TikTok, YouTube, Instagram Reels, Facebook, X, LinkedIn or Threads.

The app uses AI models through OpenRouter for transcription and for choosing moments, so it needs your own OpenRouter key. Keys are kept in your operating system's secure storage.

### The Shorts pipeline (`shorts/`): a stream clipper for finished recordings

Built for one job: a stream ends, Shorts come out. A watcher picks up the newest finished recording once a day, or you hand it a file. It transcribes on your machine with local Whisper, asks your AI command line to pick the moments, cuts the Shorts and queues one draft per platform (YouTube and TikTok) for review. You approve, reject, edit or recut each one with `review.py`. Posting through Zernio is optional and off by default.

Your recordings can live on the same machine or on another PC on your private network; `shorts/windows/SETUP-STEPS.md` covers sharing them from Windows.

## What can I make my own?

**Sounds.** Bleeps over swear words and sound effects come from a pack folder you supply: any service, library or recording you have the rights to. The format is a short `pack.json` plus the sound files; see [`shorts/packs/README.md`](shorts/packs/README.md). A small example pack of generated tones ships so you can see it work. No pack is fine too: covered words become silent cuts.

**Looks.** A theme is a folder with a `theme.json`: two colours, a font and an optional logo for the watermark. The default theme is neutral, with no logo and no watermark; a watermark appears only if you add a logo. An example theme ships next to it. See [`shorts/themes/README.md`](shorts/themes/README.md).

**Writer.** Titles and captions come from the built-in plain writer, or from your own writer program (`copy.engine: command`). Your program reads one JSON request and prints one JSON reply, and the pipeline checks its words against the same rules. Your style notes and the hook guide ([`shorts/guides/hooks.md`](shorts/guides/hooks.md)) go to either one.

Becky, our AI social media manager, isn't out yet. When she is, she'll plug in as that writer and write your Shorts in your voice: https://grindsquadai.com

## What leaves my computer?

Nothing goes to a server of ours. What does leave depends on the part you run.

**Shorts pipeline.** Transcription and cutting run locally. What leaves:

- Calls to the AI command line you chose (Claude Code or Codex). They carry transcript text and still frames from the clips, and go to that tool's model provider.
- If you turn on posting, approved Shorts and their words go to Zernio. The optional YouTube replay tidy up and first week stats talk to Google with your sign in.
- If you give it a link instead of a file, it downloads from that site.

**Desktop app.** Audio and transcript text go to OpenRouter for transcription and moment picking (sampled video frames, when a video has no speech). Links are downloaded from their site. If you connect Zernio, the clips you post or schedule go there.

The app keeps your keys in your operating system's secure storage; the pipeline keeps them in an env file only you can read.

## Licence and credits

The Clipper is released under the [MIT License](LICENSE). Copyright (c) 2026 GrindSquad.

[Based on BridgeClip by BridgeMind (MIT)](https://github.com/bridge-mind/bridgeclip). Not affiliated with or endorsed by BridgeMind. Both copyright notices are in [LICENSE](LICENSE). Bundled fonts, the face model and the emoji graphics keep their own licences ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [`shorts/emoji/THIRD_PARTY.md`](shorts/emoji/THIRD_PARTY.md)).

Issues and pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems through [SECURITY.md](SECURITY.md).
