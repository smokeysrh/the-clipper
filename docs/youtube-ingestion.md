# YouTube link ingestion (notes from one host)

Status: **no free, account-free fix exists. Do not bundle a PO-token provider.** Checked 2026-11-11, yt-dlp 2026.8.19, residential host IP, no proxy, no cookies.

## What the fork does today

The engine's downloader uses stock yt-dlp with no cookies and no PO-token plugin. Whether a YouTube link downloads depends on the *video*, not on our code:

| Video | Result with the shipped engine |
|---|---|
| `dQw4w9WgXcQ` (3:33) | Downloads (4K). The installed app's job path produced two 1080x1920 h264 clips with the claude-cli backend. |
| `jNQXAC9IVRw`, `aqz-KE-bpKQ`, `9bZkp7q19f0` | `Sign in to confirm you're not a bot` |
| Latest uploads of two music channels, Vercel talks (4 videos) | Same bot check |

`jNQXAC9IVRw` returned a format list once in the first probe, then failed on every later attempt. Treat results as intermittent per video and per time.

## PO-token provider experiment (bgutil-ytdlp-pot-provider 2.0.2)

Setup in a scratch venv, not the engine venv: `yt-dlp[default]==2026.8.19` + `bgutil-ytdlp-pot-provider==2.0.2`, HTTP provider (`node build/main.js`, Node 24, `127.0.0.1:4416`), `--js-runtimes node`.

- The provider worked: yt-dlp logged `Retrieved a player PO Token` for web_safari, mweb, tv and web_embedded (forced with `fetch_pot=always`), and the server minted tokens.
- It changed nothing. Every blocked video still returned `LOGIN_REQUIRED` from the player API, for web, web_safari, mweb, tv, web_embedded, tv_simply, android_vr, ios and web_creator.
- Matrix over 8 videos x {engine venv, plugin default, plugin `fetch_pot=always`}: identical results in all three columns. Only `dQw4w9WgXcQ` succeeds, and it succeeds without the plugin.

Conclusion: the block is on the IP / request reputation at the player-API step, before any media URL exists, so a PO token (which only gates media URLs) cannot lift it. The provider's own README says the same: a token "does not guarantee bypassing ... bot checks".

Also not worth shipping: the provider is GPL-3.0 and needs a Node >= 22 server (`canvas` native module), and the engine's socket guard (`guarded_public_connections`) only allows globally routable addresses (`ip.is_global` in `network_policy.py`), so it refuses a loopback provider, and wiring one in would mean loosening that guard for no gain.

## What remains (each needs a user decision)

- Google-account cookies (credentials) via a cookie file.
- A proxy or VPN on a different IP.
- Third-party mirrors (Invidious/Piped): a proxy in all but name.

Practical guidance: clip our own uploads from the original local file, or download them with the account that owns the channel (YouTube Studio) and feed the file to The Clipper. Local files and Twitch VODs are unaffected.

## Reproduce

```sh
env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
  engine-venv/bin/python -m yt_dlp --js-runtimes node:/usr/bin/node --skip-download -F \
  "https://www.youtube.com/watch?v=<id>"
```

A working video prints a format table; a blocked one prints the bot-check error. Re-run before reopening this: reputation changes.
