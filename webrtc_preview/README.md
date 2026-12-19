# Live translation preview

A local page that plays a video in Chrome or Edge, has OpenAI `gpt-realtime-translate` interpret it live, and saves an MP4 with the translated voice.
Use it to hear quickly how a language sounds. It interprets on the fly: it cannot follow a checked translation, keep one voice per speaker or fit lines to their time. `dub_video.py` does that.

## Use

```powershell
pip install -e .[preview]
python webrtc_preview/server.py
```

Open http://127.0.0.1:8765, choose the video and the language, and press **Translate and save MP4**. It takes as long as the video lasts.

The key is read from `OPENAI_API_KEY` in the environment or in `.env`. The page receives only a short-lived key.
The sound of the video is sent to OpenAI, at about $0.034 per minute on 2026-12-19. This tool has no spending limit, so try a short clip first.
The voice in the result is AI-generated. Say so when you publish it.

## Languages

English, Spanish, German and Hindi. To add one, extend `SUPPORTED_LANGUAGES` in `server.py` and the list in `static/index.html`.

## Timing

The page measures the delay of the connection and removes it. If the voice is still 300 ms late, enter `300` under **Manual sync adjustment** and run it again. A negative number moves the voice later.
