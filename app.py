# LyricSync - synced .lrc lyrics from any song, on your own GPU
# Copyright (C) 2026 Enzo Quirici
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
LyricSync - local GPU lyrics transcriber -> synced .lrc
Pipeline: BS-RoFormer vocal isolation -> Whisper large-v3 (faster-whisper, CUDA)
          with word timestamps (stable-ts) -> line grouping -> LRC / enhanced LRC.
"""
import os
import re
import html
import shutil
import hashlib
import subprocess
from pathlib import Path

import torch  # import first: puts CUDA/cuDNN DLLs on the search path for ctranslate2

if os.name == "nt":
    _tl = Path(torch.__file__).parent / "lib"
    if _tl.exists():
        os.add_dll_directory(str(_tl))
        os.environ["PATH"] = str(_tl) + os.pathsep + os.environ.get("PATH", "")

import gradio as gr
import stable_whisper
from audio_separator.separator import Separator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
STEMS = OUT / "stems"
PREVIEW = OUT / "preview"
MODELS = ROOT / "models"
for d in (OUT, STEMS, PREVIEW, MODELS):
    d.mkdir(parents=True, exist_ok=True)

SEP_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"

# NVIDIA: Whisper on CUDA in float16. Elsewhere (e.g. macOS / Apple Silicon) CTranslate2 has no GPU
# backend, so Whisper runs on the CPU in int8; vocal isolation still uses MPS via PyTorch.
HAS_CUDA = torch.cuda.is_available()
WHISPER_DEVICE, WHISPER_COMPUTE = ("cuda", "float16") if HAS_CUDA else ("cpu", "int8")
DEFAULT_MODEL = "large-v3" if HAS_CUDA else "large-v3-turbo"  # turbo is ~5x faster on CPU
ACCEL = ("CUDA" if HAS_CUDA else
         "Apple GPU (MPS) for vocals, CPU for Whisper" if torch.backends.mps.is_available() else "CPU")
AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".webm", ".mp4"}

LANGS = {
    "Auto-detect": None, "English": "en", "French": "fr", "Spanish": "es", "Portuguese": "pt",
    "Italian": "it", "German": "de", "Dutch": "nl", "Japanese": "ja", "Korean": "ko",
    "Chinese": "zh", "Arabic": "ar", "Russian": "ru", "Polish": "pl", "Turkish": "tr", "Hindi": "hi",
}

HALLUCINATIONS = [
    "thank you for watching", "thanks for watching", "subscribe", "subtitles by", "amara.org",
    "sous-titres", "sous-titrage", "transcribed by", "copyright", "www.", ".com",
]

# ---------------------------------------------------------------- models
_sep = None
_stem_cache = {}
_whisper = {}


def get_separator():
    global _sep
    if _sep is None:
        _sep = Separator(output_dir=str(STEMS), model_file_dir=str(MODELS),
                         output_format="WAV", output_single_stem="Vocals")
        _sep.load_model(model_filename=SEP_MODEL)
    return _sep


def file_key(path):
    st = os.stat(path)
    return hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:12]


def to_wav(path, key):
    """Decode any format (m4a, opus, ...) to 44.1k stereo WAV with ffmpeg."""
    wav = STEMS / f"{key}_input.wav"
    if not wav.exists():
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", "44100",
                            str(wav)], capture_output=True, text=True)
        if r.returncode != 0:
            raise gr.Error(f"ffmpeg could not read this file: {r.stderr[-300:]}")
    return str(wav)


def isolate_vocals(path):
    key = file_key(path)
    if key in _stem_cache and Path(_stem_cache[key]).exists():
        return _stem_cache[key]
    wav = to_wav(path, key)
    files = get_separator().separate(wav)
    Path(wav).unlink(missing_ok=True)
    vocal = next((f for f in files if "vocals" in Path(f).name.lower()), files[0])
    p = Path(vocal)
    if not p.is_absolute():
        p = STEMS / p.name
    _stem_cache[key] = str(p)
    return str(p)


def get_whisper(name):
    if name not in _whisper:
        _whisper.clear()
        if HAS_CUDA:
            torch.cuda.empty_cache()
        _whisper[name] = stable_whisper.load_faster_whisper(name, device=WHISPER_DEVICE,
                                                            compute_type=WHISPER_COMPUTE)
    return _whisper[name]


# ---------------------------------------------------------------- core
def fmt(t):
    cs = int(round(max(0.0, t) * 100))
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{m:02d}:{s:02d}.{cs:02d}"


HALLUCINATION_LINES = {"thank you", "thank you.", "thanks.", "bye.", "you", "you.", "and i just sent you a link"}


def is_hallucination(text):
    t = text.lower().strip()
    if not re.search(r"\w", t):
        return True
    if t in HALLUCINATION_LINES:
        return True
    if len(t) > 12 and len(set(re.sub(r"\W", "", t))) <= 3:  # "7-7-8-8-9-9-9" style loops
        return True
    return any(h in t for h in HALLUCINATIONS)


def collapse_loops(text):
    """'yeah yeah yeah yeah yeah yeah' -> 'yeah yeah yeah' (keeps up to 3 repeats)."""
    return re.sub(r"\b(.{1,25}?)((?:[\s,\-]+\1\b){2})(?:[\s,\-]+\1\b)+", r"\1\2", text)


def clean_user_lyrics(text):
    """Accepts plain lyrics or a full .lrc: strips [mm:ss] / <mm:ss> tags, [ti:] headers, [Chorus], blanks."""
    lines = []
    for ln in text.splitlines():
        ln = re.sub(r"\[\d+:\d+(?:[.:]\d+)?\]", "", ln)
        ln = re.sub(r"<\d+:\d+(?:[.:]\d+)?>", "", ln).strip()
        if not ln or re.fullmatch(r"[\[\(].*[\]\)]", ln):  # blank lines, [Chorus], (x2)
            continue
        lines.append(ln)
    return "\n".join(lines)


def run_pipeline(audio_path, mode, lyrics, lang_name, model_name, separate, prompt, max_chars, progress=None):
    def step(p, msg):
        if progress is not None:
            progress(p, desc=msg)

    lang = LANGS.get(lang_name)
    src = audio_path
    if separate:
        step(0.05, "Isolating vocals (BS-RoFormer)...")
        src = isolate_vocals(audio_path)

    step(0.45, f"Loading Whisper {model_name}...")
    model = get_whisper(model_name)

    if mode == "Align my lyrics":
        text = clean_user_lyrics(lyrics or "")
        if not text:
            raise gr.Error("Paste the lyrics to align (one line per lyric line).")
        if not lang:
            raise gr.Error("Pick the song language for align mode.")
        step(0.6, "Aligning lyrics to vocals...")
        result = model.align(src, text, language=lang, original_split=True)
    else:
        step(0.6, "Transcribing vocals...")
        result = model.transcribe(
            src, language=lang, word_timestamps=True, regroup=False, vad=False,
            beam_size=5, batch_size=8, initial_prompt=(prompt or None),
        )
        # batch_size -> faster-whisper decodes VAD chunks independently, so one hallucination
        # loop (e.g. "7-7-7-7...") can't swallow the next 30 seconds. Also ~9x faster.
        # Coarse split on real pauses and sentence ends; phrase_split() does the lyric lines.
        result.split_by_gap(0.4)
        result.split_by_punctuation([".", "?", "!", "。", "？", "！"])

    step(0.95, "Building LRC...")
    transcribing = mode != "Align my lyrics"
    segs = []
    for s in result.segments:
        txt = s.text.strip()
        words = [(w.start, w.word, w.end, w.probability or 0.0) for w in (s.words or []) if w.word.strip()]
        if not txt or not words:
            continue
        if transcribing:
            conf = sum(w[3] for w in words) / len(words)
            if conf < MIN_CONFIDENCE or is_hallucination(txt):  # "Amen." / "Bye!" on silence: p~0.02-0.2
                continue
            if segs and not words[0][1].startswith(" "):
                segs[-1]["words"] += words  # chunk starts mid-word ("'all") -> glue onto previous
                continue
        segs.append({"words": words, "text": txt})
    if transcribing:
        lines = [ln for s in segs for ln in phrase_split(s["words"], int(max_chars))]
        lines = merge_orphans(lines, int(max_chars))
        segs = []
        for ln in lines:
            text = collapse_loops("".join(w[1] for w in ln).strip())
            segs.append({"start": ln[0][0], "end": ln[-1][2], "words": ln,
                         "text": re.sub(r"(?<!\.)\.$", "", text)})  # lyrics don't end lines with "."
    else:
        segs = [{"start": s["words"][0][0], "end": s["words"][-1][2], **s} for s in segs]
    return segs, src


MIN_CONFIDENCE = 0.35
I_FORMS = {"I", "I'm", "I'll", "I've", "I'd", "I'ma"}
MIN_LINE_WORDS = 3
BREAK_THRESHOLD = 1.1
LINE_STARTERS = {"and", "but", "cause", "'cause", "cuz", "so", "when", "then", "now", "yeah"}
BEFORE_NAME = {"the", "a", "my", "at", "with", "of", "in", "on", "from", "and", "like", "for", "is", "than",
               "lil", "big", "young", "mr", "miss", "i'm", "it's", "call", "called", "named"}


def is_line_start(w, i):
    """Whisper capitalises the first word of each sung line it hears ("...don't care Even if you do")."""
    word, prev = w[i][1], w[i - 1][1].strip().lower().strip(",'’")
    bare = word.strip().rstrip(",")
    return (word.startswith(" ") and bare[:1].isupper() and bare not in I_FORMS
            and prev not in BEFORE_NAME)  # "say hi to Molly" is a name, not a new line


def break_score(w, i):
    """How strongly a new lyric line starts at word i: sung lines end on held notes / pauses."""
    word, prev = w[i][1], w[i - 1][1].strip()
    if not word.startswith(" "):
        return -9.0  # sub-word token, never break inside a word
    s = min(w[i][0] - w[i - 1][0], 2.0)  # previous word's length incl. pause = held note
    bare = word.strip().rstrip(",")
    if (bare in I_FORMS or bare.lower() in LINE_STARTERS) and i + 1 < len(w):
        # Whisper often folds the pause into the next short word ("do <pause>I'm telling"),
        # so a stretched "I'm"/"and" also means a line starts here.
        s = max(s, 0.8 * min(w[i + 1][0] - w[i][0], 2.0))
        s += 0.3
    if prev.endswith(","):
        s += 0.3
    return s


def phrase_split(w, max_chars):
    # pass 1: Whisper's own line starts (capitalised words)
    cuts = [i for i in range(2, len(w) - 1) if is_line_start(w, i)]
    pieces, last = [], 0
    for c in cuts:
        if c - last >= 2 and len(w) - c >= 2:
            pieces.append(w[last:c])
            last = c
    pieces.append(w[last:])
    # pass 2: long lines break at the strongest held note / pause
    return [ln for p in pieces for ln in split_long(p, max_chars)]


def merge_orphans(lines, max_chars, max_gap=0.8):
    """Fold one-word lines ("Damn,", "Lil'") into the closest neighbouring line."""
    def chars(ln):
        return len("".join(x[1] for x in ln).strip())

    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if len(ln) == 1:
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if nxt and nxt[0][0] - ln[-1][2] < max_gap and chars(ln) + chars(nxt) < max_chars:
                lines[i + 1] = ln + nxt
                i += 1
                continue
            if out and ln[0][0] - out[-1][-1][2] < max_gap and chars(out[-1]) + chars(ln) < max_chars:
                out[-1] = out[-1] + ln
                i += 1
                continue
        out.append(ln)
        i += 1
    return out


def split_long(w, max_chars):
    n_chars = len("".join(x[1] for x in w).strip())
    cands = range(MIN_LINE_WORDS, len(w) - MIN_LINE_WORDS + 1)
    if n_chars <= max_chars * 0.75 or not cands:
        return [w]
    too_long = n_chars > max_chars
    mid = len(w) / 2
    best = max(cands, key=lambda i: break_score(w, i) - (0.6 * abs(i - mid) / len(w) if too_long else 0))
    sc = break_score(w, best)
    if sc >= BREAK_THRESHOLD or (too_long and sc > -1):
        return split_long(w[:best], max_chars) + split_long(w[best:], max_chars)
    return [w]


def build_lrc(segs, title="", artist="", enhanced=False, offset_ms=0, clear_gap=4.0):
    off = offset_ms / 1000.0
    out = []
    if title:
        out.append(f"[ti:{title}]")
    if artist:
        out.append(f"[ar:{artist}]")
    out.append("[by:LyricSync (local Whisper)]")
    if out:
        out.append("")
    for i, s in enumerate(segs):
        st = s["start"] + off
        if enhanced and s["words"]:
            # sub-word tokens (no leading space, e.g. "'all" in "Y'all") stay glued to the previous word
            body = "".join(("" if i == 0 or not w.startswith(" ") else " ") + f"<{fmt(ws + off)}>{w.strip()}"
                           for i, (ws, w, *_) in enumerate(s["words"]))
            body += f" <{fmt(s['end'] + off)}>"
        else:
            body = s["text"]
        out.append(f"[{fmt(st)}]{body}")
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else None
        if nxt is None or nxt - s["end"] > clear_gap:
            out.append(f"[{fmt(s['end'] + off)}]")  # clear the screen during instrumentals
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- karaoke preview
TS_RE = re.compile(r"^\[(\d+):(\d+(?:\.\d+)?)\](.*)$")


def file_url(p):
    prefix = "/gradio_api/file=" if int(gr.__version__.split(".")[0]) >= 5 else "/file="
    return prefix + str(Path(p).resolve()).replace("\\", "/")


def preview_html(lrc_text, audio_url):
    if not lrc_text or not audio_url:
        return "<div class='kar empty'>Your synced lyrics will play here.</div>"
    rows = []
    for ln in lrc_text.splitlines():
        m = TS_RE.match(ln.strip())
        if not m:
            continue
        t = int(m.group(1)) * 60 + float(m.group(2))
        txt = re.sub(r"<[^>]*>", "", m.group(3)).strip()
        txt = re.sub(r"\s+", " ", txt)
        rows.append(
            f"<div class='kl{' gap' if not txt else ''}' data-t='{t:.2f}' "
            f"onclick=\"var a=this.closest('.kar').querySelector('audio');a.currentTime=parseFloat(this.dataset.t);a.play()\">"
            f"<span class='kt'>{fmt(t)}</span>{html.escape(txt) if txt else '&#9835;'}</div>"
        )
    js = ("(function(a){var b=a.parentNode.querySelector('.kbox'),ls=b.querySelectorAll('.kl'),c=-1;"
          "for(var i=0;i<ls.length;i++){if(parseFloat(ls[i].dataset.t)<=a.currentTime+0.05)c=i;}"
          "ls.forEach(function(l,i){l.classList.toggle('on',i===c);l.classList.toggle('past',i<c);});"
          "if(c>=0&&a._c!==c){a._c=c;b.scrollTo({top:ls[c].offsetTop-b.clientHeight/2+ls[c].clientHeight/2,behavior:'smooth'});}})(this)")
    return (f"<div class='kar'><audio controls preload='auto' src='{audio_url}' ontimeupdate=\"{js}\"></audio>"
            f"<div class='kbox'>{''.join(rows)}</div></div>")


# ---------------------------------------------------------------- UI handlers
def do_single(audio, mode, lyrics, lang, model_name, separate, prompt, max_chars, enhanced, offset, title, artist,
              progress=gr.Progress()):
    if not audio:
        raise gr.Error("Drop an audio file first.")
    segs, vocals = run_pipeline(audio, mode, lyrics, lang, model_name, separate, prompt, max_chars, progress)
    if not segs:
        raise gr.Error("No lyrics found. Try a different language setting, or use Align mode.")
    stem = Path(audio).stem
    lrc = build_lrc(segs, title or "", artist or "", enhanced, offset)
    lrc_path = OUT / f"{stem}.lrc"
    lrc_path.write_text(lrc, encoding="utf-8")
    prev = PREVIEW / f"{file_key(audio)}{Path(audio).suffix}"
    if not prev.exists():
        shutil.copy(audio, prev)
    url = file_url(prev)
    return lrc, str(lrc_path), (vocals if separate else None), preview_html(lrc, url), url, str(lrc_path)


def do_save(lrc_text, url, path):
    if not path:
        raise gr.Error("Nothing to save yet.")
    Path(path).write_text(lrc_text, encoding="utf-8")
    gr.Info("LRC saved.")
    return path, preview_html(lrc_text, url)


def do_batch(folder, recursive, overwrite, mode_lang, model_name, separate, max_chars, enhanced, offset,
             progress=gr.Progress()):
    folder = (folder or "").strip().strip('"')
    if not folder or not Path(folder).is_dir():
        raise gr.Error("Enter a valid folder path.")
    it = Path(folder).rglob("*") if recursive else Path(folder).glob("*")
    files = sorted(p for p in it if p.suffix.lower() in AUDIO_EXT)
    if not files:
        raise gr.Error("No audio files found in that folder.")
    log = []
    for i, f in enumerate(files):
        target = f.with_suffix(".lrc")
        if target.exists() and not overwrite:
            log.append(f"SKIP  {f.name} (lrc exists)")
            yield "\n".join(log)
            continue
        progress(i / len(files), desc=f"{i + 1}/{len(files)}  {f.name}")
        try:
            segs, _ = run_pipeline(str(f), "Transcribe", "", mode_lang, model_name, separate, "", max_chars)
            target.write_text(build_lrc(segs, f.stem, "", enhanced, offset), encoding="utf-8")
            log.append(f"OK    {f.name}  ->  {len(segs)} lines")
        except Exception as e:  # keep going on bad files
            log.append(f"FAIL  {f.name}: {e}")
        yield "\n".join(log)
    log.append(f"\nDone: {len(files)} files.")
    yield "\n".join(log)


# ---------------------------------------------------------------- UI
CSS = """
#hdr h1{font-size:2.1rem;margin:0;background:linear-gradient(90deg,#a78bfa,#f472b6);-webkit-background-clip:text;color:transparent}
#hdr p{opacity:.75;margin:.2rem 0 0}
.kar{border-radius:14px;padding:14px;background:linear-gradient(160deg,#1e1b2e,#2a1f3d);color:#ddd}
.kar.empty{opacity:.6;text-align:center;padding:40px}
.kar audio{width:100%;margin-bottom:10px}
.kbox{position:relative;height:380px;overflow-y:auto;scroll-behavior:smooth;padding:6px 4px}
.kl{padding:6px 10px;border-radius:8px;cursor:pointer;font-size:1.05rem;opacity:.45;transition:all .2s}
.kl:hover{background:rgba(255,255,255,.06);opacity:.8}
.kl.past{opacity:.3}
.kl.on{opacity:1;font-size:1.35rem;font-weight:700;color:#fff;background:rgba(167,139,250,.18)}
.kl.gap{font-style:italic}
.kt{font-family:monospace;font-size:.75rem;opacity:.5;margin-right:10px}
"""

with gr.Blocks(title="LyricSync") as demo:
    gr.Markdown("# LyricSync\nLocal GPU lyrics → synced `.lrc` · vocal isolation + Whisper large-v3 · built for heavy autotune"
                f" · running on {ACCEL}",
                elem_id="hdr")
    with gr.Tabs():
        with gr.Tab("Single song"):
            with gr.Row():
                with gr.Column(scale=4):
                    audio_in = gr.Audio(label="Song", type="filepath", sources=["upload"])
                    mode = gr.Radio(["Transcribe", "Align my lyrics"], value="Transcribe", label="Mode",
                                    info="Align = paste known lyrics, get perfect text + timing")
                    lyrics_in = gr.Textbox(label="Lyrics to align: plain text or paste a whole .lrc (timestamps are ignored)", lines=10, visible=False)
                    with gr.Row():
                        lang = gr.Dropdown(list(LANGS), value="Auto-detect", label="Language",
                                           info="Set it! Autotune often fools auto-detect")
                        model_dd = gr.Dropdown(["large-v3", "large-v3-turbo", "large-v2"], value=DEFAULT_MODEL,
                                               label="Whisper model")
                    with gr.Accordion("Options", open=False):
                        separate = gr.Checkbox(True, label="Isolate vocals first (strongly recommended)")
                        enhanced = gr.Checkbox(False, label="Word-by-word timing (enhanced LRC)")
                        prompt = gr.Textbox(label="Context hint", placeholder="e.g. artist name, slang, ad-libs...",
                                            info="Helps Whisper spell names/slang")
                        max_chars = gr.Slider(20, 90, 56, step=1, label="Max characters per line")
                        offset = gr.Slider(-1000, 1000, 0, step=10, label="Global offset (ms)",
                                           info="Negative = lines show earlier")
                        with gr.Row():
                            title = gr.Textbox(label="Title tag")
                            artist = gr.Textbox(label="Artist tag")
                    go = gr.Button("Generate LRC", variant="primary", size="lg")
                with gr.Column(scale=5):
                    preview = gr.HTML(preview_html("", ""))
                    lrc_out = gr.Textbox(label="LRC (editable)", lines=14, buttons=["copy"])
                    with gr.Row():
                        save_btn = gr.Button("Save edits")
                        lrc_file = gr.File(label="Download .lrc")
                    vocals_out = gr.Audio(label="Isolated vocals", interactive=False)
            url_state = gr.State("")
            path_state = gr.State("")

            mode.change(lambda m: gr.update(visible=m == "Align my lyrics"), mode, lyrics_in)
            go.click(do_single,
                     [audio_in, mode, lyrics_in, lang, model_dd, separate, prompt, max_chars, enhanced, offset, title, artist],
                     [lrc_out, lrc_file, vocals_out, preview, url_state, path_state])
            save_btn.click(do_save, [lrc_out, url_state, path_state], [lrc_file, preview])

        with gr.Tab("Batch folder"):
            gr.Markdown("Writes `song.lrc` next to every audio file in the folder.")
            folder = gr.Textbox(label="Folder path", placeholder=str(Path.home() / "Music"))
            with gr.Row():
                recursive = gr.Checkbox(True, label="Include subfolders")
                overwrite = gr.Checkbox(False, label="Overwrite existing .lrc")
                b_sep = gr.Checkbox(True, label="Isolate vocals")
                b_enh = gr.Checkbox(False, label="Word-by-word")
            with gr.Row():
                b_lang = gr.Dropdown(list(LANGS), value="Auto-detect", label="Language")
                b_model = gr.Dropdown(["large-v3", "large-v3-turbo", "large-v2"], value=DEFAULT_MODEL, label="Model")
                b_chars = gr.Slider(20, 90, 56, step=1, label="Max chars/line")
                b_off = gr.Slider(-1000, 1000, 0, step=10, label="Offset (ms)")
            b_go = gr.Button("Process folder", variant="primary")
            b_log = gr.Textbox(label="Log", lines=16)
            b_go.click(do_batch, [folder, recursive, overwrite, b_lang, b_model, b_sep, b_chars, b_enh, b_off], b_log)

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, allowed_paths=[str(OUT)], css=CSS,
                        theme=gr.themes.Soft(primary_hue="violet", secondary_hue="pink"))
