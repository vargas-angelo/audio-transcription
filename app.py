"""
Audio → LaTeX transcript (Streamlit) with optional speaker diarization (pyannote),
Gemini summaries (executive vs panel Q&A), and LaTeX export.

Setup:
  - pip install -r requirements.txt
  - streamlit run app.py
  - Diarization: accept the pyannote model conditions on Hugging Face; set a token in
    `.streamlit/secrets.toml` or the environment (e.g. HF_TOKEN, HUGGINGFACE_HUB_TOKEN),
    or use the optional HF token field in the sidebar. See app sidebar for links.
  - Gemini: GEMINI_API_KEY or GOOGLE_API_KEY for the Summary tab.

Large uploads: `.streamlit/config.toml` raises Streamlit's upload limit (restart server after edits).
"""

from __future__ import annotations

import functools
import io
import json
import math
import os
import queue
import re
import tempfile
import traceback
import threading
import warnings
import time
import uuid
import wave
from datetime import timedelta
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import streamlit as st
from faster_whisper import WhisperModel

# Env vars Hugging Face Hub may read (see https://huggingface.co/docs/huggingface_hub)
HF_TOKEN_ENV_NAMES = (
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HF_AUTH_TOKEN",
)


class TranscriptionCancelled(Exception):
    """User requested stop; raised between processing steps."""


def check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise TranscriptionCancelled()


def safe_unlink(path: Optional[str]) -> None:
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


_progress_seq_by_path: dict[str, int] = {}


def clear_progress_seq(progress_path: Optional[str]) -> None:
    if progress_path:
        _progress_seq_by_path.pop(progress_path, None)


def write_job_progress(
    progress_path: Optional[str],
    ratio: float,
    eta: float,
    stage: str,
) -> None:
    if not progress_path:
        return
    try:
        eta_out = None if math.isnan(eta) else float(eta)
        n = _progress_seq_by_path.get(progress_path, 0) + 1
        _progress_seq_by_path[progress_path] = n
        now = time.time()
        Path(progress_path).write_text(
            json.dumps(
                {
                    "ratio": ratio,
                    "eta": eta_out,
                    "stage": stage,
                    "seq": n,
                    "updated_ts": now,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def format_duration_human(seconds: float) -> str:
    """Short human duration for UI (e.g. ``12 min 4 s``)."""
    if seconds < 0:
        seconds = 0.0
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    m, r = divmod(s, 60)
    if s < 3600:
        return f"{m} min {r} s"
    h, rem = divmod(s, 3600)
    m, r = divmod(rem, 60)
    return f"{h} h {m} min {r} s"


def apply_hf_token_to_env(token: str) -> None:
    """Ensure huggingface_hub / pyannote see the token from the environment."""
    t = token.strip()
    if not t:
        return
    os.environ["HF_TOKEN"] = t
    os.environ["HUGGINGFACE_HUB_TOKEN"] = t


_hf_hub_pyannote_compat_installed = False


def ensure_hf_hub_pyannote_compat() -> None:
    """Bridge pyannote.audio 3.x ``use_auth_token`` to huggingface_hub 1.x ``token``.

    ``Pipeline.from_pretrained`` and related code pass ``use_auth_token=`` into
    ``hf_hub_download``, which newer ``huggingface_hub`` rejects. Run this before
    importing ``pyannote.audio`` (once per process is enough).
    """
    global _hf_hub_pyannote_compat_installed
    if _hf_hub_pyannote_compat_installed:
        return
    import huggingface_hub
    import huggingface_hub.file_download as fd

    _orig = fd.hf_hub_download

    def _wrapped(*args, **kwargs):
        uat = kwargs.pop("use_auth_token", None)
        if uat is not None and kwargs.get("token") is None:
            kwargs["token"] = uat
        return _orig(*args, **kwargs)

    fd.hf_hub_download = _wrapped
    huggingface_hub.hf_hub_download = _wrapped
    _hf_hub_pyannote_compat_installed = True


_torch_load_compat_installed = False


def ensure_torch_load_pyannote_compat() -> None:
    """Make Lightning/pyannote checkpoint loads work on PyTorch 2.6+.

    ``torch.load`` now defaults to ``weights_only=True`` when the argument is
    omitted or ``None``. Lightning's ``pl_load`` passes ``weights_only=None``,
    which triggers secure unpickling that rejects classes such as
    ``torch.torch_version.TorchVersion`` stored in pyannote Hub checkpoints.
    For trusted Hugging Face weights, full unpickling is required.

    See https://pytorch.org/docs/stable/generated/torch.load.html
    """
    global _torch_load_compat_installed
    if _torch_load_compat_installed:
        return
    import inspect

    import torch

    _orig = torch.load
    if "weights_only" not in inspect.signature(_orig).parameters:
        _torch_load_compat_installed = True
        return

    @functools.wraps(_orig)
    def _load(*args, **kwargs):
        _sentinel = object()
        wo = kwargs.get("weights_only", _sentinel)
        if wo is _sentinel or wo is None:
            kwargs["weights_only"] = False
        return _orig(*args, **kwargs)

    torch.load = _load
    _torch_load_compat_installed = True


# Install before any import that might load pyannote or bind hf_hub_download.
ensure_hf_hub_pyannote_compat()
ensure_torch_load_pyannote_compat()


def safe_traceback_for_worker(exc: BaseException, frame_limit: int = 48) -> str:
    """Format exception + stack locations without loading source lines.

    ``traceback.format_exc()`` uses linecache and can trigger SpeechBrain lazy imports
    (e.g. optional ``k2``), which then breaks exception formatting and can take down
    Streamlit's file watcher. This only prints filename / line / function per frame.
    """
    parts: List[str] = [
        "".join(traceback.format_exception_only(type(exc), exc)).rstrip(),
    ]
    tb = exc.__traceback__
    n = 0
    while tb is not None and n < frame_limit:
        fr = tb.tb_frame
        code = fr.f_code
        parts.append(f'  File "{code.co_filename}", line {tb.tb_lineno}, in {code.co_name}')
        tb = tb.tb_next
        n += 1
    return "\n".join(parts)


def resolve_hf_token_for_job() -> Optional[str]:
    """
    Resolve HF token from Streamlit secrets first, then process environment. Does not call
    this from a background thread without `st` — call
    from the main Streamlit script only.
    """
    for name in HF_TOKEN_ENV_NAMES:
        try:
            k = st.secrets.get(name)
            if k:
                return str(k).strip()
        except (FileNotFoundError, KeyError, RuntimeError, TypeError):
            pass
        env = os.environ.get(name, "").strip()
        if env:
            return env
    return None

QUALITY_PROFILES = {
    "Fast (quantized)": {"compute_type": "int8", "beam_size": 5},
    "Balanced": {"compute_type": "default", "beam_size": 8},
    "High accuracy (slower)": {"compute_type": "float32", "beam_size": 10},
}

LANGUAGE_FROM_LABEL = {"English": "en", "German": "de", "Auto-detect": None}
WHISPER_DEVICE = "cpu"

# Whisper / pyannote MUST NOT use @st.cache_resource when loaded from a background thread —
# Streamlit caches only work on the main script thread; using them in workers causes failures.
_whisper_lock = threading.Lock()
_whisper_models: dict = {}

_diar_lock = threading.Lock()
_diar_pipelines: dict = {}

MODEL_SPEED_HINT = {"tiny": 0.08, "base": 0.15, "small": 0.3, "medium": 0.55, "large-v3": 1.2}
QUALITY_SPEED_HINT = {
    "Fast (quantized)": 0.85,
    "Balanced": 1.0,
    "High accuracy (slower)": 1.65,
}

WHISPER_ACRONYM_HINT = (
    "When an acronym is spoken and its expansion is clear from context or common usage, "
    "transcribe it as ACRONYM (Expansion), for example EU ETS (European Union Emissions Trading System). "
    "Keep the acronym form the speaker uses. If the expansion is uncertain, write "
    "ACRONYM (Acronym not identified) so the user can review it."
)

# --- Gemini summary prompts (shown in UI; single source of truth) ---
GEMINI_PROMPT_EXECUTIVE = """\
You summarize spoken transcripts for readers.
Respond in the same language as the transcript (English or German).
Structure:
(1) Short overview paragraph,
(2) Main points as a bullet list,
(3) Optional short "Notable detail" paragraph only if something clearly stands out.

Formatting rules:
- Do not use Markdown bold markers such as **Overview:** or **Main points:**.
- Use normal paragraphs separated by blank lines.
- Put every bullet point on its own separate line beginning with "- ".
- Do not run several bullet points together on one line.

Acronyms:
- When an acronym appears and its expansion is clear from the transcript context or common domain knowledge, write it as ACRONYM (Expansion), e.g. EU ETS (European Union Emissions Trading System).
- Keep the acronym exactly as used by the speaker when possible.
- If the expansion is uncertain, write ACRONYM (Acronym not identified) rather than inventing an expansion.

Be faithful; do not invent facts. Keep this concise (executive-summary depth).
"""

GEMINI_PROMPT_SPEAKER_BULLETS = """\
You summarize spoken transcripts for readers.
Respond in the same language as the transcript (English or German).
The transcript may include speaker labels (e.g. Moderator — Name, Panelist — Name, or Speaker N).

Goal:
Create a structured summary that is more detailed than an executive summary, but much shorter than a near-transcript.
Focus on the main substantive points each speaker makes in response to each question or discussion topic.
Remove filler, repeated phrasing, and procedural small talk unless it changes the meaning.

Format (repeat as needed throughout):
Question: [briefly state the question or discussion topic]

[Speaker name or role]:
- [concise bullet point summarizing one main point touched upon by this speaker]
- [another main point, if present]

[Another speaker name or role, if they respond]:
- [their main points]

Formatting rules:
- Do not use Markdown bold markers such as **Question:** or **Speaker:**.
- Use normal paragraphs and bullet lists suitable for LaTeX export.
- Put every bullet point on its own separate line beginning with "- ".
- Do not run several bullet points together on one line.
- If the transcript contains no explicit question, infer a concise discussion topic from context and write it after "Question:".
- If a speaker label is missing or ambiguous, use “Speaker 1”, “Speaker 2”, etc. consistently; do not invent proper names.
- Keep bullets concise, but include enough detail that the reader understands the substance without reading the full transcript.

Acronyms:
- When an acronym appears and its expansion is clear from the transcript context or common domain knowledge, write it as ACRONYM (Expansion), e.g. EU ETS (European Union Emissions Trading System).
- Keep the acronym exactly as used by the speaker when possible.
- If the expansion is uncertain, write ACRONYM (Acronym not identified) rather than inventing an expansion.

Be faithful to the transcript; do not add facts, claims, or quotes that are not supported by the text.
"""

GEMINI_PROMPT_PANEL_QA = """\
You are producing a detailed editorial digest of a panel discussion from its transcript.
The transcript may include speaker labels (e.g. Moderator — Name, Panelist — Name, or Speaker N).

Goals:
- Preserve essentially all substantive questions and answers and the flow of discussion.
- Remove only filler, prolonged small talk, repetition, and obvious off-topic digressions when they add no information.
- Output in clear Question / Answer form using normal paragraphs suitable for LaTeX export.

Format (repeat as needed throughout):
Question: …

Answer (Speaker name or role): …

Formatting rules:
- Do not use Markdown bold markers such as **Question:** or **Answer:**.
- Separate each Question paragraph and each Answer paragraph with a blank line.
- If several panelists respond to the same question, use multiple Answer paragraphs with distinct speakers.
- In "Notable discussion points", put every bullet point on its own separate line beginning with "- ".
- Do not run several bullet points together on one line.

Acronyms:
- When an acronym appears and its expansion is clear from the transcript context or common domain knowledge, write it as ACRONYM (Expansion), e.g. EU ETS (European Union Emissions Trading System).
- Keep the acronym exactly as used by the speaker when possible.
- If the expansion is uncertain, write ACRONYM (Acronym not identified) rather than inventing an expansion.

At the end, add this section:
Notable discussion points:
- Add a bullet list of discussion points that clearly stand out.
- Use as many bullets as are justified by the transcript: one if only one point stands out, five if five stand out, twenty if twenty stand out, and none only if nothing clearly stands out.
- Keep each bullet concise (executive-summary depth).
- Be faithful to the text and do not invent facts.

If speaker labels are missing or ambiguous, infer roles cautiously from context or use “Speaker 1”, “Speaker 2” consistently — do not invent proper names not supported by the transcript.
Stay faithful to the transcript; do not add facts or quotes that are not implied by the text.
Respond in the same language as the transcript (English or German).
"""


def wav_duration_seconds(path: str) -> float:
    try:
        with wave.open(path, "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            if rate <= 0:
                return 0.0
            return frames / float(rate)
    except wave.Error:
        return 0.0


def wav_duration_upload_bytes(uploaded_file) -> float:
    """Duration without writing to disk (for UI hints)."""
    if uploaded_file is None:
        return 0.0
    try:
        bio = io.BytesIO(uploaded_file.getbuffer().tobytes())
        with wave.open(bio, "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            if rate <= 0:
                return 0.0
            return frames / float(rate)
    except wave.Error:
        return 0.0


def estimate_transcribe_seconds(
    duration_sec: float, model_size: str, quality_label: str
) -> float:
    if duration_sec <= 0:
        return 0.0
    m = MODEL_SPEED_HINT.get(model_size, 0.5)
    q = QUALITY_SPEED_HINT.get(quality_label, 1.0)
    return duration_sec * m * q


def escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def build_latex_document(body: str) -> str:
    safe = escape_latex(body)
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\begin{document}\n\n"
        f"{safe}\n\n"
        "\\end{document}\n"
    )


def build_latex_document_raw_body(body: str) -> str:
    """Wrap already-escaped or structured body (e.g. contains \\textbf) in document shell."""
    return (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\begin{document}\n\n"
        f"{body}\n\n"
        "\\end{document}\n"
    )


def summary_text_to_latex_body(text: str) -> str:
    """Convert plain/Markdown-ish Gemini summary output to readable LaTeX body.

    The summary prompts ask for simple paragraphs and dash bullets. This converter
    turns bullet lines into real LaTeX itemize lists and escapes text exactly once.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: List[str] = []
    in_items = False

    def close_items() -> None:
        nonlocal in_items
        if in_items:
            out.append(r"\end{itemize}")
            out.append("")
            in_items = False

    for raw in lines:
        line = raw.strip()
        if not line:
            close_items()
            if out and out[-1] != "":
                out.append("")
            continue

        # Remove Markdown emphasis markers from Gemini output; LaTeX formatting is handled here.
        line = line.replace("**", "")

        bullet = re.match(r"^(?:[-*•]\s+|\d+[\.)]\s+)(.+)$", line)
        if bullet:
            if not in_items:
                out.append(r"\begin{itemize}")
                in_items = True
            out.append(r"\item " + escape_latex(bullet.group(1).strip()))
            continue

        close_items()
        out.append(escape_latex(line))
        out.append("")

    close_items()
    return "\n".join(out).strip()


def build_diarized_latex_body(utterances: List[Tuple[str, str]]) -> str:
    """Utterances: (speaker_label, text). Emits \\textbf speaker lines + escaped speech."""
    chunks = []
    for label, speech in utterances:
        head = escape_latex(label.rstrip(":").strip()) + ":"
        chunks.append(f"\\textbf{{{head}}} {escape_latex(speech.strip())}")
    return "\n\n".join(chunks)


def extract_plain_from_transcript_latex(tex: str) -> str:
    tex = tex.replace("\r\n", "\n")
    m = re.search(
        r"\\begin\{document\}(.*)\\end\{document\}",
        tex,
        flags=re.DOTALL | re.IGNORECASE,
    )
    body = (m.group(1) if m else tex).strip()
    undo2 = [
        (r"\textasciicircum{}", "^"),
        (r"\textasciitilde{}", "~"),
        (r"\textbackslash{}", "\\"),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\_", "_"),
        (r"\#", "#"),
        (r"\$", "$"),
        (r"\%", "%"),
        (r"\&", "&"),
    ]
    out = body
    for escaped, ch in undo2:
        out = out.replace(escaped, ch)
    out = re.sub(r"\\textbf\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def load_diarization_pipeline(hf_token: str):
    """Thread-safe cache; safe to call from the transcription worker thread."""
    key = hf_token.strip()
    with _diar_lock:
        if key in _diar_pipelines:
            return _diar_pipelines[key]
        apply_hf_token_to_env(hf_token)
        import torch
        from pyannote.audio import Pipeline

        tok = hf_token.strip() or None
        try:
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=tok,
            )
        except AttributeError as err:
            # pyannote returns None from Model.from_pretrained when HF download fails;
            # pipeline init then hits None.eval().
            if "eval" in str(err).lower() or "NoneType" in str(err):
                raise RuntimeError(
                    "Pyannote could not load its models from Hugging Face. "
                    "Use a valid token, and on huggingface.co accept the user agreements for "
                    "`pyannote/segmentation-3.0`, `pyannote/embedding`, and "
                    "`pyannote/speaker-diarization-3.1` (and any linked checkpoints)."
                ) from err
            raise
        pipeline.to(torch.device("cpu"))
        _diar_pipelines[key] = pipeline
        return pipeline


def collect_diarization_turns(
    path: str,
    hf_token: str,
    cancel_event: Optional[threading.Event] = None,
    progress_path: Optional[str] = None,
) -> List[Tuple[float, float, str]]:
    """Run pyannote on ``path``. CPU diarization has no fine-grained callbacks; optional ``progress_path`` enables a heartbeat so the UI does not look frozen."""
    check_cancel(cancel_event)
    apply_hf_token_to_env(hf_token)

    # Loud deprecation spam from torchaudio while pyannote decodes WAV (harmless for now).
    warnings.filterwarnings(
        "ignore",
        message=r".*torchaudio\.load_with_torchcodec.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*In 2\.9, this function's implementation.*",
        category=UserWarning,
    )

    heartbeat_stop = threading.Event()

    def _diar_heartbeat() -> None:
        start = time.monotonic()
        while not heartbeat_stop.wait(4.0):
            elapsed = time.monotonic() - start
            em = int(elapsed // 60)
            es = int(elapsed % 60)
            # Creep ratio slowly toward the transcription band (starts ~0.12); long CPU jobs need visible motion.
            creep = min(0.115, 0.03 + (elapsed / (45 * 60.0)) * 0.085)
            write_job_progress(
                progress_path,
                creep,
                float("nan"),
                f"Speaker diarization (pyannote) — {em} min {es} s in this phase · "
                f"heartbeat every 4 s (includes loading models + inference; low Activity Monitor CPU can be normal)",
            )

    hb: Optional[threading.Thread] = None
    if progress_path:
        hb = threading.Thread(target=_diar_heartbeat, name="diar-heartbeat", daemon=True)
        hb.start()
    try:
        pipeline = load_diarization_pipeline(hf_token)
        check_cancel(cancel_event)
        diar = pipeline(path)
    finally:
        heartbeat_stop.set()
        if hb is not None:
            hb.join(timeout=2.0)

    turns: List[Tuple[float, float, str]] = []
    for turn, _, speaker in diar.itertracks(yield_label=True):
        turns.append((float(turn.start), float(turn.end), str(speaker)))
    turns.sort(key=lambda x: x[0])
    return turns


def speakers_ordered_by_first_turn(turns: List[Tuple[float, float, str]]) -> List[str]:
    seen = []
    first_time = {}
    for s, e, spk in turns:
        if spk not in first_time:
            first_time[spk] = s
    return sorted(first_time.keys(), key=lambda x: first_time[x])


def map_speakers_to_labels(
    ordered_ids: List[str],
    moderator_lines: str,
    panelist_lines: str,
) -> dict:
    mods = [ln.strip() for ln in moderator_lines.splitlines() if ln.strip()]
    pans = [ln.strip() for ln in panelist_lines.splitlines() if ln.strip()]
    combined = mods + pans
    mapping = {}
    for i, spk_id in enumerate(ordered_ids):
        if i < len(combined):
            name = combined[i]
            if i < len(mods):
                mapping[spk_id] = f"Moderator — {name}"
            else:
                mapping[spk_id] = f"Panelist — {name}"
        else:
            mapping[spk_id] = f"Speaker {i + 1}"
    return mapping


def resolve_speaker_label(raw_id: str, mapping: dict) -> str:
    return mapping.get(raw_id, raw_id)


def assign_word_speaker(
    w_start: float, w_end: float, turns: List[Tuple[float, float, str]]
) -> str:
    if not turns:
        return "Speaker"
    mid = (w_start + w_end) / 2.0
    for s, e, spk in turns:
        if s <= mid <= e:
            return spk
    best_spk = turns[0][2]
    best_ov = 0.0
    for s, e, spk in turns:
        ov = max(0.0, min(e, w_end) - max(s, w_start))
        if ov > best_ov:
            best_ov = ov
            best_spk = spk
    return best_spk


def load_whisper(model_size: str, compute_type: str, device: str = WHISPER_DEVICE):
    """Thread-safe cache; safe to call from the transcription worker thread."""
    key = (model_size, compute_type, device)
    with _whisper_lock:
        if key in _whisper_models:
            return _whisper_models[key]
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        _whisper_models[key] = model
        return model


def build_whisper_initial_prompt(user_prompt: Optional[str]) -> str:
    """Combine user context with stable transcription hints.

    Whisper can be nudged by context, but it cannot reliably research acronyms.
    The hint therefore asks for expansions only when clear from context/common usage.
    """
    parts = []
    up = (user_prompt or "").strip()
    if up:
        parts.append(up)
    parts.append(WHISPER_ACRONYM_HINT)
    return "\n\n".join(parts).strip()


def transcribe_plain_only(
    path: str,
    model_size: str,
    compute_type: str,
    beam_size: int,
    language: Optional[str],
    initial_prompt: Optional[str],
    hotwords: Optional[str],
    vad_filter: bool,
    on_progress: Optional[Callable[[float, float], None]],
    progress_scale: Tuple[float, float] = (0.0, 1.0),
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Plain transcription without diarization (progress mapped to progress_scale range)."""
    model = load_whisper(model_size, compute_type, WHISPER_DEVICE)
    duration_sec = wav_duration_seconds(path)
    lo, hi = progress_scale

    segments, info = model.transcribe(
        path,
        language=language,
        beam_size=beam_size,
        best_of=beam_size,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        initial_prompt=build_whisper_initial_prompt(initial_prompt),
        hotwords=(hotwords.strip() if hotwords else None),
        vad_filter=vad_filter,
        condition_on_previous_text=True,
        word_timestamps=False,
    )
    if duration_sec <= 0 and getattr(info, "duration", None):
        duration_sec = float(info.duration)

    t0 = time.perf_counter()
    parts: list[str] = []
    last_ratio = 0.0

    for seg in segments:
        check_cancel(cancel_event)
        parts.append(seg.text.strip())
        if duration_sec > 0 and on_progress is not None:
            ratio = min(max(seg.end / duration_sec, 0.0), 1.0)
            last_ratio = ratio
            elapsed = time.perf_counter() - t0
            eta = float("nan")
            if ratio >= 0.02:
                eta = elapsed / ratio * (1.0 - ratio)
            mapped = lo + (hi - lo) * ratio
            on_progress(mapped, eta)

    if on_progress is not None and last_ratio < 1.0:
        on_progress(hi, 0.0)

    return " ".join(parts).strip()


def transcribe_diarized(
    path: str,
    model_size: str,
    compute_type: str,
    beam_size: int,
    language: Optional[str],
    initial_prompt: Optional[str],
    hotwords: Optional[str],
    vad_filter: bool,
    diar_turns: List[Tuple[float, float, str]],
    speaker_labels: dict,
    on_progress: Optional[Callable[[float, float], None]],
    progress_lo_hi: Tuple[float, float] = (0.12, 1.0),
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[str, List[Tuple[str, str]], str]:
    """
    Word-level transcript merged with diarization.
    Returns (plain_text_for_preview, utterances, latex_inner_body).
    """
    model = load_whisper(model_size, compute_type, WHISPER_DEVICE)
    duration_sec = wav_duration_seconds(path)
    lo, hi = progress_lo_hi

    segments, info = model.transcribe(
        path,
        language=language,
        beam_size=beam_size,
        best_of=beam_size,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        initial_prompt=build_whisper_initial_prompt(initial_prompt),
        hotwords=(hotwords.strip() if hotwords else None),
        vad_filter=vad_filter,
        condition_on_previous_text=True,
        word_timestamps=True,
    )
    if duration_sec <= 0 and getattr(info, "duration", None):
        duration_sec = float(info.duration)

    t0 = time.perf_counter()
    last_ratio = 0.0

    utterances_raw: List[Tuple[str, List[str], bool]] = []
    current_spk_label: Optional[str] = None
    current_words: List[str] = []
    current_word_level: bool = True

    def flush():
        nonlocal current_spk_label, current_words, current_word_level
        if current_spk_label is not None and current_words:
            utterances_raw.append(
                (current_spk_label, list(current_words), current_word_level)
            )
            current_words = []

    for seg in segments:
        check_cancel(cancel_event)
        ratio_seg = (
            min(max(seg.end / duration_sec, 0.0), 1.0) if duration_sec > 0 else 0.0
        )
        elapsed = time.perf_counter() - t0
        eta = float("nan")
        if ratio_seg >= 0.02 and duration_sec > 0:
            eta = elapsed / ratio_seg * (1.0 - ratio_seg) if ratio_seg > 0 else float("nan")
        mapped = lo + (hi - lo) * ratio_seg
        if on_progress is not None:
            on_progress(mapped, eta)
        last_ratio = ratio_seg

        words = getattr(seg, "words", None) or []
        if not words:
            raw_spk = assign_word_speaker(seg.start, seg.end, diar_turns)
            lbl = resolve_speaker_label(raw_spk, speaker_labels)
            if lbl != current_spk_label:
                flush()
                current_spk_label = lbl
                current_words = []
                current_word_level = False
            elif current_spk_label is None:
                current_spk_label = lbl
                current_word_level = False
            else:
                current_word_level = False
            current_words.append(seg.text.strip())
            continue

        for i_w, w in enumerate(words):
            if i_w % 15 == 0:
                check_cancel(cancel_event)
            raw_spk = assign_word_speaker(w.start, w.end, diar_turns)
            lbl = resolve_speaker_label(raw_spk, speaker_labels)
            if current_spk_label is None:
                current_spk_label = lbl
                current_word_level = True
            elif lbl != current_spk_label:
                flush()
                current_spk_label = lbl
                current_words = []
                current_word_level = True
            current_words.append(w.word)

    flush()

    if on_progress is not None and last_ratio < 1.0:
        on_progress(hi, 0.0)

    utterances: List[Tuple[str, str]] = []
    plain_lines: List[str] = []
    for label, wparts, used_words in utterances_raw:
        if used_words:
            speech = "".join(wparts).strip()
        else:
            speech = " ".join(wparts).strip()
        if not speech:
            continue
        speech = re.sub(r"\s+", " ", speech)
        utterances.append((label, speech))
        plain_lines.append(f"{label}: {speech}")

    plain = "\n\n".join(plain_lines)
    latex_body = build_diarized_latex_body(utterances)
    return plain, utterances, latex_body


def get_gemini_api_key() -> Optional[str]:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        try:
            k = st.secrets.get(name)
            if k:
                return str(k).strip()
        except (FileNotFoundError, KeyError, RuntimeError, TypeError):
            pass
        env = os.environ.get(name, "").strip()
        if env:
            return env
    return None


def generate_summary_gemini(
    plain_text: str,
    model: str,
    api_key: str,
    system_instruction: str,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    payload = plain_text.strip()
    max_chars = 950_000
    if len(payload) > max_chars:
        payload = (
            payload[:max_chars]
            + "\n\n[… truncated for safety; shorten the transcript file if the summary misses the end …]"
        )

    response = client.models.generate_content(
        model=model.strip(),
        contents=payload,
        config=types.GenerateContentConfig(
            temperature=0.25,
            system_instruction=system_instruction,
        ),
    )

    try:
        text = (response.text or "").strip()
    except ValueError:
        fb = ""
        if response.candidates:
            c0 = response.candidates[0]
            cont = getattr(c0, "content", None)
            if cont is not None:
                parts = getattr(cont, "parts", None) or ()
                fb = "".join(getattr(p, "text", "") for p in parts)
        if not fb.strip():
            pf = getattr(response, "prompt_feedback", None)
            reason = getattr(pf, "block_reason", None) if pf is not None else None
            raise RuntimeError(
                "Gemini returned no text (safety filter or empty response). "
                f"Feedback: {reason!r}"
            ) from None
        text = fb.strip()
    return text


def run_transcription_worker(
    audio_path: str,
    result_queue: queue.Queue,
    cancel_event: threading.Event,
    progress_path: str,
    *,
    use_diarization: bool,
    model_size: str,
    compute_type: str,
    beam_size: int,
    language: Optional[str],
    initial_prompt: str,
    hotwords: str,
    vad_filter: bool,
    moderator_txt: str,
    panelist_txt: str,
    resolved_hf: Optional[str],
) -> None:
    """Runs in a background thread; reports via result_queue."""
    try:

        def on_prog_plain(ratio: float, eta: float) -> None:
            check_cancel(cancel_event)
            write_job_progress(progress_path, ratio, eta, "Transcribing")

        def on_prog_diar(ratio: float, eta: float) -> None:
            check_cancel(cancel_event)
            write_job_progress(progress_path, ratio, eta, "Transcribing (diarized)")

        check_cancel(cancel_event)

        if use_diarization and resolved_hf:
            apply_hf_token_to_env(resolved_hf)
            write_job_progress(progress_path, 0.03, float("nan"), "Speaker diarization (pyannote)")
            turns = collect_diarization_turns(
                audio_path,
                resolved_hf,
                cancel_event=cancel_event,
                progress_path=progress_path,
            )
            ordered = speakers_ordered_by_first_turn(turns)
            mapping = map_speakers_to_labels(ordered, moderator_txt, panelist_txt)
            write_job_progress(
                progress_path,
                0.115,
                float("nan"),
                "Loading Whisper / starting transcription (first segment can take a while)…",
            )
            plain, _utt, latex_inner = transcribe_diarized(
                audio_path,
                model_size,
                compute_type=compute_type,
                beam_size=beam_size,
                language=language,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                vad_filter=vad_filter,
                diar_turns=turns,
                speaker_labels=mapping,
                on_progress=on_prog_diar,
                progress_lo_hi=(0.12, 1.0),
                cancel_event=cancel_event,
            )
            full_tex = build_latex_document_raw_body(latex_inner)
            result_queue.put(("success", plain, full_tex))
            return

        if use_diarization and not resolved_hf:
            write_job_progress(progress_path, 0.05, float("nan"), "No HF token — plain transcription")
            plain = transcribe_plain_only(
                audio_path,
                model_size,
                compute_type=compute_type,
                beam_size=beam_size,
                language=language,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                vad_filter=vad_filter,
                on_progress=on_prog_plain,
                progress_scale=(0.0, 1.0),
                cancel_event=cancel_event,
            )
            result_queue.put(("success", plain, build_latex_document(plain)))
            return

        plain = transcribe_plain_only(
            audio_path,
            model_size,
            compute_type=compute_type,
            beam_size=beam_size,
            language=language,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            vad_filter=vad_filter,
            on_progress=on_prog_plain,
            progress_scale=(0.0, 1.0),
            cancel_event=cancel_event,
        )
        result_queue.put(("success", plain, build_latex_document(plain)))

    except TranscriptionCancelled:
        result_queue.put(("cancelled",))
    except Exception as e:
        try:
            tb = safe_traceback_for_worker(e)
        except Exception:
            tb = "".join(traceback.format_exception_only(type(e), e))
        result_queue.put(("error", f"{type(e).__name__}: {e}\n\n{tb}"))
    finally:
        clear_progress_seq(progress_path)
        safe_unlink(audio_path)
        safe_unlink(progress_path)


def main():
    st.set_page_config(
        page_title="Transcripts: WAV → LaTeX & summary", layout="centered"
    )
    st.title("Transcripts: WAV → LaTeX & summary")

    with st.sidebar:
        st.header("Transcription")
        st.caption(
            "CPU-only (e.g. MacBook). Larger model + Balanced/High + fixed EN/DE helps most."
        )
        model_size = st.selectbox(
            "Whisper model",
            ("tiny", "base", "small", "medium", "large-v3"),
            index=3,
            help="Larger models reduce wrong or missing words but take longer and use more RAM.",
        )
        st.caption(
            "**Model choice:** `tiny`/`base` are fastest but miss more words and names; "
            "`small` is a reasonable quick test; `medium` is the default for better accuracy on CPU; "
            "`large-v3` is best when accuracy matters most, but can be much slower and use more memory. "
            "For long recordings, test a short excerpt first before using `large-v3`."
        )
        st.markdown(
            """
            **Rough time for 1 hour of audio** (CPU, `Balanced`, plain transcription):

            | Model | Approx. time | Best for |
            | --- | ---: | --- |
            | `tiny` | ~5 min | Very quick drafts / testing |
            | `base` | ~9 min | Fast rough transcripts |
            | `small` | ~18 min | Better draft quality |
            | `medium` | ~33 min | Good default for accuracy |
            | `large-v3` | ~72+ min | Accuracy-first jobs |
            """
        )

        quality_label = st.radio(
            "Transcription quality",
            tuple(QUALITY_PROFILES.keys()),
            index=1,
            help="Balanced is the default for CPU day-to-day. High accuracy uses float32 (slower).",
        )
        st.caption(
            "**Quality choice:** `Fast` is best for drafts and long files when time matters; "
            "`Balanced` spends more decoding effort and is usually worth it for final transcripts; "
            "`High accuracy` is slowest and should be reserved for difficult audio, important names, "
            "or cases where you are willing to trade a lot of time for marginal accuracy gains."
        )
        prof = QUALITY_PROFILES[quality_label]
        st.markdown(
            """
            **Quality runtime multiplier** (for 1 hour on `medium`):

            | Quality | Approx. time | Use when |
            | --- | ---: | --- |
            | `Fast` | ~28 min | Drafts, long recordings, quick checks |
            | `Balanced` | ~33 min | Default final transcript setting |
            | `High accuracy` | ~55 min | Difficult audio or high-stakes output |

            Timing is roughly **multiplicative**, not exponential:  
            `audio length × Whisper model factor × quality factor`.  
            Example: `medium + High accuracy` is about **1.65× slower** than `medium + Balanced`.
            Diarization adds a separate pass before Whisper, so its time is extra.
            """
        )
        combo_minutes = estimate_transcribe_seconds(3600, model_size, quality_label) / 60.0
        st.caption(
            f"Selected combo rough estimate for 1 hour, before diarization: **~{combo_minutes:.0f} min**."
        )

        lang_choice = st.radio(
            "Spoken language",
            ("English", "German", "Auto-detect"),
            index=0,
            horizontal=True,
            help="Switch to match the recording. English or German usually beats Auto for accuracy.",
        )
        language = LANGUAGE_FROM_LABEL[lang_choice]

        use_diarization = st.checkbox(
            "Speaker diarization (pyannote)",
            value=True,
            help="Needs a Hugging Face token and accepting model terms for pyannote on hf.co",
        )
        st.caption(
            "**What diarization adds:** attempts to detect *who spoke when* and labels the transcript by speaker. "
            "It is useful for interviews and panels, but it adds a separate pyannote pass before Whisper and can "
            "add many minutes on CPU, especially for hour-long recordings. Disable it when you only need plain text. "
            "\n\n"
            "Accept model conditions at "
            "[pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1). "
            "Token: secrets or env **`HF_TOKEN`**, **`HUGGINGFACE_HUB_TOKEN`**, **`HUGGINGFACE_TOKEN`** "
            "(see [HF Hub auth](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables))."
        )

        st.caption(
            "**Optional accuracy hints:** Moderators, panelists, context, and hotwords are not mandatory. "
            "They simply help Whisper choose names, technical terms, acronyms, and unusual spellings more accurately. "
            "The app also asks Whisper and Gemini to expand clear acronyms as `ACRONYM (Expansion)` and to mark "
            "unclear ones as `ACRONYM (Acronym not identified)`."
        )
        st.text_area(
            "Moderators (one name per line, optional)",
            key="moderator_names",
            height=60,
            placeholder="Jane Doe\n…",
            help="Mapped to speakers in order of first speech, before panelists.",
        )
        st.text_area(
            "Panelists (one name per line, optional)",
            key="panelist_names",
            height=80,
            placeholder="Alex Kim\n…",
            help="Mapped after moderators. If fewer names than speakers, remaining become Speaker 2, …",
        )

        st.text_area(
            "Context / vocabulary hint (optional)",
            key="initial_prompt",
            height=70,
            placeholder="e.g. Panel on climate policy. Names: …",
            help="Short paragraph of topic + unusual spellings; Whisper uses this to pick words.",
        )
        st.text_input(
            "Hotwords (optional)",
            key="hotwords",
            placeholder="AcmeCorp, XJ-9",
            help="Comma-separated rare words or product names to steer recognition.",
        )
        st.caption(
            "Use **Context** for a short description of the topic, speakers, and unusual names. "
            "Use **Hotwords** for a compact list of terms that are likely to be misheard. "
            "For uncommon acronyms, adding the expansion here is the most reliable way to get the right parenthetical. "
            "Both fields are optional and do not materially change runtime."
        )
        vad_filter = st.checkbox(
            "Voice-activity filter",
            value=False,
            help="If enabled, very quiet or unclear stretches may be skipped (can drop words).",
        )
        st.caption(
            "**Voice-activity filter:** tries to ignore silence or non-speech before transcription. "
            "It can help recordings with long quiet gaps and may save some time there, but it can also drop "
            "soft, distant, or unclear speech. Leave it off for important interviews/panels unless silence is a problem."
        )

        st.subheader("Save LaTeX to disk")
        st.caption(
            "Folder must already exist on this computer (Streamlit runs locally)."
        )
        default_dir = str(Path.home() / "Documents")
        out_dir = st.text_input(
            "Output folder (absolute path)",
            value=default_dir,
            placeholder="/Users/you/Documents/transcripts",
        )
        out_name = st.text_input("Transcript file name", value="transcript.tex")
        summary_out_name = st.text_input("Summary file name", value="summary.tex")

        st.divider()
        st.subheader("Summary tab (Gemini)")
        gemini_model_presets = (
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        )
        summary_model_choice = st.selectbox(
            "Gemini model",
            gemini_model_presets,
            index=0,
            help="Flash models are faster/cheaper; Pro is stronger for long or dense text.",
        )
        st.caption(
            "**Gemini model choice:** `gemini-2.0-flash` is the recommended default: fast and strong enough for most summaries. "
            "`gemini-2.0-flash-lite` is fastest/cheapest but may miss nuance in dense panels. "
            "`gemini-1.5-flash` is a solid older fast model. "
            "`gemini-1.5-pro` is slower/costlier but can be better for long, complex, or highly detailed summaries."
        )
        summary_model_custom = st.text_input(
            "Custom model id (optional)",
            value="",
            placeholder="Overrides dropdown if set",
            help="Leave blank to use the model selected above.",
        )
        summary_model = summary_model_custom.strip() or summary_model_choice
        st.caption(
            "**Custom model id:** advanced option for testing a Google/Gemini model name not listed above. "
            "Leave blank unless Google has given you a specific model id to use; if it is mistyped or unavailable, "
            "summary generation will fail. Uses **`google-genai`**. API key: `GEMINI_API_KEY` or `GOOGLE_API_KEY` in secrets or env."
        )

        st.divider()
        if st.button("Exit"):
            st.info(
                "You can close this browser tab. To stop the Streamlit server, press **Ctrl+C** "
                "in the terminal where `streamlit run` is running."
            )
            st.stop()

    tab_transcribe, tab_summarize = st.tabs(
        ["Transcribe (WAV → LaTeX)", "Summarize (LaTeX → summary)"]
    )

    with tab_transcribe:
        if "tx_persistent_error" not in st.session_state:
            st.session_state.tx_persistent_error = None

        # Filled after `transcribe_poll()` so errors from the worker appear in the same run (slot stays at top).
        transcription_error_slot = st.empty()

        st.markdown(
            """
            **Quick guide:** Upload a `.wav`, optionally enable **diarization** and fill **Moderators /
            Panelists** (order = order of **first time each voice speaks**). Then **Transcribe** and save.
            """
        )
        with st.expander("Tips for better transcripts (CPU — English / German)", expanded=False):
            st.markdown(
                """
                - Prefer **medium** or **large-v3** when mistakes still bother you.
                - **Diarization** needs a Hugging Face token and accepting pyannote model terms.
                - Name lists map **chronologically** (first new speaker → first line in Moderators, then Panelists).
                  If that does not match reality, leave names blank and use **Speaker 1**, **Speaker 2** or fix in summary.
                """
            )
        st.info(
            "**Upload limit:** Raised in **`.streamlit/config.toml`** — restart Streamlit after edits."
        )

        uploaded = st.file_uploader(
            "Choose a WAV file",
            type=["wav"],
            help="Uses your system file picker.",
        )

        du_hint = wav_duration_upload_bytes(uploaded)
        if du_hint > 0:
            est = estimate_transcribe_seconds(du_hint, model_size, quality_label)
            st.caption(
                f"Audio length ~**{du_hint / 60:.1f} min**. Very rough CPU hint **~{est / 60:.1f} min** "
                "(longer with diarization)."
            )

        col_a, col_b = st.columns(2)
        with col_a:
            run = st.button("Transcribe", type="primary", use_container_width=True)
        with col_b:
            save_btn = st.button("Save transcript to folder", use_container_width=True)

        if "latex_content" not in st.session_state:
            st.session_state.latex_content = ""
        if "last_transcript_plain" not in st.session_state:
            st.session_state.last_transcript_plain = ""

        if run:
            if not uploaded:
                st.warning("Please choose a WAV file first (Browse files above).")
            elif st.session_state.get("tx_running"):
                st.warning("A transcription is already running — wait or press **Stop transcription** below.")
            else:
                resolved_hf = resolve_hf_token_for_job()
                fd, job_audio_path = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                with open(job_audio_path, "wb") as f:
                    f.write(uploaded.getbuffer())

                result_q: queue.Queue = queue.Queue()
                cancel_ev = threading.Event()
                progress_path = str(
                    Path(tempfile.gettempdir()) / f"st_tx_{uuid.uuid4().hex}.json"
                )

                worker_kw = {
                    "use_diarization": use_diarization,
                    "model_size": model_size,
                    "compute_type": prof["compute_type"],
                    "beam_size": prof["beam_size"],
                    "language": language,
                    "initial_prompt": st.session_state.get("initial_prompt") or "",
                    "hotwords": st.session_state.get("hotwords") or "",
                    "vad_filter": vad_filter,
                    "moderator_txt": st.session_state.get("moderator_names") or "",
                    "panelist_txt": st.session_state.get("panelist_names") or "",
                    "resolved_hf": resolved_hf,
                }
                th = threading.Thread(
                    target=run_transcription_worker,
                    args=(job_audio_path, result_q, cancel_ev, progress_path),
                    kwargs=worker_kw,
                    daemon=True,
                )
                st.session_state.tx_queue = result_q
                st.session_state.tx_cancel_ev = cancel_ev
                st.session_state.tx_thread = th
                st.session_state.tx_progress_path = progress_path
                st.session_state.tx_running = True
                st.session_state.tx_wall_start = time.time()
                st.session_state.tx_finish_notice = None
                th.start()
                if use_diarization and not resolved_hf:
                    st.info(
                        "No Hugging Face token found — running **plain** transcription. "
                        "Add **`HF_TOKEN`** / **`HUGGINGFACE_HUB_TOKEN`** to env or secrets, "
                        "or paste a token under **Hugging Face token (optional override)**."
                    )

        @st.fragment(run_every=timedelta(seconds=1))
        def transcribe_poll():
            if not st.session_state.get("tx_running"):
                return
            ws = st.session_state.get("tx_wall_start")
            if ws is not None:
                elapsed_run = time.time() - float(ws)
                h, rem = divmod(int(elapsed_run), 3600)
                m, s = divmod(rem, 60)
                clock_disp = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
                st.caption(
                    f"**Run clock:** `{clock_disp}`  ·  **elapsed:** {format_duration_human(elapsed_run)}  ·  "
                    f"*Increases while this job is active (persists across refreshes only for this run).*"
                )

            pp = st.session_state.get("tx_progress_path")
            if pp and Path(pp).exists():
                try:
                    data = json.loads(Path(pp).read_text(encoding="utf-8"))
                    r = float(data.get("ratio", 0))
                    stage = data.get("stage", "Working…")
                    st.progress(
                        min(1.0, max(0.0, r)),
                        text=stage,
                    )
                    seq = data.get("seq")
                    upd_ts = data.get("updated_ts")
                    age = None
                    if upd_ts is not None:
                        try:
                            age = time.time() - float(upd_ts)
                        except (TypeError, ValueError):
                            age = None
                    act_parts = []
                    if seq is not None:
                        act_parts.append(f"progress writes **#{int(seq)}**")
                    if age is not None:
                        act_parts.append(f"last worker write **{age:.1f} s** ago")
                        if age < 15.0:
                            act_parts.append("status: **active** (updates fresh)")
                        elif age < 90.0:
                            act_parts.append(
                                "status: **quiet** (common while Whisper buffers audio or runs a long segment)"
                            )
                        else:
                            act_parts.append(
                                "status: **stale** — likely stuck if CPU/RAM stay idle for minutes"
                            )
                    if act_parts:
                        st.caption(" · ".join(act_parts))
                    if age is not None and age >= 90.0:
                        st.warning(
                            f"No progress update for **{age:.0f} s**. If **Python** and overall CPU are **idle**, "
                            f"the worker may be stuck. If CPU/RAM are **busy**, Whisper may still be working without "
                            f"streaming updates."
                        )
                    if isinstance(stage, str) and "diarization" in stage.lower():
                        st.caption(
                            "The Streamlit header spinner often **blinks** during background work — use **run clock**, "
                            "**worker writes #**, and **last write age** above instead."
                        )
                    eta = data.get("eta")
                    if eta is not None:
                        em, es = divmod(int(max(0, float(eta))), 60)
                        st.caption(f"Rough Whisper ETA (when available): **~{em} min {es} s**")
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    pass
            elif ws is not None:
                st.caption(
                    "_Waiting for first progress file from worker… (usually under a few seconds)_"
                )

            if st.button("Stop transcription", key="stop_tx_frag"):
                ev = st.session_state.get("tx_cancel_ev")
                if ev:
                    ev.set()
                st.caption(
                    "Stop requested. Whisper checks this between segments; **pyannote diarization** "
                    "cannot always abort until its pass finishes."
                )

            t = st.session_state.get("tx_thread")
            if t is None:
                return
            if t.is_alive():
                return
            t.join(timeout=3.0)
            rq = st.session_state.get("tx_queue")
            if rq is None:
                st.session_state.tx_running = False
                st.rerun()
                return
            try:
                item = rq.get_nowait()
            except queue.Empty:
                st.session_state.tx_persistent_error = (
                    "Transcription worker ended without sending a result. "
                    "The process may have crashed (check the terminal for a Python traceback). "
                    "Common causes: loading models from a thread bug (now fixed), or out-of-memory."
                )
                st.session_state.tx_running = False
                st.session_state.tx_thread = None
                st.rerun()
                return

            kind = item[0]
            t_run0 = st.session_state.get("tx_wall_start")
            dur_txt = (
                format_duration_human(time.time() - float(t_run0))
                if t_run0 is not None
                else "unknown"
            )
            if kind == "success":
                plain, latex = item[1], item[2]
                st.session_state.last_transcript_plain = plain
                st.session_state.latex_content = latex
                st.session_state.tx_persistent_error = None
                st.session_state.tx_last_completed_duration = dur_txt
                # Persist outside @st.fragment — widgets inside the fragment vanish on the next tick once
                # tx_running is False (fragment returns immediately), so the banner is rendered in the main tab.
                st.session_state.tx_finish_notice = {
                    "kind": "success",
                    "duration": dur_txt,
                }
            elif kind == "cancelled":
                st.session_state.tx_persistent_error = None
                st.session_state.tx_last_completed_duration = dur_txt
                st.session_state.tx_finish_notice = {
                    "kind": "cancelled",
                    "duration": dur_txt,
                }
            elif kind == "error":
                st.session_state.tx_persistent_error = item[1]
                st.session_state.tx_last_completed_duration = dur_txt
                st.session_state.tx_finish_notice = {
                    "kind": "error",
                    "duration": dur_txt,
                }
            st.session_state.tx_running = False
            st.session_state.tx_thread = None
            st.session_state.tx_wall_start = None
            # Fragment updates do not redraw the main script; without a full-app rerun the
            # "Transcription finished" banner (below) only appeared after the next click (e.g. Save).
            st.rerun()

        transcribe_poll()

        _fn = st.session_state.get("tx_finish_notice")
        if _fn:
            _k = _fn.get("kind")
            _du = _fn.get("duration", "")
            if _k == "success":
                st.success(
                    f"**Transcription finished** — total time **{_du}**. "
                    "You can **save** using **Save transcript to folder** below "
                    "(set the output folder in the sidebar first)."
                )
            elif _k == "cancelled":
                st.warning(
                    f"Transcription **stopped** after **{_du}**. "
                    "Temporary WAV and progress files for this job were deleted."
                )
            elif _k == "error":
                st.info(
                    f"Transcription **ended with an error** after **{_du}**. "
                    "See the error section above if details are shown."
                )
            if st.button("Dismiss message", key="dismiss_tx_finish_notice"):
                st.session_state.tx_finish_notice = None
                st.rerun()

        with st.expander("Why Activity Monitor may show little Python CPU"):
            st.markdown(
                """
- **Diarization / Whisper use native libraries** (PyTorch, etc.). Work often shows under the **Python**
  process, but you can still see stretches of **low CPU** during disk I/O, waiting, or work inside
  compiled libraries that does not pin one thread at 100%.
- **Apple Silicon**: some paths use **Accelerate** / **Metal**; not everything appears as classic “Python” CPU time.
- **Low CPU for a long time** plus **no new progress writes** for ~60+ s suggests a **hang** or stuck **network**
  download. **Worker write counter (#) increasing** every few seconds during diarization usually means the job is **still alive**.
"""
            )

        if st.session_state.get("tx_last_completed_duration"):
            st.caption(
                f"Last completed transcription took **{st.session_state.tx_last_completed_duration}**."
            )

        transcription_error_slot.empty()
        _txe = st.session_state.get("tx_persistent_error")
        if _txe:
            with transcription_error_slot.container():
                st.markdown("### Transcription failed")
                st.caption(
                    "This box appears at the **top** of the Transcribe tab after a run fails. "
                    "Expand **Full error text** and copy it if you need help debugging."
                )
                preview = _txe.strip()
                if len(preview) > 900:
                    preview = preview[:900] + "\n…"
                st.code(preview, language=None)
                with st.expander("Full error text (copy this)", expanded=True):
                    st.code(_txe, language=None)
                if st.button("Dismiss transcription error", key="dismiss_tx_err_banner"):
                    st.session_state.tx_persistent_error = None
                    st.rerun()

        st.caption(
            "Interruption deletes this job’s temp WAV and progress JSON under your OS temp folder. "
            "Shared caches (Whisper/Hugging Face model downloads) are left intact."
        )

        if st.session_state.get("last_transcript_plain"):
            st.text_area(
                "Preview (plain text)",
                value=st.session_state.last_transcript_plain,
                height=200,
            )

        if st.session_state.latex_content:
            st.text_area(
                "LaTeX preview",
                value=st.session_state.latex_content,
                height=220,
                help="Saved verbatim for diarized transcripts (uses \\textbf speaker lines).",
            )

        if save_btn:
            if not st.session_state.latex_content:
                st.warning("Transcribe first so there is something to save.")
            elif not out_dir.strip():
                st.warning("Please set an output folder path in the sidebar.")
            else:
                folder = Path(out_dir.strip()).expanduser().resolve()
                if not folder.is_dir():
                    st.error(f"Folder does not exist or is not a directory: {folder}")
                else:
                    fname = out_name.strip() or "transcript.tex"
                    if not fname.endswith(".tex"):
                        fname += ".tex"
                    dest = folder / fname
                    try:
                        dest.write_text(st.session_state.latex_content, encoding="utf-8")
                        st.success(f"Saved: {dest}")
                    except OSError as e:
                        st.error(f"Could not save file: {e}")

    with tab_summarize:
        st.markdown(
            """
            Upload a **`.tex`** transcript. Choose summary type, review the **exact system prompt** below,
            then generate. Save uses the **same output folder** and **Summary file name** from the sidebar.
            """
        )

        with st.expander("Executive summary — system prompt sent to Gemini", expanded=False):
            st.code(GEMINI_PROMPT_EXECUTIVE, language=None)

        with st.expander("Speaker bullet summary — system prompt sent to Gemini", expanded=False):
            st.code(GEMINI_PROMPT_SPEAKER_BULLETS, language=None)

        with st.expander("Panel Q&A (lengthy) — system prompt sent to Gemini", expanded=False):
            st.code(GEMINI_PROMPT_PANEL_QA, language=None)

        summary_kind = st.radio(
            "Summary type",
            ("Executive summary", "Speaker bullet summary", "Panel Q&A (lengthy)"),
            horizontal=True,
        )

        tex_upload = st.file_uploader(
            "LaTeX transcript file",
            type=["tex"],
            key="summary_tex_upload",
        )
        c1, c2 = st.columns(2)
        with c1:
            go_summary = st.button("Generate summary", type="primary", use_container_width=True)
        with c2:
            save_summary_btn = st.button("Save summary to LaTeX", use_container_width=True)

        if go_summary:
            key = get_gemini_api_key()
            if not key:
                st.error(
                    "No Gemini API key found. Add `GEMINI_API_KEY` or `GOOGLE_API_KEY` to secrets or env."
                )
            elif not tex_upload:
                st.warning("Please upload a `.tex` file first.")
            else:
                raw = tex_upload.getvalue().decode("utf-8", errors="replace")
                plain = extract_plain_from_transcript_latex(raw)
                if len(plain) < 40:
                    st.warning(
                        "Very little text found after extracting from LaTeX. "
                        "Check `\\begin{document}` … `\\end{document}`."
                    )
                if summary_kind == "Executive summary":
                    sys_prompt = GEMINI_PROMPT_EXECUTIVE
                elif summary_kind == "Speaker bullet summary":
                    sys_prompt = GEMINI_PROMPT_SPEAKER_BULLETS
                else:
                    sys_prompt = GEMINI_PROMPT_PANEL_QA
                with st.spinner("Calling Gemini…"):
                    try:
                        out = generate_summary_gemini(
                            plain,
                            model=summary_model,
                            api_key=key,
                            system_instruction=sys_prompt,
                        )
                        st.session_state["last_summary_text"] = out
                        st.session_state["last_summary_kind"] = summary_kind
                        st.subheader("Summary")
                        st.markdown(out)
                    except Exception as e:
                        st.error(f"Summary failed: {e}")

        if save_summary_btn:
            txt = st.session_state.get("last_summary_text") or ""
            if not txt.strip():
                st.warning('Generate a summary first (or click "Generate summary" again).')
            elif not out_dir.strip():
                st.warning("Please set an output folder in the sidebar.")
            else:
                folder = Path(out_dir.strip()).expanduser().resolve()
                if not folder.is_dir():
                    st.error(f"Folder does not exist or is not a directory: {folder}")
                else:
                    fname = summary_out_name.strip() or "summary.tex"
                    if not fname.endswith(".tex"):
                        fname += ".tex"
                    dest = folder / fname
                    body = summary_text_to_latex_body(txt)
                    doc = build_latex_document_raw_body(body)
                    try:
                        dest.write_text(doc, encoding="utf-8")
                        st.success(f"Saved summary: {dest}")
                    except OSError as e:
                        st.error(f"Could not save: {e}")


if __name__ == "__main__":
    main()
