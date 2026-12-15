"""Speech-to-text.

Two engines:
- "mlx" (default): mlx-whisper, which runs on the Apple-Silicon GPU. On an
  M-series Mac this is ~25-50x faster than the CPU path — large-v3-turbo
  transcribes a short utterance in ~0.2s — so we default to the most accurate
  model and still feel instant.
- "faster-whisper": CTranslate2 on CPU. Portable fallback; much slower on Mac
  because it can't use the GPU.

Both bias toward custom-vocabulary terms via initial_prompt.

Swedish gets a specialist: see SWEDISH_MODELS and Transcriber.swedish_model.
"""

import re
import sys

# config model name -> mlx-community HF repo
_MLX_REPOS = {
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    # KB-Whisper (KBLab, fine-tuned on 50 000 h of Swedish): roughly a third
    # fewer Swedish errors than whisper-large-v3, and even the small one beats
    # it. Swedish-only — reached via swedish_model, never via the Model menu.
    # Community MLX conversions (no official mlx-community build exists).
    "kb-small": "Leonidng/kb-whisper-small-mlx",
    "kb-large": "jegeblad/kb-whisper-large-mlx-q8",
}

# Values accepted by stt.swedish_model ("Swedish accuracy" menu).
SWEDISH_MODELS = ("kb-small", "kb-large")


# Languages dictation is expected in, most likely first. Auto-detect only ever
# picks one of these: letting Whisper choose among all 99 turned short Swedish
# phrases into Arabic/Romanian/German gibberish ("Du kan läsa mejlet" -> "Läsa
# meelet", detected "ar" — real log, 2026-12-14).
DEFAULT_LANGUAGES = ("sv", "en", "es")

# A non-primary language must win this clearly. Measured: real speech scores
# 0.96-0.99 for its language; a key tap, room noise or the start cue leaking
# into the mic scores 0.2-0.4 "en". Below the bar the take goes to the primary
# language's model, which answers noise with nothing instead of inventing
# words (turbo looped "title title title…" for 1.5 s on the same audio).
LANG_CONFIDENCE = 0.6


def pick_language(probs, allowed, confidence=LANG_CONFIDENCE):
    """Choose a language from Whisper's probabilities, restricted to *allowed*
    (first entry = primary). Returns (language, its probability)."""
    allowed = [a for a in (allowed or DEFAULT_LANGUAGES) if a]
    primary = allowed[0]
    best = max(allowed, key=lambda a: probs.get(a, 0.0))
    p = float(probs.get(best, 0.0))
    if best != primary and p < confidence:
        return primary, float(probs.get(primary, 0.0))
    return best, p


def is_prompt_echo(text, prompt):
    """True when *text* is just a piece of the vocabulary prompt read back.
    Whisper does that on audio with no speech in it ("Sriracha, Chimichurri,
    claude." from two seconds of room noise — measured). One word is kept: a
    dictated lone "Claude" is real."""
    words = re.findall(r"[^\W_]+", (text or "").lower())
    if len(words) < 2 or not prompt:
        return False
    vocab = re.findall(r"[^\W_]+", prompt.lower())
    n = len(words)
    return any(vocab[i:i + n] == words for i in range(len(vocab) - n + 1))


def _install_model_cache():
    """Keep EVERY Whisper model loaded, not just the last one used.

    mlx-whisper's ModelHolder caches a single model, so alternating between
    the general and the Swedish model reloaded 1.6 GB from disk on every
    Swedish dictation: +0.25 s when the files are in the page cache, seconds
    when After Effects has pushed them out. Returns the transcribe module.
    """
    import mlx_whisper  # noqa: F401  (lazy: pulls in MLX)

    mod = sys.modules["mlx_whisper.transcribe"]
    if getattr(mod.ModelHolder, "_keeps_all", False):
        return mod

    class _Models:
        _keeps_all = True
        _loaded = {}

        @classmethod
        def get_model(cls, model_path, dtype):
            key = (model_path, str(dtype))
            model = cls._loaded.get(key)
            if model is None:
                model = cls._loaded[key] = mod.load_model(model_path,
                                                          dtype=dtype)
            return model

    mod.ModelHolder = _Models
    return mod


def build_initial_prompt(terms):
    """Turn a vocabulary term list into a Whisper initial_prompt string.

    Seeding the decoder with the terms biases it toward those exact spellings,
    so names/jargon/brands transcribe correctly. Returns None when empty.
    """
    terms = [t.strip() for t in (terms or []) if t and t.strip()]
    return ("Vocabulary: " + ", ".join(terms) + ".") if terms else None


class Transcriber:
    """Transcribes 16 kHz mono float32 audio to text. Models load lazily and
    are cached in memory, so only the first use per model pays the load cost.
    """

    def __init__(self, model="large-v3-turbo", engine="mlx", language=None,
                 vad_filter=True, device="cpu", compute_type="int8",
                 initial_prompt=None, swedish_model=None, languages=None):
        self.model_name = model
        self.engine = engine
        self.language = language or None  # None/"" -> auto-detect per utterance
        self.vad_filter = vad_filter
        self.device = device
        self.compute_type = compute_type
        self.initial_prompt = initial_prompt
        # KB-Whisper name (see SWEDISH_MODELS) to handle Swedish with, or None
        # for "one model for every language". MLX engine only.
        self.swedish_model = swedish_model or None
        # Auto-detect candidates, primary first (see DEFAULT_LANGUAGES).
        self.languages = tuple(languages or DEFAULT_LANGUAGES)
        self.last_timing = {}  # seconds per stage of the last transcription
        self._fw_model = None  # faster-whisper instance (lazy)
        self._mlx_pool = None  # single-thread executor for MLX (lazy)
        self._mlx_fails = 0    # consecutive MLX failures -> auto-disable
        self._sv_fails = 0     # consecutive Swedish-model failures -> give up
        self.last_language = None  # language of the most recent transcription
                                   # (forced language, else what STT detected) —
                                   # lets the ask flow skip TTS for non-English.
        self.last_model = None     # model name that produced last_language's text
                                   # (a kb-* name when Swedish routing kicked in)
        self.last_segments = None  # [(start_s, end_s, text)] of the last
                                   # transcription — file transcription uses the
                                   # gaps between them to break paragraphs

    def warm(self):
        """Preload the MLX model(s) by pushing half a second of silence through
        each, so the first real dictation doesn't pay the model-load cost.
        Blocks until loaded — run it on a background thread (see
        PushToTalkApp.prewarm). mlx-whisper caches models process-wide, so the
        warmth survives _rebuild_transcriber (model/language switches).
        """
        if self.engine != "mlx":
            return  # faster-whisper is the rarely-used CPU fallback; skip
        import numpy as np

        silence = np.zeros(8000, dtype=np.float32)
        pool = self._ensure_pool()
        # Forced language: skips detection, and keeps warm-up out of the log.
        pool.submit(self._run_mlx, silence, self.model_name,
                    self.language or "en").result()
        if self.swedish_model:
            pool.submit(self._run_mlx, silence, self.swedish_model,
                        "sv").result()

    def transcribe(self, audio):
        """audio: 1-D float32 at 16 kHz. Returns the joined transcript string."""
        if audio is None or len(audio) == 0:
            return ""
        if self.engine == "mlx":
            try:
                text = self._transcribe_mlx(audio)
                self._mlx_fails = 0
                return text
            except Exception as exc:
                # Never let an MLX failure (e.g. the GPU-stream threading error
                # "There is no Stream(gpu, N) in current thread") kill dictation:
                # fall back to the CPU engine for this utterance, and disable
                # MLX after repeated failures so we stop paying its retry cost.
                self._mlx_fails += 1
                print(f"[stt] mlx-whisper failed "
                      f"({type(exc).__name__}: {exc}); using faster-whisper",
                      flush=True)
                if isinstance(exc, ImportError) or self._mlx_fails >= 2:
                    print("[stt] disabling mlx for this session", flush=True)
                    self.engine = "faster-whisper"
        return self._transcribe_faster_whisper(audio)

    # ------------------------------------------------------------- mlx (GPU)

    def _ensure_pool(self):
        # MLX arrays and GPU streams are thread-affine: a model cached on the
        # thread that first loaded it cannot be evaluated from another thread
        # ("There is no Stream(gpu, N) in current thread"). on_release spawns a
        # fresh thread per dictation, so we pin ALL MLX work to one persistent
        # worker thread and block on its result. The worker needs a BIG stack:
        # MLX's graph compiler recurses with graph depth and blew the 512KB
        # secondary-thread default sky high (SIGBUS in compile_dfs, app dead,
        # no traceback) — see app/threads.py.
        if self._mlx_pool is None:
            from .threads import single_worker_pool

            self._mlx_pool = single_worker_pool("mlx-stt")
        return self._mlx_pool

    def _transcribe_mlx(self, audio):
        pool = self._ensure_pool()
        run = lambda model, lang=None: pool.submit(  # noqa: E731
            self._run_mlx, audio, model, lang
        ).result()
        self.last_timing = {}

        language = self.language
        if language is None:
            # One cheap pass (~0.08 s) decides the language, restricted to the
            # ones the user dictates in; then exactly ONE decode on the right
            # model. Before, the general model transcribed everything just to
            # learn the language and Swedish was then decoded a second time.
            language, p = pool.submit(self._detect_language, audio).result()
            print(f"[stt] language: {language} (p={p:.2f})", flush=True)
        if language == "sv" and self.swedish_model:
            try:
                return run(self.swedish_model, "sv")
            except Exception as exc:
                # A broken/missing Swedish model must never cost the
                # dictation — the general model handles Swedish too.
                self._sv_fails += 1
                print(f"[stt] {self.swedish_model} failed "
                      f"({type(exc).__name__}: {exc}); using "
                      f"{self.model_name}", flush=True)
                if self._sv_fails >= 2:
                    print("[stt] disabling the Swedish model for this "
                          "session", flush=True)
                    self.swedish_model = None
        return run(self.model_name, language)

    def _detect_language(self, audio):
        """(language, probability) for *audio*, from the general model's
        language head, limited to self.languages. Runs on the MLX worker."""
        import time

        import mlx.core as mx

        t0 = time.monotonic()
        mod = _install_model_cache()
        repo = _MLX_REPOS.get(self.model_name, _MLX_REPOS["large-v3-turbo"])
        model = mod.ModelHolder.get_model(repo, mx.float16)
        mel = mod.log_mel_spectrogram(audio, n_mels=model.dims.n_mels,
                                      padding=mod.N_SAMPLES)
        segment = mod.pad_or_trim(mel, mod.N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = model.detect_language(segment)
        picked = pick_language(probs, self.languages)
        self.last_timing["detect"] = time.monotonic() - t0
        return picked

    def _run_mlx(self, audio, model_name, language=None):
        import time

        import mlx_whisper  # lazy: pulls in MLX

        _install_model_cache()
        t0 = time.monotonic()
        repo = _MLX_REPOS.get(model_name, _MLX_REPOS["large-v3-turbo"])
        language = language or self.language
        # Dictation utterances are independent — never seed a window with the
        # previous window's text. Conditioning lets a repetition loop in one
        # 30s window poison every following window (Whisper keeps the last
        # decode even when all temperature fallbacks fail its quality checks;
        # cleanup.collapse_repeats is the net for loops within a window).
        # Three temperatures instead of six: each failed attempt on a
        # hopeless take (noise, a key tap) is a full decode of waiting.
        opts = {"path_or_hf_repo": repo, "condition_on_previous_text": False,
                "temperature": (0.0, 0.4, 0.8)}
        if self.initial_prompt:
            opts["initial_prompt"] = self.initial_prompt
        if language:
            opts["language"] = language
        result = mlx_whisper.transcribe(audio, **opts)
        text = (result.get("text") or "").strip()
        if is_prompt_echo(text, self.initial_prompt):
            print(f"[stt] dropped vocabulary echo: {text!r}", flush=True)
            text, result = "", {"segments": []}
        self.last_language = language or result.get("language")
        self.last_model = model_name
        self.last_segments = [
            (float(s.get("start", 0.0)), float(s.get("end", 0.0)),
             (s.get("text") or "").strip())
            for s in result.get("segments", [])
            if (s.get("text") or "").strip()
        ]
        self.last_timing["decode"] = time.monotonic() - t0
        return text

    # ------------------------------------------------------ faster-whisper (CPU)

    def _ensure_fw(self):
        if self._fw_model is None:
            from faster_whisper import WhisperModel  # lazy: slow import

            self._fw_model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )
        return self._fw_model

    def _transcribe_faster_whisper(self, audio):
        model = self._ensure_fw()
        segments, info = model.transcribe(
            audio,
            language=self.language,
            vad_filter=self.vad_filter,
            initial_prompt=self.initial_prompt,
        )
        segments = list(segments)  # the generator is single-use
        text = " ".join(seg.text.strip() for seg in segments).strip()
        self.last_language = self.language or info.language
        self.last_model = self.model_name  # CPU path has no Swedish specialist
        self.last_segments = [
            (float(seg.start), float(seg.end), seg.text.strip())
            for seg in segments if seg.text.strip()
        ]
        if self.language is None and text:
            print(f"[stt] detected language: {info.language} "
                  f"(p={info.language_probability:.2f})", flush=True)
        return text
