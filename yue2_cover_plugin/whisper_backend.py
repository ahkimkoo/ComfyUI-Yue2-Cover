"""Unified HuggingFace Transformers Whisper backend using standard `ComfyUI/models/whisper/` directories.

Defaults to `ComfyUI/models/whisper/whisper-large-v3-turbo` (standard HuggingFace `openai/whisper-large-v3-turbo`
safetensors format) so weights are shared seamlessly with all other ComfyUI Whisper nodes without requiring
a duplicate `.pt` checkpoint.
"""

from __future__ import annotations

import logging
from math import gcd
import os
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from .downloader import get_checkpoints_dir

logger = logging.getLogger("ComfyUI-Yue2-Cover")

DEFAULT_WHISPER_REPO = "openai/whisper-small"
DEFAULT_WHISPER_DIRNAME = "whisper-small"
ZH_PROMPT = "以下是一首中文歌曲的歌词。"

KNOWN_WHISPER_REPOS: dict[str, str] = {
    "whisper-small": "openai/whisper-small",
    "whisper-medium": "openai/whisper-medium",
    "whisper-base": "openai/whisper-base",
    "whisper-tiny": "openai/whisper-tiny",
    "whisper-large-v3-turbo": "openai/whisper-large-v3-turbo",
    "whisper-large-v3": "openai/whisper-large-v3",
}

_MODEL_PRIORITY = (
    "small",
    "medium",
    "large-v3-turbo",
    "turbo",
    "large-v3",
    "large-v2",
    "large",
    "base",
    "tiny",
)


def get_whisper_models_dir(checkpoints_dir: str | Path | None = None) -> Path:
    """Resolve `<ComfyUI>/models/whisper` directory."""
    try:
        import folder_paths
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            p = Path(models_dir) / "whisper"
            p.mkdir(parents=True, exist_ok=True)
            return p
    except Exception:
        pass
    ckpt_dir = get_checkpoints_dir(checkpoints_dir)
    p = ckpt_dir.parent / "whisper"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_valid_hf_whisper_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return (
        (path / "model.safetensors").is_file()
        or (path / "model.safetensors.index.json").is_file()
        or (path / "pytorch_model.bin").is_file()
    )


def _rank_whisper_name(name: str) -> int:
    low = name.lower()
    for idx, key in enumerate(_MODEL_PRIORITY):
        if key in low:
            return idx
    return len(_MODEL_PRIORITY)


def list_whisper_model_options(checkpoints_dir: str | Path | None = None) -> list[str]:
    """Return dropdown options for `whisper_model`: local dirs under `ComfyUI/models/whisper/` first, then standard HF presets."""
    whisper_root = get_whisper_models_dir(checkpoints_dir)
    local_dirs = sorted(
        [d.name for d in whisper_root.iterdir() if _is_valid_hf_whisper_dir(d)],
        key=_rank_whisper_name,
    ) if whisper_root.is_dir() else []
    options = list(local_dirs)
    for preset in KNOWN_WHISPER_REPOS:
        if preset not in options:
            options.append(preset)
    return options or [DEFAULT_WHISPER_DIRNAME]


def resolve_hf_whisper_dir(
    checkpoints_dir: str | Path | None = None,
    auto_download: bool = True,
    model_name: str = "",
) -> Path:
    """Resolve a HuggingFace Whisper directory under `ComfyUI/models/whisper/` (or download the chosen preset)."""
    whisper_root = get_whisper_models_dir(checkpoints_dir)
    requested = (model_name or "").strip()

    if requested and requested.lower() != "auto":
        target = Path(requested) if os.path.isabs(requested) else (whisper_root / requested)
        if _is_valid_hf_whisper_dir(target):
            return target
        repo_id = KNOWN_WHISPER_REPOS.get(requested)
        if repo_id and auto_download:
            logger.info("Downloading %s into %s ...", repo_id, target)
            from huggingface_hub import snapshot_download

            target.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target),
                allow_patterns=["*.json", "*.txt", "*.safetensors"],
            )
            if not _is_valid_hf_whisper_dir(target):
                raise RuntimeError(f"Downloaded Whisper directory is incomplete: {target}")
            return target
        raise FileNotFoundError(
            f"Whisper model '{requested}' not found under {whisper_root} (expected config.json + model.safetensors)."
        )

    override = os.environ.get("YUE2_COVER_WHISPER", "").strip()
    if override:
        ov_path = Path(override)
        if _is_valid_hf_whisper_dir(ov_path):
            return ov_path

    preferred = whisper_root / DEFAULT_WHISPER_DIRNAME
    if _is_valid_hf_whisper_dir(preferred):
        return preferred

    # Reuse any other HuggingFace Whisper model already placed under ComfyUI/models/whisper/
    existing = [d for d in sorted(whisper_root.iterdir()) if _is_valid_hf_whisper_dir(d)]
    if existing:
        chosen = min(existing, key=lambda d: _rank_whisper_name(d.name))
        logger.info("Reusing existing HuggingFace Whisper model: %s", chosen)
        return chosen

    if not auto_download:
        raise FileNotFoundError(f"No HuggingFace Whisper model found in {whisper_root}")

    logger.info("Downloading %s into %s ...", DEFAULT_WHISPER_REPO, preferred)
    from huggingface_hub import snapshot_download

    preferred.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DEFAULT_WHISPER_REPO,
        local_dir=str(preferred),
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    if not _is_valid_hf_whisper_dir(preferred):
        raise RuntimeError(f"Downloaded Whisper directory is incomplete: {preferred}")
    return preferred


def load_audio_16k_mono(wav_path: str | Path) -> np.ndarray:
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = wav.mean(axis=1).astype(np.float32)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    return mono


SUPPORTED_ASR_LANGUAGES = ("zh", "en", "ja", "ko", "yue")


def infer_language_from_style(style: str) -> str:
    """Infer Whisper language code from explicit language keywords in `style`, or return ''."""
    s = (style or "").lower()
    if not s.strip():
        return ""
    if any(k in s for k in ("cantonese", "粤语", "粵語")):
        return "yue"
    if any(k in s for k in ("mandarin", "chinese", "c-pop", "cpop", "mandopop", "中文", "国语", "國語", "华语", "華語")):
        return "zh"
    if any(k in s for k in ("japanese", "j-pop", "jpop", "日语", "日文")):
        return "ja"
    if any(k in s for k in ("korean", "k-pop", "kpop", "韩语", "韓語", "韩文")):
        return "ko"
    if any(k in s for k in ("english", "英文", "英语", "英語")):
        return "en"
    return ""


def _detect_language_hf(model, processor, audio_16k: np.ndarray, device: torch.device, dtype: torch.dtype, start_sec: float = 0.0) -> str:
    """Detect sung language by summing Whisper language probabilities across up to 5 windows.

    Instrumental solos/intros typically produce low-confidence English priors (~0.5-0.65),
    whereas real singing produces >0.95 confidence in the true language. Weighting by
    squared probability (p^2) suppresses noisy instrumental windows cleanly.
    """
    dur = len(audio_16k) / 16000.0
    if dur <= 35.0:
        starts = [0.0]
    else:
        # Sample evenly across the song (avoiding very end outro) + the requested vocal window
        max_start = max(0.0, dur - 30.0)
        starts = [0.0, max_start * 0.25, max_start * 0.50, max_start * 0.75]
        if start_sec > 0.0 and all(abs(start_sec - s) >= 10.0 for s in starts):
            starts.append(min(start_sec, max_start))

    lang_to_id = getattr(getattr(model, "generation_config", None), "lang_to_id", None) or {}
    lang_tok_ids = list(lang_to_id.values())
    dec_start = getattr(model.config, "decoder_start_token_id", None)

    scores: dict[str, float] = {}
    for st in starts:
        s0 = max(0, int(st * 16000))
        clip = audio_16k[s0 : s0 + 30 * 16000]
        if len(clip) < 1600:
            clip = audio_16k[: 30 * 16000]
        inputs = processor(clip, sampling_rate=16000, return_tensors="pt")
        feats = inputs.input_features.to(device=device, dtype=dtype)
        try:
            if lang_tok_ids and dec_start is not None:
                dec_in = torch.tensor([[dec_start]], device=device)
                logits = model(input_features=feats, decoder_input_ids=dec_in).logits[0, 0]
                probs = torch.softmax(logits[lang_tok_ids].float(), dim=-1)
                top_val, top_idx = torch.max(probs, dim=-1)
                p = float(top_val.item())
                tok = processor.tokenizer.decode([lang_tok_ids[int(top_idx.item())]]).strip()
                m = re.search(r"<\|([a-z]{2,3})\|>", tok)
                if m:
                    code = m.group(1)
                    # p^3 heavily favors high-confidence vocal windows (0.99^3=0.97)
                    # over uncertain instrumental windows (0.60^3=0.22)
                    scores[code] = scores.get(code, 0.0) + (p ** 3)
            else:
                lang_ids = model.detect_language(feats)
                tok = processor.tokenizer.decode([int(lang_ids[0])]).strip()
                m = re.search(r"<\|([a-z]{2,3})\|>", tok)
                if m:
                    code = m.group(1)
                    scores[code] = scores.get(code, 0.0) + 1.0
        except Exception:
            pass
    if scores:
        best_lang = max(scores.items(), key=lambda kv: kv[1])[0]
        logger.info("Whisper auto language scores: %s -> %s", {k: round(v, 3) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])[:4]}, best_lang)
        return best_lang
    return "zh"


def _chunks_to_segments(
    chunks: list[dict],
    offset_sec: float = 0.0,
    word_level: bool = False,
    fallback_text: str = "",
    window_dur: float = 0.0,
) -> list[dict]:
    if not chunks:
        txt = (fallback_text or "").strip()
        if txt:
            e = round(offset_sec + max(1.0, window_dur), 3)
            return [{"start": round(offset_sec, 3), "end": e, "text": txt, "words": [{"w": txt, "s": round(offset_sec, 3), "e": e}]}]
        return []
    if not word_level:
        segs = []
        for ch in chunks:
            txt = (ch.get("text") or "").strip()
            ts = ch.get("timestamp") or (0.0, 0.0)
            s = float(ts[0] or 0.0) + offset_sec
            raw_e = ts[1]
            e = (float(raw_e) + offset_sec) if raw_e is not None else (s + max(1.5, window_dur * 0.25))
            if e <= s + 0.1:
                # Guard against collapsed (0.0, 0.0) timestamps so downstream noise filters don't drop real lyrics
                e = max(s + 1.5, offset_sec + min(window_dur, 4.0) if window_dur > 0 else s + 1.5)
            if txt:
                segs.append({"start": round(s, 3), "end": round(e, 3), "text": txt, "words": [{"w": txt, "s": round(s, 3), "e": round(e, 3)}]})
        return segs

    # Group word chunks into sentence/phrase segments separated by >=0.8s pauses or punctuation
    segs: list[dict] = []
    cur_words: list[dict] = []
    cur_text: list[str] = []
    for ch in chunks:
        wtxt = (ch.get("text") or "")
        if not wtxt.strip():
            continue
        ts = ch.get("timestamp") or (0.0, 0.0)
        ws = float(ts[0] or 0.0) + offset_sec
        we = float(ts[1] if ts[1] is not None else ws + 0.2) + offset_sec
        if cur_words and (ws - cur_words[-1]["e"] >= 0.8 or len(cur_words) >= 24):
            segs.append({
                "start": round(cur_words[0]["s"], 3),
                "end": round(cur_words[-1]["e"], 3),
                "text": "".join(cur_text).strip(),
                "words": list(cur_words),
            })
            cur_words.clear()
            cur_text.clear()
        cur_words.append({"w": wtxt, "s": round(ws, 3), "e": round(we, 3)})
        cur_text.append(wtxt)
        if re.search(r"[，。,.!?！？]\s*$", wtxt):
            segs.append({
                "start": round(cur_words[0]["s"], 3),
                "end": round(cur_words[-1]["e"], 3),
                "text": "".join(cur_text).strip(),
                "words": list(cur_words),
            })
            cur_words.clear()
            cur_text.clear()
    if cur_words:
        segs.append({
            "start": round(cur_words[0]["s"], 3),
            "end": round(cur_words[-1]["e"], 3),
            "text": "".join(cur_text).strip(),
            "words": list(cur_words),
        })
    return segs


@torch.inference_mode()
def transcribe_audio_hf(
    wav_path: str | Path,
    language_hint: str = "",
    checkpoints_dir: str | Path | None = None,
    word_timestamps: bool = False,
    clip_spans: list[list[float]] | None = None,
    detect_window_start: float = 0.0,
    whisper_model: str = "",
) -> tuple[str, list[dict]]:
    """Transcribe audio with HuggingFace Transformers Whisper from `ComfyUI/models/whisper/`."""
    import comfy.model_management
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model_dir = resolve_hf_whisper_dir(
        checkpoints_dir=checkpoints_dir,
        auto_download=True,
        model_name=whisper_model,
    )
    dev = comfy.model_management.get_torch_device()
    is_cuda = dev.type == "cuda"
    if is_cuda:
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    dtype = torch.float16 if is_cuda else torch.float32

    logger.info("Loading HuggingFace Whisper from %s (%s) ...", model_dir, dev)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        str(model_dir),
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(dev)
    model.eval()

    try:
        audio_16k = load_audio_16k_mono(wav_path)
        hint = (language_hint or "").strip().lower()
        if hint in SUPPORTED_ASR_LANGUAGES:
            lang = hint
            lang_src = "hint"
        else:
            lang = _detect_language_hf(model, processor, audio_16k, dev, dtype, start_sec=detect_window_start)
            lang_src = "auto"
        logger.info("Whisper ASR language=%s (source=%s, audio=%.1fs)", lang, lang_src, len(audio_16k) / 16000.0)

        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            batch_size=1,
            dtype=dtype,
            device=dev,
        )

        def _run_pass(
            buf_16k: np.ndarray,
            ts_setting,
            g_kwargs: dict,
            is_word_level: bool,
        ) -> list[dict]:
            segs_out: list[dict] = []
            if clip_spans:
                spans_list = clip_spans
            elif len(buf_16k) > 30 * 16000:
                dur = len(buf_16k) / 16000.0
                win = 28.0
                spans_list = []
                t = 0.0
                while t < dur - 0.5:
                    spans_list.append([t, min(dur, t + win)])
                    t += win
            else:
                spans_list = None

            if spans_list:
                for a, b in spans_list:
                    s0 = max(0, int(a * 16000))
                    s1 = min(len(buf_16k), int(b * 16000))
                    if s1 - s0 < 1600:
                        continue
                    out = asr_pipe(buf_16k[s0:s1], return_timestamps=ts_setting, generate_kwargs=g_kwargs)
                    segs_out.extend(
                        _chunks_to_segments(
                            out.get("chunks") or [],
                            offset_sec=a,
                            word_level=is_word_level,
                            fallback_text=out.get("text") or "",
                            window_dur=(s1 - s0) / 16000.0,
                        )
                    )
            else:
                out = asr_pipe(buf_16k, return_timestamps=ts_setting, generate_kwargs=g_kwargs)
                segs_out = _chunks_to_segments(
                    out.get("chunks") or [],
                    offset_sec=0.0,
                    word_level=is_word_level,
                    fallback_text=out.get("text") or "",
                    window_dur=len(buf_16k) / 16000.0,
                )
            return segs_out

        gen_kwargs: dict = {
            "language": lang,
            "task": "transcribe",
            "temperature": (0.0, 0.2, 0.4, 0.6),
            "condition_on_prev_tokens": False,
        }
        if lang in ("zh", "yue"):
            try:
                gen_kwargs["prompt_ids"] = processor.get_prompt_ids(ZH_PROMPT, return_tensors="pt").to(dev)
            except Exception:
                pass

        ts_mode = "word" if word_timestamps else True
        try:
            all_segments = _run_pass(audio_16k, ts_mode, gen_kwargs, word_timestamps)
        except Exception:
            # Some transformers versions only accept scalar temperature
            gen_kwargs["temperature"] = 0.0
            all_segments = _run_pass(audio_16k, ts_mode, gen_kwargs, word_timestamps)

        # Fallback 1: if pass 1 produced empty output, retry without prompt_ids using segment timestamps and mild temperature.
        if not all_segments:
            logger.warning("Whisper pass 1 returned empty segments; retrying without prompt_ids ...")
            fb_kwargs = {
                "language": lang,
                "task": "transcribe",
                "temperature": 0.2,
                "condition_on_prev_tokens": False,
            }
            all_segments = _run_pass(audio_16k, True, fb_kwargs, False)

        # Fallback 2: if timestamped decoding still produced empty output, decode plain text without timestamps
        if not all_segments:
            logger.warning("Whisper timestamped fallback returned empty; retrying plain-text decoding ...")
            fb_kwargs2 = {
                "language": lang,
                "task": "transcribe",
                "temperature": 0.4,
                "condition_on_prev_tokens": False,
            }
            all_segments = _run_pass(audio_16k, False, fb_kwargs2, False)

        return lang, all_segments
    finally:
        del model
        del processor
        if is_cuda:
            torch.cuda.empty_cache()
