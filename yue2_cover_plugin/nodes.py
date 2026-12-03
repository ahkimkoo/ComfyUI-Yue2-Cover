"""ComfyUI custom nodes for voice-preserving YuE2 song covers (Ornn8/yue2-cover).

Three decoupled nodes designed to combine with ComfyUI's official YuE2 nodes:
1. `YuE2AudioToLyrics`: `audio -> lyrics` via HuggingFace Whisper (`ComfyUI/models/whisper/`)
   with optional NetEase Cloud Music online lyrics lookup & typo correction.
2. `YuE2AddTimbre`: Chainable builder `(audio, lyrics, [name], [timbre_lib]) -> timbre_lib`
   mirroring `Ornn8/yue2-cover/tools/add_reference.py` (bundles each reference clip with its own lyrics).
3. `YuE2VoiceCover`: `(model, clip, vae, abc, style, lyrics, [timbre_lib]) -> (audio, selected_timbre)`.
   Supports 0 (pure-style), 1 (single reference), or 2+ (auto-selected best tempo match) references.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from .abc_tools import parse_abc, sanitize_target_abc, transpose_abc
from .audio_features import select_best_reference
from .downloader import ensure_model, get_checkpoints_dir
from .generator import (
    cut_prefix_and_trim_seam,
    generate_style_only_conditioning,
    generate_voice_cover_conditioning,
    synthesize_audio_from_conditioning,
)
from .lyrics_planner import (
    build_composite_lyrics_and_ties,
    build_target_only_lyrics_and_ties,
    format_style,
)
from .realaudio_encoder import encode_audio_to_semantic_tokens, validate_codes
from .reference_prep import (
    analyze_timbre_reference,
    build_reference_composite_plan,
)
from .source_asr import transcribe_source_audio_to_lrc
from .style_builder import (
    GENRE_TAGS,
    INSTRUMENT_TAGS,
    LANGUAGE_TAGS,
    VOCAL_TAGS,
    build_yue2_style_prompt,
)
from .whisper_backend import DEFAULT_WHISPER_DIRNAME, list_whisper_model_options

logger = logging.getLogger("ComfyUI-Yue2-Cover")


class YuE2AudioToLyrics:
    """Dedicated Lyrics Recognition & Lookup Node: `audio -> lyrics` (Whisper + optional NetEase LRC lookup)."""

    SEARCH_ALIASES = ["yue2 lyrics", "audio to lyrics", "whisper lyrics", "听歌识词", "歌词识别"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Input song or singer reference clip to transcribe into timed LRC / plain lyrics.",
                    },
                ),
            },
            "optional": {
                "whisper_model": (
                    list_whisper_model_options(),
                    {
                        "default": DEFAULT_WHISPER_DIRNAME,
                        "tooltip": "HuggingFace Whisper model under `ComfyUI/models/whisper/` (defaults to `whisper-small`; local folders appear first).",
                    },
                ),
                "asr_language": (
                    ["auto", "zh", "en", "ja", "ko", "yue"],
                    {
                        "default": "auto",
                        "tooltip": "Language for Whisper lyrics ASR (`auto` uses probability-weighted multi-window audio detection; pick explicitly if needed).",
                    },
                ),
                "lyrics_lookup": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Online lyrics lookup (NetEase Cloud Music LRC): upgrades recognized lyrics to official timed LRC and corrects Whisper typos (falls back silently if offline or for original songs).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("lyrics",)
    FUNCTION = "recognize_lyrics"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Recognize song or reference-clip lyrics directly from input audio using HuggingFace Whisper "
        "(`ComfyUI/models/whisper/`, default `whisper-small`) with optional NetEase Cloud Music LRC lookup."
    )

    def recognize_lyrics(
        self,
        audio: dict,
        whisper_model: str = DEFAULT_WHISPER_DIRNAME,
        asr_language: str = "auto",
        lyrics_lookup: bool = True,
    ):
        checkpoints_dir = get_checkpoints_dir()
        resolved_lang = "" if asr_language == "auto" else asr_language

        lyrics_out = transcribe_source_audio_to_lrc(
            source_audio=audio,
            target_abc="",
            checkpoints_dir=checkpoints_dir,
            lyrics_lookup=lyrics_lookup,
            language_hint=resolved_lang,
            whisper_model=whisper_model,
        )
        return (lyrics_out.strip(),)


class YuE2AddTimbre:
    """Chainable Reference Library Builder: `(audio, abc, [lyrics], [name], [timbre_lib]) -> timbre_lib`."""

    SEARCH_ALIASES = ["yue2 timbre", "add timbre", "timbre library", "reference voice", "参考音色"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Singer voice reference clip (recommended 25-40s of clear singing, matching Ornn8/yue2-cover).",
                    },
                ),
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "ABC score of this reference clip. Connect `abc` from official `SheetSage2 Audio to ABC` (no built-in SheetSage2 needed).",
                    },
                ),
            },
            "optional": {
                "lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Optional lyrics sung in this reference clip. Leave empty to mark the reference prefix as [Intro] with no reference lyrics (0% chance of singing reference lyrics instead of your target lyrics; recommended with cfg_scale >= 1.5). Only fill if you have accurate lyrics matching the clip.",
                    },
                ),
                "name": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "Optional label for this reference clip (e.g. 'ballad', 'rock'). Defaults to timbre_1, timbre_2, ...",
                    },
                ),
                "timbre_lib": (
                    "YUE2_TIMBRE_LIB",
                    {
                        "tooltip": "Optional upstream `YUE2_TIMBRE_LIB` to chain multiple reference clips together.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("YUE2_TIMBRE_LIB",)
    RETURN_NAMES = ("timbre_lib",)
    FUNCTION = "add_timbre"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Bundle one singer reference audio clip with its SheetSage2 ABC score (and optional lyrics) into a `YUE2_TIMBRE_LIB`. "
        "Leave `lyrics` empty to prevent YuE2 from ever singing reference lyrics instead of your target lyrics."
    )

    def add_timbre(
        self,
        audio: dict,
        abc: str,
        lyrics: str = "",
        name: str = "",
        timbre_lib: list | None = None,
    ):
        clean_abc = (abc or "").strip()
        if not clean_abc:
            raise ValueError(
                "Empty `abc` in `YuE2 Add Timbre`. Connect `SheetSage2 Audio to ABC` (run on this reference audio) to `abc`."
            )
        clean_lyrics = (lyrics or "").strip()
        items = list(timbre_lib) if timbre_lib else []
        label = (name or "").strip() or f"timbre_{len(items) + 1}"
        items.append({"name": label, "audio": audio, "abc": clean_abc, "lyrics": clean_lyrics})
        return (items,)


class YuE2VoiceCover:
    """Keep-Timbre YuE2 Song Cover Node: `(model, clip, vae, abc, style, lyrics, [timbre_lib]) -> (audio, selected_timbre)`."""

    SEARCH_ALIASES = ["yue2 cover", "voice cover", "timbre cover", "音色翻唱", "翻唱"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": "Connect MODEL from official Load Checkpoint (YuE2).",
                    },
                ),
                "clip": (
                    "CLIP",
                    {
                        "tooltip": "Connect CLIP from official Load Checkpoint (YuE2).",
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": "Connect VAE from official Load Checkpoint (YuE2).",
                    },
                ),
                "abc": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "Required ABC notation score. Connect `abc` from official `SheetSage2 Audio to ABC` or `YuE2 Generate ABC`.",
                    },
                ),
                "style": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "Mandarin female vocal, emotional C-pop ballad, acoustic guitar, warm piano, natural studio recording",
                        "tooltip": "Musical style, genre, language, tempo, and arrangement description.",
                    },
                ),
                "lyrics": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "",
                        "tooltip": "Required target song lyrics ([Verse]/[Chorus] blocks, LRC [mm:ss.xx] timestamps, or plain lines). Connect `YuE2 Audio to Lyrics` or paste manually.",
                    },
                ),
            },
            "optional": {
                "seed": (
                    "INT",
                    {
                        "default": 42,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                        "tooltip": "Generation seed (automatically retries with derived seeds if an early stop occurs).",
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 32,
                        "min": 4,
                        "max": 128,
                        "tooltip": "NAR flow-matching steps (32 with dpm_2 = 64 ODE evaluations, matching Ornn8/yue2-cover).",
                    },
                ),
                "max_retries": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 6,
                        "tooltip": "Maximum fresh-seed attempts if YuE2 stops right after the forced voice prefix.",
                    },
                ),
                "trim_seam": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Trim leading dead air after cutting off the reference voice prefix.",
                    },
                ),
                "transpose_semitones": (
                    "INT",
                    {
                        "default": 0,
                        "min": -12,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Manual key transposition in semitones (0 = unchanged, matching Ornn8/yue2-cover). For cross-gender covers: use +3 to +5 for female vocal covering a male song (prevents switching to male voice), or -3 to -5 for male vocal covering a female song.",
                    },
                ),
                "cfg_scale": (
                    "FLOAT",
                    {
                        "default": 1.8,
                        "min": 1.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "AR style & lyrics guidance strength. Default 1.8 strongly locks onto your target `lyrics` and `style` while preserving singer timbre (recommended 1.5–2.2, especially when `YuE2 Add Timbre` lyrics is empty). Lower to 1.0 only for max speed when not changing lyrics/style.",
                    },
                ),
                "max_duration": (
                    "FLOAT",
                    {
                        "default": 360.0,
                        "min": 0.0,
                        "max": 900.0,
                        "step": 1.0,
                        "tooltip": "Maximum output song duration in seconds (matches official YuE2GenerateMusic; 0 = unlimited / follow full ABC score). Set to e.g. 30–60s for fast timbre/style preview on long songs.",
                    },
                ),
                "timbre_lib": (
                    "YUE2_TIMBRE_LIB",
                    {
                        "tooltip": "Optional singer reference library from `YuE2 Add Timbre` (chain 1 to N clips). Leave unconnected for pure `style` mode without voice cloning.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "selected_timbre")
    FUNCTION = "generate_cover"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Zero-shot voice-preserving song cover based on Ornn8/yue2-cover. "
        "Connect `model`, `clip`, `vae` from Load Checkpoint (YuE2), `abc` from `SheetSage2 Audio to ABC` "
        "or `YuE2 Generate ABC`, provide `style`, required `lyrics`, and optional `timbre_lib` from one or more "
        "chained `YuE2 Add Timbre` nodes (0 = pure style, 1 = single reference, 2+ = automatic best tempo match)."
    )

    def generate_cover(
        self,
        model,
        clip,
        vae,
        abc: str,
        style: str,
        lyrics: str,
        seed: int = 42,
        steps: int = 32,
        max_retries: int = 3,
        trim_seam: bool = True,
        transpose_semitones: int = 0,
        cfg_scale: float = 1.8,
        max_duration: float = 360.0,
        timbre_lib: list | None = None,
    ):
        import comfy.model_management

        checkpoints_dir = get_checkpoints_dir()

        # 1. Validate required ABC score and required lyrics
        clean_target_abc = sanitize_target_abc(abc)
        shift = int(transpose_semitones or 0)
        if shift != 0:
            clean_target_abc = transpose_abc(clean_target_abc, shift)
            logger.info("Transposed target ABC score by %+d semitones.", shift)
        working_lyrics = (lyrics or "").strip()
        if not working_lyrics:
            raise ValueError(
                "Empty `lyrics` input. Provide target song lyrics or connect `YuE2 Audio to Lyrics` to `lyrics`."
            )

        target_score = parse_abc(clean_target_abc)
        has_chords = len(target_score.voices["Vocal"].chords) > 0
        cot_mode = "full" if has_chords else "melody"
        target_seconds = float(target_score.voices["Vocal"].time) * 60.0 / target_score.bpm

        entries = list(timbre_lib) if timbre_lib else []

        # === ZERO-TIMBRE PURE-STYLE MODE ===
        if not entries:
            final_abc, target_lyrics, detected_lang = build_target_only_lyrics_and_ties(
                target_abc=clean_target_abc,
                user_lyrics=working_lyrics,
            )
            final_style = format_style(style, detected_lang, bpm=target_score.bpm)

            conditioning, total_seconds, receipt = generate_style_only_conditioning(
                clip=clip,
                style=final_style,
                target_lyrics=target_lyrics,
                target_abc=final_abc,
                cot_mode=cot_mode,
                target_seconds=target_seconds,
                seed=seed,
                cfg_scale=float(cfg_scale),
                max_duration=float(max_duration),
            )
            full_audio = synthesize_audio_from_conditioning(
                model=model,
                vae=vae,
                conditioning=conditioning,
                total_seconds=total_seconds,
                seed=receipt["chosen_seed"],
                steps=steps,
                cfg=1.0,
                sampler_name="dpm_2",
                scheduler="sgm_uniform",
                checkpoints_dir=checkpoints_dir,
                apply_v9_nar_lora=False,
            )
            out_dur = full_audio["waveform"].shape[-1] / full_audio["sample_rate"]
            logger.info(
                "YuE2VoiceCover (pure-style mode, no timbre) finished: seed=%d, cover=%.2fs",
                receipt["chosen_seed"],
                out_dur,
            )
            return (full_audio, "none (pure-style mode)")

        # === VOICE-PRESERVING COVER MODE (1 OR MORE TIMBRE CLIPS) ===
        # 2. Analyze each entry in `timbre_lib` (cached by SHA-256) and select best match when 2+
        analyzed_refs = []
        for idx, entry in enumerate(entries):
            info = analyze_timbre_reference(
                timbre=entry["audio"],
                ref_abc=entry["abc"],
                timbre_lyrics=entry["lyrics"],
                checkpoints_dir=checkpoints_dir,
            )
            info["name"] = entry.get("name") or f"timbre_{idx + 1}"
            analyzed_refs.append(info)

        ref_info, sel_report = select_best_reference(
            candidates=analyzed_refs,
            target_bpm=target_score.bpm,
            target_drums=None,
        )
        chosen_name = ref_info["name"]
        chosen_idx = int(sel_report.get("selected_index", 0)) + 1

        # 3. Unify tempo, compose [reference_bars][target_bars] ABC aligned to 25 Hz codec frame, and stretch/align audio
        comp_plan = build_reference_composite_plan(
            ref_info=ref_info,
            target_abc=clean_target_abc,
            melody_only=(not has_chords),
        )

        # 4. Section-aligned composite lyrics & Chinese held-note ties
        final_composite_abc, composite_lyrics, detected_lang = build_composite_lyrics_and_ties(
            composite_abc=comp_plan["composite_abc"],
            target_abc=clean_target_abc,
            boundary_quarters=comp_plan["boundary_quarters"],
            ref_lyrics=ref_info["lyrics"],
            user_lyrics=working_lyrics,
        )
        final_style = format_style(style, detected_lang, bpm=target_score.bpm)

        # 5. Encode aligned reference audio into raw int32 YuE2 semantic prefix tokens (cached by aligned audio hash)
        aligned_hash = hashlib.sha256(comp_plan["aligned_audio_48k"].tobytes()).hexdigest()[:20]
        prefix_cache = (
            Path(checkpoints_dir)
            / "yue2_cover"
            / "cache"
            / ref_info["audio_hash"]
            / f"semantic_prefix_{aligned_hash}_{comp_plan['reference_frames']}.npy"
        )
        if prefix_cache.exists():
            semantic_prefix = np.load(prefix_cache, allow_pickle=False)
            validate_codes(semantic_prefix, comp_plan["reference_frames"])
        else:
            mert_path = ensure_model("mert_v2", checkpoints_dir)
            head_path = ensure_model("tokenizer_head_v9", checkpoints_dir)
            enc_device = comfy.model_management.get_torch_device()
            semantic_prefix = encode_audio_to_semantic_tokens(
                audio_48k=comp_plan["aligned_audio_48k"],
                sample_rate=48000,
                expected_frames=comp_plan["reference_frames"],
                mert_safetensors=mert_path,
                head_safetensors=head_path,
                device=enc_device,
            )
            prefix_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(prefix_cache, semantic_prefix, allow_pickle=False)

        # 6. Forced-Prefix AR semantic generation (with automatic early-stop detection & fresh-seed retry)
        conditioning, total_seconds, receipt = generate_voice_cover_conditioning(
            clip=clip,
            style=final_style,
            composite_lyrics=composite_lyrics,
            composite_abc=final_composite_abc,
            cot_mode=cot_mode,
            semantic_prefix_codes=semantic_prefix,
            target_seconds=comp_plan["target_seconds"],
            composite_seconds=comp_plan["composite_seconds"],
            seed=seed,
            max_retries=max_retries,
            cfg_scale=float(cfg_scale),
            max_duration=float(max_duration),
        )

        # 7. NAR flow-matching synthesis (with Joint-v9 NAR LoRA) + Audio VAE decode
        full_audio = synthesize_audio_from_conditioning(
            model=model,
            vae=vae,
            conditioning=conditioning,
            total_seconds=total_seconds,
            seed=receipt["chosen_seed"],
            steps=steps,
            cfg=1.0,
            sampler_name="dpm_2",
            scheduler="sgm_uniform",
            checkpoints_dir=checkpoints_dir,
            apply_v9_nar_lora=True,
        )

        # 8. Cut off the singer voice-prompt prefix at the exact bar boundary & trim any seam dead air
        cover_audio, trimmed_sec = cut_prefix_and_trim_seam(
            audio_dict=full_audio,
            reference_seconds=comp_plan["reference_seconds"],
            enable_trim_seam=trim_seam,
        )

        selected_timbre_str = (
            f"{chosen_name} [{chosen_idx}/{len(analyzed_refs)}] | "
            f"rate={comp_plan['rate']:.3f}x ({comp_plan['tempo_reading']}), "
            f"ref_bpm={ref_info['true_bpm']:.1f} -> target_bpm={target_score.bpm}"
        )
        out_dur = cover_audio["waveform"].shape[-1] / cover_audio["sample_rate"]
        logger.info(
            "YuE2VoiceCover finished: selected=%s, seed=%d, ref=%.2fs (%s, rate=%.3f), trimmed=%.2fs, cover=%.2fs, early_stops=%d",
            chosen_name,
            receipt["chosen_seed"],
            comp_plan["reference_seconds"],
            comp_plan["tempo_reading"],
            comp_plan["rate"],
            trimmed_sec,
            out_dur,
            len(receipt["early_stops"]),
        )
        return (cover_audio, selected_timbre_str)


class YuE2StyleBuilder:
    """Zero-LLM Chinese-to-English official YuE2 style prompt builder with interactive multi-select tag pills."""

    SEARCH_ALIASES = ["yue2 style", "style builder", "style prompt", "风格标签", "风格提示词"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "language": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "语言标签（逗号分隔，可多选；由节点可视化标签面板自动维护）。",
                    },
                ),
                "genre": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "曲风/风格标签（逗号分隔，可多选；由节点可视化标签面板自动维护）。",
                    },
                ),
                "vocal": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "人声与唱腔标签（逗号分隔，可多选；由节点可视化标签面板自动维护）。",
                    },
                ),
                "instruments": (
                    "STRING",
                    {
                        "multiline": False,
                        "default": "",
                        "tooltip": "乐器与编配标签（逗号分隔，可多选；由节点可视化标签面板自动维护）。",
                    },
                ),
                "custom_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "可选自由输入：支持中文或中英混合标签（用逗号/顿号/分号/换行分隔，无需 LLM，自动转换为 YuE2 官方英文 style 标签，如：温暖，抒情，92BPM，无吉他，自然录音棚）。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("style",)
    FUNCTION = "build_style"
    CATEGORY = "audio/yue2"
    DESCRIPTION = (
        "Build standard English YuE2 style prompts from 4 Chinese multi-select tag pickers "
        "(language, genre, vocal, instruments) and/or free-form punctuation-separated Chinese/English tags "
        "without requiring an LLM."
    )

    def build_style(
        self,
        language=None,
        genre=None,
        vocal=None,
        instruments=None,
        custom_prompt: str = "",
    ):
        style = build_yue2_style_prompt(
            language=language,
            genre=genre,
            vocal=vocal,
            instruments=instruments,
            custom_prompt=custom_prompt,
        )
        return (style,)


NODE_CLASS_MAPPINGS = {
    "YuE2VoiceCover": YuE2VoiceCover,
    "YuE2AddTimbre": YuE2AddTimbre,
    "YuE2AudioToLyrics": YuE2AudioToLyrics,
    "YuE2StyleBuilder": YuE2StyleBuilder,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YuE2VoiceCover": "YuE2 Voice Cover",
    "YuE2AddTimbre": "YuE2 Add Timbre",
    "YuE2AudioToLyrics": "YuE2 Audio to Lyrics",
    "YuE2StyleBuilder": "YuE2 Style Builder",
}
