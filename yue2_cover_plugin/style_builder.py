"""Zero-LLM Chinese-to-English official YuE2 style prompt builder.

Maps Chinese multi-select tags across 4 core musical dimensions (Language, Genre, Vocal, Instruments)
and free-form punctuation-separated Chinese/bilingual tags into clean, comma-separated official
YuE2 English style prompts without requiring any LLM.
"""

from __future__ import annotations

import re

# 1. Language tags (语言)
LANGUAGE_TAGS: dict[str, str] = {
    "中文/国语": "Mandarin",
    "粤语": "Cantonese",
    "英语": "English",
    "日语": "Japanese",
    "韩语": "Korean",
    "西班牙语": "Spanish",
    "法语": "French",
    "德语": "German",
    "俄语": "Russian",
    "葡萄牙语": "Portuguese",
    "纯音乐/无人声": "instrumental",
}

# 2. Genre & subgenre tags (风格/曲风)
GENRE_TAGS: dict[str, str] = {
    "流行": "pop",
    "华语流行": "C-pop",
    "抒情慢歌": "ballad",
    "城市流行 (City Pop)": "city pop",
    "合成器流行": "synth-pop",
    "摇滚": "rock",
    "流行摇滚": "pop rock",
    "独立摇滚": "indie rock",
    "另类摇滚": "alternative rock",
    "朋克": "punk",
    "重金属": "heavy metal",
    "民谣": "folk",
    "不插电/原声": "acoustic",
    "乡村": "country",
    "蓝草": "bluegrass",
    "爵士": "jazz",
    "爵士放克": "jazz-funk",
    "蓝调": "blues",
    "节奏布鲁斯 (R&B)": "R&B",
    "灵魂乐": "soul",
    "放克": "funk",
    "迪斯科": "nu-disco",
    "说唱/嘻哈": "hip-hop",
    "陷阱音乐 (Trap)": "trap",
    "电子舞曲 (EDM)": "EDM",
    "浩室 (House)": "house",
    "科技舞曲 (Techno)": "techno",
    "欧陆节拍 (Eurobeat)": "eurobeat",
    "氛围音乐": "ambient",
    "低保真 (Lo-fi)": "lo-fi",
    "雷鬼": "reggae",
    "古典/交响": "orchestral",
    "中国风/古风": "Chinese traditional fusion",
    "二次元/动漫": "anime pop",
}

# 3. Vocal character, gender & delivery tags (人声)
VOCAL_TAGS: dict[str, str] = {
    "独唱女声": "solo female vocal",
    "独唱男声": "solo male vocal",
    "温暖女声": "warm female vocal",
    "清亮女声": "bright female vocal",
    "柔滑女声": "smooth female vocal",
    "气声/空灵女声": "airy female vocal",
    "力量女声/爆发力": "belted female vocal",
    "烟嗓女声": "husky female vocal",
    "沙哑男声": "raspy male vocal",
    "低沉男声": "deep male vocal",
    "高亢男声": "high male vocal",
    "清澈男声": "clean male vocal",
    "男声说唱": "deep male rap vocal",
    "女声说唱": "female rap vocal",
    "富有表现力主唱": "expressive lead vocal",
    "咬字清晰": "clear diction",
    "假声/真假音": "falsetto",
    "紧密和声": "close harmonies",
    "合唱/合声": "choir",
    "男女对唱": "male and female duet",
}

# 4. Instrument tags (乐器)
INSTRUMENT_TAGS: dict[str, str] = {
    "钢琴": "piano",
    "电钢琴/罗德琴": "electric piano",
    "木吉他/原声吉他": "acoustic guitar",
    "尼龙弦吉他": "nylon-string guitar",
    "清音电吉他": "clean electric guitar",
    "失真电吉他": "distorted electric guitar",
    "闪亮吉他": "shimmering guitars",
    "贝斯": "bass",
    "律动贝斯": "groovy bass",
    "拍弦贝斯 (Slap)": "slap bass",
    "低音提琴": "upright bass",
    "架子鼓": "drums",
    "爵士刷鼓": "brushed drums",
    "克制轻鼓": "restrained drums",
    "强劲四四拍底鼓": "driving four-on-the-floor kick",
    "箱鼓 (Cajon)": "cajon",
    "合成器": "synthesizer",
    "快速合成器琶音": "fast synth arpeggios",
    "风琴": "organ",
    "弦乐": "strings",
    "小提琴": "violin",
    "大提琴": "cello",
    "萨克斯": "saxophone",
    "古筝": "guzheng",
    "二胡": "erhu",
    "笛子/箫": "Chinese flute",
    "琵琶": "pipa",
    "班卓琴": "banjo",
    "曼陀林": "mandolin",
}

# Extra Chinese synonyms, moods, tempo, production & exclusion terms for zero-LLM free-text translation
EXTRA_ZH_TO_EN: dict[str, str] = {
    # Languages
    "中文": "Mandarin",
    "国语": "Mandarin",
    "普通话": "Mandarin",
    "华语": "Mandarin",
    "广东话": "Cantonese",
    "英文": "English",
    "日文": "Japanese",
    "韩文": "Korean",
    "西语": "Spanish",
    "纯音乐": "instrumental",
    "无人声": "instrumental",
    "纯伴奏": "instrumental",
    # Genres
    "华语流行抒情": "C-pop ballad",
    "流行抒情": "pop ballad",
    "抒情": "emotional ballad",
    "慢歌": "slow ballad",
    "情歌": "romantic ballad",
    "古风": "Chinese traditional fusion",
    "国风": "Chinese traditional fusion",
    "中国风": "Chinese traditional fusion",
    "二次元": "anime pop",
    "动漫": "anime pop",
    "电音": "EDM",
    "电子": "electronic",
    "舞曲": "dance",
    "说唱": "rap",
    "嘻哈": "hip-hop",
    "硬摇滚": "hard rock",
    "轻摇滚": "soft rock",
    "金属": "metal",
    "金属摇滚": "heavy metal",
    "英伦摇滚": "Britpop",
    "交响乐": "orchestral",
    "管弦乐": "orchestral",
    "古典": "classical",
    "布鲁斯": "blues",
    "拉丁": "Latin",
    "弗拉门戈": "flamenco",
    "波萨诺瓦": "bossa nova",
    "都市流行": "city pop",
    "不插电": "acoustic",
    "原声": "acoustic",
    "清唱": "a cappella",
    # Vocals
    "女声": "female vocal",
    "女生": "female vocal",
    "女歌手": "female vocal",
    "女高音": "soprano female vocal",
    "女中音": "alto female vocal",
    "男声": "male vocal",
    "男生": "male vocal",
    "男歌手": "male vocal",
    "男高音": "tenor male vocal",
    "男中音": "baritone male vocal",
    "男低音": "deep bass male vocal",
    "甜美女声": "sweet bright female vocal",
    "温柔女声": "gentle warm female vocal",
    "御姐音": "mature deep female vocal",
    "少女音": "youthful bright female vocal",
    "童声": "child vocal",
    "烟嗓": "husky smoky vocal",
    "沙哑": "raspy vocal",
    "气声": "breathy airy vocal",
    "空灵": "ethereal airy vocal",
    "高亢": "soaring emotional vocal",
    "清澈": "clear clean vocal",
    "磁性": "warm resonant vocal",
    "深情": "emotional expressive vocal",
    "独唱": "solo vocal",
    "对唱": "duet",
    "和声": "harmonies",
    "合唱": "choir",
    "真假音": "falsetto",
    "假声": "falsetto",
    "怒音": "gritty powerful vocal",
    "说唱男声": "male rap vocal",
    "说唱女声": "female rap vocal",
    # Instruments
    "民谣吉他": "acoustic guitar",
    "木吉他": "acoustic guitar",
    "原声吉他": "acoustic guitar",
    "电吉他": "electric guitar",
    "吉他": "guitar",
    "吉他独奏": "guitar solo",
    "电钢琴": "electric piano",
    "罗德琴": "Rhodes piano",
    "轻柔钢琴": "soft piano",
    "电贝斯": "electric bass",
    "鼓": "drums",
    "鼓点": "drums",
    "重鼓点": "heavy drums",
    "轻鼓点": "restrained drums",
    "打击乐": "percussion",
    "手鼓": "hand percussion",
    "拍手": "handclaps",
    "萨克斯风": "saxophone",
    "萨克斯独奏": "saxophone solo",
    "小号": "trumpet",
    "长笛": "flute",
    "笛子": "Chinese flute",
    "竹笛": "bamboo flute",
    "箫": "xiao flute",
    "唢呐": "suona",
    "扬琴": "yangqin",
    "古琴": "guqin",
    "竖琴": "harp",
    "手风琴": "accordion",
    "口琴": "harmonica",
    "弦乐组": "lush strings",
    "弦乐四重奏": "string quartet",
    "提琴": "violin",
    "合成器垫音": "synth pads",
    "合成贝斯": "synth bass",
    # Mood & Atmosphere
    "温暖": "warm",
    "治愈": "healing",
    "伤感": "melancholic",
    "悲伤": "sad",
    "忧郁": "melancholic",
    "怀旧": "nostalgic",
    "浪漫": "romantic",
    "甜蜜": "sweet",
    "欢快": "upbeat",
    "轻快": "lighthearted, upbeat",
    "快乐": "joyful",
    "开心": "joyful",
    "阳光": "bright, uplifting",
    "励志": "inspiring, uplifting",
    "燃": "energetic, anthemic",
    "热血": "energetic, passionate",
    "激昂": "passionate, uplifting",
    "澎湃": "soaring, powerful",
    "震撼": "epic, powerful",
    "史诗": "epic, cinematic",
    "电影感": "cinematic",
    "梦幻": "dreamy",
    "迷幻": "psychedelic",
    "神秘": "mysterious",
    "暗黑": "dark",
    "深沉": "deep, brooding",
    "紧张": "tense",
    "舒缓": "soothing, mellow",
    "放松": "relaxed, chill",
    "慵懒": "laid-back, mellow",
    "夜晚": "night drive mood",
    "深夜": "late night mood",
    "氛围感": "atmospheric",
    "空间感": "spacious",
    "节日": "festive",
    # Tempo & Production
    "慢速": "slow tempo",
    "慢节奏": "slow tempo",
    "中速": "mid-tempo",
    "中节奏": "mid-tempo",
    "快速": "fast tempo",
    "快节奏": "fast tempo",
    "高能量": "high energy",
    "律动感": "groovy",
    "复古": "vintage",
    "现代": "modern",
    "精致": "polished production",
    "温暖混音": "warm mellow mix",
    "自然录音棚": "natural studio recording",
    "录音棚": "studio production",
    "现场感": "live recording",
    "现场": "live",
    "厚重": "rich, full-bodied mix",
    "清透": "crisp, airy mix",
    "简约": "minimalist arrangement",
    # Exclusions
    "无吉他": "no guitar",
    "不要吉他": "no guitar",
    "无鼓": "no drums",
    "无鼓点": "no drums",
    "不要鼓": "no drums",
    "无钢琴": "no piano",
    "无合成器": "no synthesizer",
    "无电音": "no electronic elements",
}

# Build unified lookup dictionary (exact Chinese key -> English tag), longest keys first for phrase segmentation
_UNIFIED_ZH_MAP: dict[str, str] = {}
for _src in (LANGUAGE_TAGS, GENRE_TAGS, VOCAL_TAGS, INSTRUMENT_TAGS, EXTRA_ZH_TO_EN):
    for _k, _v in _src.items():
        _UNIFIED_ZH_MAP[_k] = _v
        # Also register slash-separated sub-labels (e.g. "中文/国语" -> "中文", "国语")
        if "/" in _k:
            for _sub in _k.split("/"):
                _sub = re.sub(r"\s*\([^)]*\)", "", _sub).strip()
                if _sub and _sub not in _UNIFIED_ZH_MAP:
                    _UNIFIED_ZH_MAP[_sub] = _v
        # Also register label without parenthetical English (e.g. "城市流行 (City Pop)" -> "城市流行")
        _clean = re.sub(r"\s*\([^)]*\)", "", _k).strip()
        if _clean and _clean not in _UNIFIED_ZH_MAP:
            _UNIFIED_ZH_MAP[_clean] = _v

_SORTED_ZH_KEYS = sorted(_UNIFIED_ZH_MAP.keys(), key=len, reverse=True)
_SPLIT_RE = re.compile(r"[,，、;；|\n/]+")
_BPM_RE = re.compile(r"^(\d{2,3})\s*(?:bpm|拍|每分钟拍数)?$", re.IGNORECASE)
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _normalize_selection(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # Split comma/semicolon/newline-separated selections (preserve '/' inside label names like "中文/国语")
        return [p.strip() for p in re.split(r"[,，、;；|\n]+", value) if p.strip()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for v in value:
            out.extend(_normalize_selection(str(v)))
        return out
    return []


def translate_custom_tags(text: str) -> list[str]:
    """Translate punctuation-separated Chinese/English tags into official YuE2 English tags without an LLM."""
    if not (text or "").strip():
        return []
    out: list[str] = []
    for raw in _SPLIT_RE.split(text.strip()):
        token = raw.strip()
        if not token:
            continue
        # 1. BPM pattern (e.g. "92BPM", "92 BPM", "92拍")
        m_bpm = _BPM_RE.match(token)
        if m_bpm and any(ch in token.lower() for ch in ("bpm", "拍")):
            out.append(f"{m_bpm.group(1)} BPM")
            continue
        # 2. Pure English / ASCII tag -> keep verbatim
        if not _HAS_CJK_RE.search(token):
            out.append(token)
            continue
        # 3. Exact Chinese dictionary match
        if token in _UNIFIED_ZH_MAP:
            out.append(_UNIFIED_ZH_MAP[token])
            continue
        # 4. Greedy longest-match segmentation for compound Chinese phrases (e.g. "温暖抒情女声", "重鼓点流行摇滚")
        matched: list[str] = []
        i = 0
        n = len(token)
        while i < n:
            found = False
            for k in _SORTED_ZH_KEYS:
                if token.startswith(k, i):
                    matched.append(_UNIFIED_ZH_MAP[k])
                    i += len(k)
                    found = True
                    break
            if not found:
                # Check embedded ASCII words (e.g. "R&B", "92BPM") inside a mixed token
                m_ascii = re.match(r"[A-Za-z0-9&+\- ]+", token[i:])
                if m_ascii and m_ascii.group(0).strip():
                    piece = m_ascii.group(0).strip()
                    m_b = _BPM_RE.match(piece)
                    if m_b and "bpm" in piece.lower():
                        matched.append(f"{m_b.group(1)} BPM")
                    elif len(piece) >= 2:
                        matched.append(piece)
                    i += len(m_ascii.group(0))
                else:
                    i += 1
        if matched:
            out.extend(matched)
    return out


def build_yue2_style_prompt(
    language=None,
    genre=None,
    vocal=None,
    instruments=None,
    custom_prompt: str = "",
) -> str:
    """Build an official comma-separated YuE2 English style prompt from 4 Chinese multi-selects + custom prompt."""
    ordered_tags: list[str] = []
    for sel, table in (
        (language, LANGUAGE_TAGS),
        (genre, GENRE_TAGS),
        (vocal, VOCAL_TAGS),
        (instruments, INSTRUMENT_TAGS),
    ):
        for item in _normalize_selection(sel):
            mapped = table.get(item)
            if mapped:
                ordered_tags.append(mapped)
            else:
                ordered_tags.extend(translate_custom_tags(item))

    ordered_tags.extend(translate_custom_tags(custom_prompt))

    # Flatten comma-containing values & deduplicate case-insensitively while preserving order
    final_tags: list[str] = []
    seen: set[str] = set()
    for entry in ordered_tags:
        for part in entry.split(","):
            clean = re.sub(r"\s+", " ", part).strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                final_tags.append(clean)
    return ", ".join(final_tags)
