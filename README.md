# ComfyUI-Yue2-Cover

将 [Ornn8/yue2-cover](https://github.com/Ornn8/yue2-cover) 的 **零样本保持音色 AI 歌曲翻唱（Zero-Shot Voice-Prefix Cover）** 完整封装为原生 ComfyUI 插件，无缝结合 [ComfyUI 官方 YuE2 节点](https://docs.comfy.org/tutorials/audio/yue2/yue2) 使用。

无需训练歌手 LoRA、无需微调权重，仅需提供一段 **25–40 秒的目标歌手演唱音频**（通过 `YuE2 Add Timbre` 接入，支持串联多段智能择优），即可在**保留原曲旋律与结构**（或演唱 AI 新创作乐谱）的同时，用**目标歌手的真实嗓音**配合**全新生成的编曲伴奏**完成整首歌曲演唱。

![YuE2 Voice Cover 原曲扒谱翻唱完整工作流](docs/workflow_sheetsage.png)

---

## 目录

1. [与传统换声翻唱及官方 YuE2 翻唱的区别](#1-与传统换声翻唱及官方-yue2-翻唱的区别)
2. [工作原理](#2-工作原理)
3. [安装说明](#3-安装说明)
4. [模型清单与目录结构（默认自动下载至 `checkpoints`）](#4-模型清单作用与手动下载命令默认自动下载至-checkpoints)
5. [节点参数全解（4 个解耦节点）](#5-节点参数全解)
6. [核心知识点与常见问题详解（必读）](#6-核心知识点与常见问题详解必读)
   - [6.1 模型如何加载？为什么需要前置 `CheckpointLoaderSimple`？](#61-模型如何加载为什么需要前置-checkpointloadersimple)
   - [6.2 `style` 是填原曲的风格，还是填改编后的风格？](#62-style-是填原曲的风格还是填改编后的风格)
   - [6.3 目标歌词 `lyrics` 和参考音色歌词分别填什么？有什么区别？](#63-目标歌词-lyrics-和参考音色歌词分别填什么有什么区别)
   - [6.4 音色参考音频怎么挑选？需要人声分离（干声）吗？](#64-音色参考音频怎么挑选需要人声分离干声吗)
   - [6.5 上游官方节点的 `mode`（`full` vs `melody`）怎么选？](#65-上游官方节点的-modefull-vs-melody怎么选)
   - [6.6 跨性别翻唱音色不稳定（如女声唱男声低音歌变成男声）怎么办？](#66-跨性别翻唱音色不稳定如女声唱男声低音歌变成男声怎么办)
7. [典型工作流搭配指南（含 ComfyUI 截图）](#7-典型工作流搭配指南)
8. [缓存机制与环境变量](#8-缓存机制与环境变量)
9. [致谢与许可协议](#9-致谢与许可协议)

---

## 1. 与传统换声翻唱及官方 YuE2 翻唱的区别

| 方案 | 人声音色来源 | 伴奏来源 | 是否需要分轨（UVR5/Demucs） | 能否改曲风编配 / 改歌词 |
| :--- | :--- | :--- | :--- | :--- |
| **RVC / So-VITS-SVC / SoulX-SVC** | 需训练目标歌手声学模型替换干声 | 沿用原曲分离出的旧伴奏 | 需要（易有分轨电音或和声残留） | 不能改伴奏风格，也不能改歌词 |
| **ComfyUI 官方 YuE2 Music Cover** | 仅靠 `style` 文本随机盲盒生成嗓音 | 按 `style` 全新生成伴奏 | 不需要 | 能改曲风与歌词，但**无法指定特定歌手音色** |
| **ComfyUI-Yue2-Cover（本插件）** | **零样本参考音频 (`timbre`) 锁定歌手音色** | **按 `style` 全新生成伴奏** | **不需要（无分轨残留）** | **既保留目标歌手音色，又能自由改曲风、改配器、改歌词** |

---

## 2. 工作原理

```text
[上游官方节点 SheetSage2AudioToABC 或 YuE2GenerateABC]
                        │
                        ▼  目标歌曲乐谱 abc (双声部旋律/和弦/BPM/段落) + 可选 transpose_semitones 移调
                        │
[YuE2 Style Builder] ───┴──► 可视化多选中文标签 (语言/风格/人声/乐器 + 自由中文词) → 标准英文 style
                        │
[YuE2 Add Timbre × 1~N] ──► (音频 + 外部 SheetSage2 ABC + 对应歌词，无内置重复扒谱)
                        ──► 多段参考智能择优：原速 / 半速 / 倍速匹配 + <=1.18x 无变调拉伸与首音采样级对齐
                        ──► MERT-v2-FullSong (L20) + Joint-v9 Head 编码为 25Hz 语义前缀 Token
                        │
                        ▼
        合成统一 BPM 乐谱: [参考片段小节 + 25Hz帧边界对齐休止] + [目标歌曲全部小节]
        合成段落对齐歌词: [Verse: 参考片段歌词] + [目标歌曲各段落歌词 (器乐段自动留空 + 中文拖腔连音线)]
                        │
                        ▼
        YuE2 AR 语义生成: 将歌手语义 Token 作为强制历史前缀 (Forced History) 注入 KV Cache，
                         模型顺着该歌手的嗓音与唱腔把后续目标乐谱与目标歌词完整唱完
                         （若发生早停，自动更换派生随机种子在显存内重试）
                        │
                        ▼
        YuE2 NAR 声学解码: 自动挂载 ComfyUI 原生格式 nar_lora_joint_v9_comfyui (32步 dpm_2 = 64 NFE)
                         + AudioOobleckVAE 解码 48kHz 立体声波形
                        │
                        ▼
        后处理精确裁剪:   在 25Hz 帧边界精确切掉开头的参考音频段 + 自动裁剪接缝静音 (trim_seam)
                        ──► 输出最终合成翻唱歌曲 (AUDIO)
```

---

## 3. 安装说明

### 前置要求
- **ComfyUI** `>= v0.36.0`（推荐最新版，已原生内置 YuE2 与 SheetSage2 支持）
- **Python** `>= 3.10`（推荐 3.12）与支持 CUDA 的 **PyTorch**（推荐显存 `>= 12 GB`，峰值显存约 `8.5 GB`；同时兼容 `--cpu` 模式）
- 系统环境变量中可调用 **`ffmpeg`**（用于高保真无变调 `atempo` 时间拉伸与采样级对齐；若未安装会自动回退至 `librosa`）

### 安装步骤

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/ahkimkoo/ComfyUI-Yue2-Cover.git ComfyUI-Yue2-Cover
pip install -r ComfyUI-Yue2-Cover/requirements.txt
```

重启 ComfyUI 后，在节点菜单 `audio/yue2` 分类下（或双击画布搜索 `YuE2`）即可找到全部 4 个节点：**`YuE2 Voice Cover`**、**`YuE2 Add Timbre`**、**`YuE2 Audio to Lyrics`** 与 **`YuE2 Style Builder`**。

---

## 4. 模型清单、作用与手动下载命令（默认自动下载至 `checkpoints`）

本插件默认将所有所需模型保存在 **`ComfyUI/models/checkpoints`** 下。**首次运行节点时，若检测到本地缺失任一权重，插件会自动断点续传下载并校验 SHA-256**；如果网络受限或希望提前离线部署，可参考下表与命令手动下载。

### 4.1 所需模型与作用一览

| 模型文件 | 体积 | 存放路径（相对 `ComfyUI/models/`） | 核心作用 |
| :--- | :---: | :--- | :--- |
| **`yue2_3b_int8_convrot.safetensors`**（默认推荐） | `3.96 GB` | `checkpoints/yue2_3b_int8_convrot.safetensors` | **YuE2 3B 主模型（INT8-ConvRot 量化版，内含 AR + NAR + AudioOobleckVAE）**：核心歌声与伴奏合成引擎，显存占用低（~8.5 GB），兼顾速度与音质。 |
| **`yue2_3b_bf16.safetensors`**（可选高精度） | `7.10 GB` | `checkpoints/yue2_3b_bf16.safetensors` | **YuE2 3B 主模型（BF16 全精度版）**：与上方 INT8 版二选一；显存充裕（`>=16 GB`）时可在上游 `CheckpointLoaderSimple` 中切换使用。 |
| **`sheetsage2_bf16.safetensors`** | `1.39 GB` | `checkpoints/sheetsage2_bf16.safetensors`（同时建议软链至 `audio_encoders/`） | **SheetSage2 音频扒谱模型**：将**参考歌手音频**（以及官方 `SheetSage2 Audio to ABC` 节点中的**原曲**）转写为精确的双声部 ABC 乐谱、节拍 BPM、和弦与段落结构。 |
| **`mert_v2_fullsong.safetensors`** | `2.53 GB` | `checkpoints/yue2_cover/mert_v2_fullsong.safetensors` | **MERT-v2-FullSong 音乐声学表征骨干**：提取参考歌手音频的第 20 层（L20）25 Hz 深度声学特征，用于捕捉歌手音色、共振峰、咬字与唱腔。 |
| **`tokenizer_head_joint_v9.safetensors`** | `171 MB` | `checkpoints/yue2_cover/tokenizer_head_joint_v9.safetensors` | **Joint-v9 真实音频语义编码头**：将 MERT-v2 L20 特征映射为 YuE2 原生 32,768 词表语义 Token，作为强制历史前缀（Forced Prefix）注入 AR 模型。 |
| **`nar_lora_joint_v9_comfyui.safetensors`** | `108 MB` | `checkpoints/yue2_cover/nar_lora_joint_v9_comfyui.safetensors` | **Joint-v9 配套 NAR 解码器 LoRA（ComfyUI 原生格式）**：与 `tokenizer_head_joint_v9` 成对训练，大幅提升真实歌手音色在流匹配 NAR 声学解码阶段的保真度与清晰度。 |
| **`whisper-small/`**（标准 HuggingFace Safetensors 目录，可选其他版本） | `967 MB` | `whisper/whisper-small/` | **Whisper 语音识别模型（HuggingFace `transformers` 标准格式，与 ComfyUI 其他 Whisper 节点完全共用）**：专用于独立识词节点 **`YuE2 Audio to Lyrics`**。默认使用 `whisper-small`，也可在节点下拉框中自由选择 `ComfyUI/models/whisper/` 下的 `whisper-medium`、`whisper-large-v3-turbo`、`whisper-base`、`whisper-tiny` 等任意版本。 |

### 4.2 目录结构

```text
📂 ComfyUI/
└── 📂 models/
    ├── 📂 checkpoints/
    │   ├── yue2_3b_int8_convrot.safetensors             # [3.96 GB] YuE2 3B 主模型 (默认)
    │   ├── sheetsage2_bf16.safetensors                  # [1.39 GB] SheetSage2 扒谱模型
    │   └── 📂 yue2_cover/                               # 本插件配套子权重与缓存目录（不干扰官方下拉列表）
    │       ├── mert_v2_fullsong.safetensors             # [2.53 GB] MERT-v2-FullSong
    │       ├── tokenizer_head_joint_v9.safetensors      # [171 MB]  Joint-v9 语义编码头
    │       ├── nar_lora_joint_v9_comfyui.safetensors    # [108 MB]  Joint-v9 NAR LoRA
    │       └── 📂 cache/                                # 歌手参考音频扒谱、歌词与语义前缀持久化缓存
    ├── 📂 whisper/
    │   └── 📂 whisper-small/                            # [967 MB] 标准 HF Whisper 目录（默认，与其他 ComfyUI 节点共享）
    └── 📂 audio_encoders/
        └── sheetsage2_bf16.safetensors                  # 软链接指向 checkpoints/sheetsage2_bf16.safetensors
```

### 4.3 手动下载命令（支持断点续传）

> 国内网络环境可将命令中的 `https://huggingface.co` 替换为镜像站 `https://hf-mirror.com`（或先执行 `export HF_ENDPOINT=https://hf-mirror.com`）。

```bash
# 设置你的 ComfyUI 根目录
export COMFY_DIR=/path/to/ComfyUI
export CKPT_DIR="$COMFY_DIR/models/checkpoints"
export COVER_DIR="$CKPT_DIR/yue2_cover"
mkdir -p "$CKPT_DIR" "$COVER_DIR" "$COMFY_DIR/models/audio_encoders"

# 1. YuE2 3B 主模型 (INT8-ConvRot 推荐版，3.96 GB)
curl -L -C - -o "$CKPT_DIR/yue2_3b_int8_convrot.safetensors" \
  "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_int8_convrot.safetensors"

# （可选）如需 BF16 全精度版 (7.10 GB)，取消下一行注释：
# curl -L -C - -o "$CKPT_DIR/yue2_3b_bf16.safetensors" \
#   "https://huggingface.co/Comfy-Org/YuE2/resolve/main/checkpoints/yue2_3b_bf16.safetensors"

# 2. SheetSage2 BF16 音频扒谱模型 (1.39 GB) + 软链至 audio_encoders 供官方节点共用
curl -L -C - -o "$CKPT_DIR/sheetsage2_bf16.safetensors" \
  "https://huggingface.co/Comfy-Org/YuE2/resolve/main/audio_encoders/sheetsage2_bf16.safetensors"
ln -sf "$CKPT_DIR/sheetsage2_bf16.safetensors" "$COMFY_DIR/models/audio_encoders/sheetsage2_bf16.safetensors"

# 3. MERT-v2-FullSong 音频特征编码骨干 (2.53 GB)
curl -L -C - -o "$COVER_DIR/mert_v2_fullsong.safetensors" \
  "https://huggingface.co/m-a-p/MERT-v2-FullSong/resolve/d8ba1c745e733b3908ce6ad16ebeb17ac7600a42/model.safetensors"

# 4. Joint-v9 真实音频语义编码头 (171 MB)
curl -L -C - -o "$COVER_DIR/tokenizer_head_joint_v9.safetensors" \
  "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/tokenizer_head_joint_v9.safetensors"

# 5. Joint-v9 配套 NAR 解码器 LoRA (108 MB, ComfyUI 原生格式)
curl -L -C - -o "$COVER_DIR/nar_lora_joint_v9_comfyui.safetensors" \
  "https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4/resolve/e2e63d859f3af879baf1b4d4e9f22d1eeda6fde5/nar_lora_joint_v9_comfyui.safetensors"

# 6. Whisper small 标准 HuggingFace 目录 (967 MB，存放于 ComfyUI/models/whisper/ 与其他节点共享)
mkdir -p "$COMFY_DIR/models/whisper/whisper-small"
huggingface-cli download openai/whisper-small \
  --local-dir "$COMFY_DIR/models/whisper/whisper-small" \
  --include "*.json" "*.txt" "*.safetensors"
```

> **提示**：如果你此前已按 ComfyUI 官方教程将 `sheetsage2_bf16.safetensors` 放在 `models/audio_encoders/` 下，插件也会自动识别并直接复用，不会重复下载。

---

## 5. 节点参数全解

插件提供四个职责清晰、完全解耦的节点：
- **`YuE2 Voice Cover`**：纯翻唱/合成主节点（支持 0 / 1 / N 段参考音色，不做歌词识别，不加载 Whisper）。
- **`YuE2 Add Timbre`**：链式参考音色库构建节点（将每段参考音频与它自己的歌词打包成 `YUE2_TIMBRE_LIB`，可无限串联，对应 `Ornn8/yue2-cover/tools/add_reference.py`）。
- **`YuE2 Audio to Lyrics`**：独立歌词识别与网易云查词节点（输入音频 → 输出 LRC/纯文本歌词，可分别接给主节点 `lyrics` 或 `YuE2 Add Timbre` 的 `lyrics`）。
- **`YuE2 Style Builder`**：可视化多选中文风格标签面板（零 LLM，直接点选语言/曲风/人声/乐器多标签 + 自由中文词，自动输出 YuE2 官方标准英文 `style`）。

---

### 5.1 主节点：`YuE2 Voice Cover`

#### 三种音色工作模式（根据 `timbre_lib` 中的参考数量自动切换）

| `timbre_lib` 中的参考数 | 自动触发的模式 | 行为说明 |
| :---: | :--- | :--- |
| **0 段**（不连 `timbre_lib`） | **纯 `style` 自由唱腔模式** | 不使用参考人声克隆、不挂载 v9 NAR LoRA；完全根据 `abc` 乐谱、`lyrics` 歌词与 `style` 风格描述生成歌曲，`selected_timbre` 输出 `none (pure-style mode)`。 |
| **1 段**（连 1 个 `YuE2 Add Timbre`） | **单参考音色翻唱模式** | 提取该音频的 MERT-v2 L20 + Joint-v9 语义前缀，零样本保持该歌手音色完成翻唱。 |
| **2–N 段**（串联多个 `YuE2 Add Timbre`） | **多参考库智能择优模式** | 自动分析库中每段参考音频的真实 BPM，按 `Ornn8/yue2-cover` 规则自动挑选与目标歌曲节拍拉伸率最小（$\le 1.18\times$）的一段，并在 `selected_timbre` 输出选中项详情。 |

#### 必选输入（Required）

| 参数名 | 类型 | 默认值 | 取值说明与作用 |
| :--- | :--- | :--- | :--- |
| **`model`** | `MODEL` | *(连线输入)* | 接入官方 `Load Checkpoint`（YuE2 3B 权重，如 `yue2_3b_int8_convrot.safetensors` 或 `yue2_3b_bf16.safetensors`）的 `MODEL` 输出。 |
| **`clip`** | `CLIP` | *(连线输入)* | 接入官方 `Load Checkpoint`（YuE2）的 `CLIP` 输出。 |
| **`vae`** | `VAE` | *(连线输入)* | 接入官方 `Load Checkpoint`（YuE2）的 `VAE` 输出。 |
| **`abc`** | `STRING` | `""` | **必填：目标歌曲的 ABC 乐谱**。连接官方 `SheetSage2 Audio to ABC`（原曲扒谱翻唱）或 `YuE2 Generate ABC`（AI 作曲）的输出，也可手动粘贴双声部或单声部 ABC 乐谱。 |
| **`style`** | `STRING` | `Mandarin female vocal, emotional C-pop ballad, ...` | **目标编曲、曲风与人声风格标签**（英文逗号分隔效果最佳）。决定最终伴奏乐器、情绪与制作质感；未接 `timbre_lib` 时同时决定歌手音色。 |
| **`lyrics`** | `STRING` | `""` | **必填：最终要唱出来的目标歌曲歌词**（不可留空）。支持 `[Verse]`/`[Chorus]` 分段标签、LRC `[mm:ss.xx]` 时间轴歌词或普通逐行纯文本；可直接连接上游 **`YuE2 Audio to Lyrics`** 节点的输出。 |

#### 可选参数与端口（Optional）

| 参数名 | 类型 | 默认值 | 取值范围 / 选项 | 详细作用与推荐设置 |
| :--- | :--- | :---: | :--- | :--- |
| **`seed`** | `INT` | `42` | `0` ~ `2^64 - 1` | 随机种子。控制 AR 语义采样与 NAR 声学解码。 |
| **`steps`** | `INT` | `32` | `4` ~ `128`（推荐 `24`–`48`） | NAR 流匹配去噪步数（二阶 `dpm_2` + `sgm_uniform`，`32` 步等效 `64` 次 ODE 评估）。 |
| **`max_retries`** | `INT` | `3` | `1` ~ `6`（推荐 `3`） | 早停自动重试次数。若 YuE2 在参考前缀后提前结束，自动换派生种子重试。 |
| **`trim_seam`** | `BOOLEAN` | `True` | `True` / `False` | 切除前导参考音频后，自动检测并切除开头 15 秒内可能残留的静音间隙（`<-60 dB` 且持续 `>=0.4s`）并做 30ms 平滑淡入。 |
| **`transpose_semitones`** | `INT` | `0` | `-12` ~ `+12`（步长 `1`） | **手动全谱移调（半音数）**。默认 `0`（不改动原谱，与 `Ornn8/yue2-cover` 一致）。**跨性别翻唱稳定音色的关键参数**：女声翻唱男声低音歌曲（如《蓝莲花》）建议设为 **`+3` ~ `+5`**，可彻底避免 YuE2 在低音区切回男声，同时保持参考女声的自然中音质感；男声翻唱女声高音歌曲建议设为 **`-3` ~ `-5`**。 |
| **`cfg_scale`** | `FLOAT` | `1.8` | `1.0` ~ `3.0`（步长 `0.05`） | **AR 风格与歌词引导强度（CFG）**。默认 **`1.8`**（强烈推荐 `1.5 ~ 2.2`），可在保留参考歌手音色的同时**精准唱出你的目标 `lyrics` 并强力遵守 `style` 提示词**（尤其是 `YuE2 Add Timbre` 的 `lyrics` 留空时）；仅在追求极限速度且不改词/不改风格时才降回 `1.0`。 |
| **`max_duration`** | `FLOAT` | `360.0` | `0.0` ~ `900.0`（步长 `1.0`） | **最大输出歌曲时长（秒，与官方 `YuE2GenerateMusic` 对齐）**。`0` 表示不限制（按完整乐谱生成）；测试长歌时可设为 **`30` ~ `60`** 快速试听前 30–60 秒音色与风格效果，大幅缩短调试时间。 |
| **`timbre_lib`** | `YUE2_TIMBRE_LIB` | *(未连接)* | 参考音色库 | 可选：接入一个或多个串联的 **`YuE2 Add Timbre`** 输出。不连接时自动进入纯 `style` 模式。 |

#### 输出（Outputs）

| 输出名 | 类型 | 说明 |
| :--- | :--- | :--- |
| **`audio`** | `AUDIO` | 合成后的完整歌曲（`48000 Hz` 双声道立体声）。 |
| **`selected_timbre`** | `STRING` | 显示本次实际选中的参考音色名称、索引及节拍匹配详情（如 `ballad [1/2] \| rate=1.033x (direct), ref_bpm=86.9 -> target_bpm=90`；0 参考时为 `none (pure-style mode)`）。 |

---

### 5.2 参考音色库构建节点：`YuE2 Add Timbre`

| 参数名 | 必填/可选 | 类型 | 默认值 | 详细作用与推荐设置 |
| :--- | :---: | :--- | :---: | :--- |
| **`audio`** | 必填 | `AUDIO` | *(连线输入)* | 目标歌手音色参考音频（推荐 25–40s 完整乐句人声，原样编码不做裁剪，与 `Ornn8/yue2-cover` 一致）。 |
| **`abc`** | 必填 | `STRING` | `""` | 该段参考音频的 ABC 乐谱：直接接入上游官方 **`SheetSage2 Audio to ABC`** 的输出即可（插件不再内置重复的 SheetSage2 扒谱）。 |
| **`lyrics`** | 可选 | `STRING` | `""` | 该段参考音频中歌手所唱的歌词（**推荐留空**或仅在有准确参考词时填写；留空时参考段自动标为 `[Intro]` 不写入参考歌词，可彻底杜绝模型把参考歌词当成目标歌词唱出来，配合 `cfg_scale=1.5` 效果最佳）。 |
| **`name`** | 可选 | `STRING` | `""` | 为该段参考音色起一个易读的名称（如 `慢歌抒情`、`摇滚快歌`），留空自动编号 `timbre_1`、`timbre_2`…。 |
| **`timbre_lib`** | 可选 | `YUE2_TIMBRE_LIB` | *(未连接)* | 接入上一个 `YuE2 Add Timbre` 的输出，即可无限串联多段参考音色。 |

- **输出**：`timbre_lib`（`YUE2_TIMBRE_LIB`）——接入下一个 `YuE2 Add Timbre` 或直接接入主节点 `YuE2 Voice Cover`。

---

### 5.3 独立识词节点：`YuE2 Audio to Lyrics`

| 参数名 | 必填/可选 | 类型 | 默认值 | 详细作用与推荐设置 |
| :--- | :---: | :--- | :---: | :--- |
| **`audio`** | 必填 | `AUDIO` | *(连线输入)* | 待识别歌词的音频（推荐接入前置人声分离后的纯人声，或直接接入原曲/参考音频；节点不对音频做任何滤波处理，原样送入 Whisper）。 |
| **`whisper_model`** | 可选 | `COMBO` | `whisper-small` | 自动扫描 `ComfyUI/models/whisper/` 下所有本地 HuggingFace Whisper 目录，默认 `whisper-small`；也可切换 `whisper-medium`、`whisper-large-v3-turbo`、`whisper-base`、`whisper-tiny` 等。 |
| **`asr_language`** | 可选 | `COMBO` | `auto` | 识别语种：`auto`、`zh`、`en`、`ja`、`ko`、`yue`。`auto` 对音频多窗口概率加权检测，遇到重伴奏也可直接手动指定语种。 |
| **`lyrics_lookup`** | 可选 | `BOOLEAN` | `True` | **网易云在线歌词查询与纠错开关**。开启后自动检索标准带时间轴 LRC（整首或片段匹配）并纠正 Whisper 错别字；离线或原创词自动无损回退。 |

- **输出**：`lyrics`（`STRING`）——可直接接入 `YuE2VoiceCover` 的 `lyrics`（原曲歌词）或 `YuE2 Add Timbre` 的 `lyrics`（参考歌手歌词），也可先接入文本节点查看/手动微调后再传给主节点。

---

### 5.4 风格提示词构建节点：`YuE2 Style Builder`

无需任何 LLM，节点内置前端可视化多选标签面板（`web/yue2_style_builder.js`），将 **语言 / 风格 / 人声 / 乐器** 4 组中文标签全部直接展开展示在节点上，**每组均可任意点选多个标签**（支持再次点击取消、实时计数与一键清空），并配合下方自由中文/中英混合输入，自动按 YuE2 官方推荐顺序（`语言 → 曲风 → 人声 → 乐器 → 情绪/BPM/制作质感`）转换为标准英文逗号分隔 `style` 提示词：

| 面板分组 / 参数 | 交互方式 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| **`语言 Language` (`language`)** | 可视化多选标签按钮 | *(未选)* | `中文/国语`（`Mandarin`）、`粤语`（`Cantonese`）、`英语`、`日语`、`韩语`、`纯音乐/无人声` 等。 |
| **`风格 Genre` (`genre`)** | 可视化多选标签按钮 | *(未选)* | `流行`、`华语流行`、`抒情慢歌`、`城市流行 (City Pop)`、`摇滚`、`民谣`、`爵士`、`R&B`、`放克`、`说唱/嘻哈`、`中国风/古风` 等 34 种官方常用曲风。 |
| **`人声 Vocal` (`vocal`)** | 可视化多选标签按钮 | *(未选)* | `独唱女声`、`独唱男声`、`温暖女声`、`烟嗓女声`、`沙哑男声`、`气声/空灵女声`、`咬字清晰`、`紧密和声` 等 20 种唱腔。 |
| **`乐器 Instruments` (`instruments`)** | 可视化多选标签按钮 | *(未选)* | `钢琴`、`木吉他/原声吉他`、`失真电吉他`、`拍弦贝斯 (Slap)`、`爵士刷鼓`、`弦乐`、`萨克斯`、`古筝`、`二胡` 等 29 种乐器（可同时多选组合）。 |
| **`custom_prompt`** | `STRING` 自由输入 | `""` | 可选自由输入：支持标点（`、` `，` `,` `；` 换行）分隔的中文或中英混合标签（如 `温暖抒情女声，92BPM，无吉他，自然录音棚`），内置零 LLM 词典与复合词切分自动转标准英文标签并去重。 |

- **输出**：`style`（`STRING`）——直接连入 `YuE2 Voice Cover` 或官方 `YuE2 Generate ABC` 的 `style` 输入。

---

## 6. 核心知识点与常见问题详解（必读）

### 6.1 模型如何加载？为什么需要前置 `CheckpointLoaderSimple`？

本节点不再内置 `ckpt_name` 下拉框，统一要求从上游官方 **`CheckpointLoaderSimple`** 连入 `model`、`clip`、`vae`：
- 与画布上的 `YuE2 Generate ABC` 等官方节点天然共享同一份 YuE2 显存实例，不会重复加载模型；
- 你也可以自由替换任意自定义 VAE（如 `YuE2-Vae-merge-0.666`）或量化权重（`yue2_3b_int8_convrot.safetensors` / `yue2_3b_bf16.safetensors`）；
- 同理，`audio_encoder` 端口若接入画布上的 `sheetsage2_bf16.safetensors` 加载器，也会直接复用同一实例。

---

### 6.2 `style` 是填原曲的风格，还是填改编后的风格？

**填“改编后（你希望最终生成）的目标编曲与曲风描述”！**

理解 YuE2 音色翻唱中三个输入的分工非常关键：
- **`abc`（乐谱）** 锁定了歌曲的 **人声主旋律、节拍速度（BPM）、调性与段落结构**；
- **`timbre`（音色音频）** 锁定了演唱者的 **嗓音特质、咬字习惯与真声质感**；
- **`style`（风格文本）** 决定的是模型为这次演唱 **全新生成的伴奏配器、曲风流派与录音氛围**。

因此：
- **想做风格改编翻唱**（例如原曲是摇滚，想改成木吉他民谣版）：直接在 `style` 中填写改编后的目标风格，例如：
  ```text
  Mandarin female vocal, intimate acoustic folk ballad, fingerstyle acoustic guitar, warm cello, soft piano, natural studio recording
  ```
- **想保持接近原曲的伴奏听感**：在 `style` 中描述与原曲一致的曲风、情绪和主要乐器即可，例如：
  ```text
  Mandarin female vocal, emotional C-pop ballad, 76 BPM, grand piano, lush strings, electric bass, live drums, warm studio production
  ```
- **写法建议**：
  - YuE2 对 **英文逗号分隔的音乐标签** 理解最准确（包含语种如 `Mandarin` / `English` / `Japanese`、流派、配器、氛围）。
  - 不要把音乐指示写进 `lyrics` 里，所有乐器与曲风描述都应放在 `style` 中。
  - 若将 `style` 留空，插件会根据识别到的歌词语种与 `abc` 乐谱速度自动生成一套通用流行抒情标签兜底。

---

### 6.3 目标歌词 `lyrics` 和参考音色歌词分别填什么？有什么区别？

这两者对应的音频对象完全不同，切勿混淆：

| 参数位置 | 对应哪段旋律 | 填什么内容 | 如何获取 |
| :--- | :--- | :--- | :--- |
| **`YuE2 Voice Cover` 的 `lyrics`** | **目标歌曲 (`abc`)** | **你希望最终翻唱歌曲唱出来的完整歌词** | 原曲翻唱可直接连入 **`YuE2 Audio to Lyrics`**（接入原曲或分离后的原曲纯人声）；改词翻唱直接填新词 |
| **`YuE2 Add Timbre` 的 `lyrics`** | **音色参考音频 (`audio`)** | **那段 25–40 秒音色参考音频里歌手原本唱的那几句词** | 可直接连入另一个 **`YuE2 Audio to Lyrics`** 节点自动识别并支持网易云查词，也可手动粘贴纯文本（会自动剥离 LRC 时间戳） |

#### 深入理解两者的关系与原理
零样本保持音色的底层机制，是在推理时将 **`[音色参考片段 + 目标歌曲]`** 拼接成一个连续序列：先把音色参考音频的真实语义 Token 作为开头“强制历史”喂给模型，让模型误以为“开头第一段是我用这个嗓音唱的”，从而顺着同一个嗓音把后面的目标歌曲唱完，最后插件再在精确帧边界把前面的参考片段切掉。

- **为什么需要知道参考片段唱了什么词？**
  把参考片段的歌词放在内部拼接歌词的第一块，能让 YuE2 的歌词游标（Lyric Cursor）准确知道：“前导音频结束的那一刻，参考词刚好唱完；从下一拍目标歌曲的第一小节起，应该准时开口唱 `lyrics` 的第一句”，避免串词或漏句。
- **为什么将识词拆分为独立节点 `YuE2 Audio to Lyrics`？**
  方便你在前置接入自己喜欢的人声分离节点（如 Demucs/UVR5 纯人声）提高识词准确率，`YuE2 Audio to Lyrics` 不对音频做任何额外滤波处理；同时你可以把识别出的歌词连到预览节点检查微调，再传给 `YuE2 Voice Cover` 或 `YuE2 Add Timbre`。

#### `lyrics`（目标歌词）支持的三种填写格式
1. **官方 YuE2 分段标签格式（推荐）**：
   ```text
   [Verse]
   后来我总算学会了如何去爱
   可惜你早已远去消失在人海

   [Chorus]
   后来终于在眼泪中明白
   有些人一旦错过就不再
   ```
   > 插件会自动解析目标 `abc` 中的 `% intro`、`% interlude`、`% outro` 等纯器乐段落并自动留空对应块，无需手动数前奏间奏有几个空块。
2. **LRC 时间轴格式（适合原曲翻唱精准对时）**：
   ```text
   [00:14.20]后来我总算学会了如何去爱
   [00:20.85]可惜你早已远去消失在人海
   [00:27.50]后来终于在眼泪中明白
   [00:34.10]有些人一旦错过就不再
   ```
   > 传入 `>= 4` 行带时间戳的 LRC 歌词时，插件会自动将每句词对齐到 `abc` 旋律音符时间轴，并对中文句尾被拆分的同音高拖腔音符自动补齐连音线 `-`（防止模型把拖拍多唱一遍尾字）。
3. **普通逐行纯文本**：
   每行一句歌词，不带标签。插件会按各演唱段落的音符密度自动比例分配段落。

---

### 6.4 音色参考音频怎么挑选？需要人声分离（干声）吗？

- **音色参考音频不要做人声分离（不要喂干声）！**
  直接截取目标歌手**带正常伴奏的正式发行歌曲片段**接入 `YuE2 Add Timbre` 效果最好。因为 `MERT-v2` 与 `Joint-v9` 真实音频编码器就是在完整混音歌曲上联合训练的，传入 UVR5/Demucs 分离后的干声反而会让模型误以为参考音色没有伴奏空间感，导致生成质量下降。（注：人声分离只建议用于前置给 `YuE2 Audio to Lyrics` 识词，不要喂给 `YuE2 Add Timbre`。）
- **最佳时长与起点**：
  建议截取 **25–40 秒** 吐字清晰、人声突出的完整乐句段落（例如一段主歌或副歌），尽量从开口唱歌前 0.5–1 秒切入，不要包含十几秒的纯前奏。节点与上游 `Ornn8/yue2-cover` 一致，会对参考音频原样编码而不做私自裁剪，确保音频与参考歌词严格一一对应。
- **速度（BPM）匹配建议**：
  插件会自动尝试原速、半速（`half-time`）和倍速（`double-time`）匹配，并将音频无变调拉伸限制在 **`1.18x`** 以内以保护歌手音色不变形。推荐通过串联多个 **`YuE2 Add Timbre`** 为同一位歌手准备慢歌/中速/快歌 2–3 段参考，插件会自动挑选拉伸率最小的一段。

---

### 6.5 上游官方节点的 `mode`（`full` vs `melody`）怎么选？

无论是上游的官方 **`SheetSage2 Audio to ABC`** 还是 **`YuE2 Generate ABC`**，都有 `mode` 选项，本插件对两种模式**全部自动兼容**：

- **`full`（旋律 + 和弦）**：保留原曲的和弦进行（Harmony）。适合希望翻唱版保留原曲和声走向、但更换乐器音色与歌手音色的场景。
- **`melody`（仅旋律，不含和弦）**：只保留主旋律与副旋律，把和弦交给 YuE2 根据新的 `style` 自由重配。适合大幅度跨流派改编（例如流行改爵士）。

本节点会自动检测输入的 `abc` 是否包含和弦符号，自动同步切换参考乐谱的和弦剥离与 YuE2 的 `cot`（`full` / `melody`）推理指令。

---

### 6.6 跨性别翻唱音色不稳定（如女声唱男声低音歌变成男声）怎么办？

当使用**女声参考音色**去翻唱**男声原曲**（如《蓝莲花》等音域偏低的男声摇滚/民谣）时，原曲乐谱里的大量音符会落在男声低音区（如 `E3–A3`），即使有女声参考前缀，YuE2 仍可能在低音区因为训练先验而“切回男声”。

**稳定音色与强力遵守 `style` 的三步做法**：
1. **调高 `transpose_semitones`（最关键）**：在 `YuE2 Voice Cover` 中将 `transpose_semitones` 设为 **`+3` ~ `+5`**（半音，如 `+4` 或 `+5`），将整首乐谱同步升高到女声自然舒适的中音区；反之男声翻唱女声高音歌曲可设为 **`-3` ~ `-5`**。
2. **使用 `melody` 模式 + 调高 `cfg_scale`（`1.3` ~ `2.0`）**：将上游原曲的 `SheetSage2 Audio to ABC` 设为 **`melody`**（与官方翻唱工作流一致，解除原曲和弦束缚），并将 `YuE2 Voice Cover` 的 `cfg_scale` 设为 **`1.5`** 左右，可抵消参考音频自带背景编曲的惯性，同时保留参考歌手音色并强力放大 `style` 提示词。
3. **明确填写人声性别标签**：在 `YuE2 Style Builder` 的 `人声 Vocal` 中点选 `独唱女声` / `温暖女声`（对应 `solo female vocal, warm female vocal`），避免 `style` 中出现模糊或与参考歌手冲突的性别描述。

---

## 7. 典型工作流搭配指南

插件已在 [`example_workflows/`](example_workflows/) 目录及 ComfyUI 网页端左侧 **Workflows（用户保存工作流）** 中内置两条完整工作流，全面涵盖 4 个节点：

### 工作流一：原曲扒谱 + 可视化多选风格 + 保持音色翻唱（[`yue2_voice_cover_sheetsage.json`](example_workflows/yue2_voice_cover_sheetsage.json)）
适用于：拿一首现成歌曲，保留其旋律，通过 `YuE2 Style Builder` 点选全新曲风与多乐器配器，换成目标歌手音色完成翻唱。

![原曲扒谱翻唱完整工作流](docs/workflow_sheetsage.png)

```text
[Load Audio Encoder (sheetsage2_bf16)] ──┬──► [Source Audio to ABC (melody)] ──(abc)───────────────────────────┐
[LoadAudio (待翻唱原曲)] ─────────────────┼──► [Source Audio to Lyrics] ────────(lyrics)────────────────────────┼──► [YuE2 Voice Cover (cfg_scale=1.5)] ──► [PreviewAudio / SaveAudio]
[LoadAudio (目标歌手音色参考)] ──────────┼──► [Timbre Audio to ABC (melody)] ──┐                               │            ▲
                                         └──► [Timbre Audio to Lyrics] ────────┴──► [YuE2 Add Timbre] ──(lib)──┤            │
[YuE2 Style Builder (4组可视化多选标签)] ───────────────────────────────────────────(style)─────────────────────┤            │
[CheckpointLoaderSimple (YuE2)] ────────────────────────────────────────────────────(MODEL, CLIP, VAE)──────────┘            │
```

### 工作流二：AI 文生谱 + 可视化多选风格 + 指定音色演唱（[`yue2_voice_cover_text2music.json`](example_workflows/yue2_voice_cover_text2music.json)）
适用于：用 `YuE2 Style Builder` 组合目标风格并输入原创歌词，先由官方 `YuE2 Generate ABC` 创作曲谱，再用指定歌手的音色把这首新歌演唱出来。

![AI 文生谱指定音色演唱工作流](docs/workflow_text2music.png)

```text
[CheckpointLoaderSimple (YuE2)] ──(CLIP)──► [YuE2 Generate ABC] ──(abc)────────────────────────────────────┐
       │                                            ▲                                                      ▼
[YuE2 Style Builder] ───────────(style)─────────────┴─────────────────────────────────────────────► [YuE2 Voice Cover (cfg_scale=1.5)] ──► [SaveAudio]
[LoadAudio (参考音色)] ──┬──► [Timbre Audio to ABC (melody)] ──┐                                           ▲
                        └──► [Timbre Audio to Lyrics] ────────┴──► [YuE2 Add Timbre] ──(lib)──────────────┘
```

---

## 8. 缓存机制与环境变量

### 自动持久化缓存
- 每次传入一段 `timbre` 音频时，插件会计算其标准化 48 kHz 波形的 SHA-256 哈希，将 SheetSage2 扒谱结果、Whisper 识别歌词以及编码好的 `semantic_prefix_*.npy` 缓存在 `ComfyUI/models/checkpoints/yue2_cover/cache/<hash>/` 下。
- **二次使用同一段歌手音色翻唱其他歌曲或调整 `style` / `lyrics` / `seed` 时，前处理耗时接近 0 秒**。

### 可选环境变量
| 环境变量 | 说明 |
| :--- | :--- |
| `HF_ENDPOINT` | Hugging Face 镜像地址（如 `https://hf-mirror.com`），加速首次模型自动下载。 |
| `YUE2_COVER_CHECKPOINTS_DIR` | 自定义模型下载与读取根目录（未设置时默认使用 ComfyUI 的 `models/checkpoints`）。 |
| `YUE2_COVER_WHISPER` | 强制指定自动识别 `timbre_lyrics` 所用的 Whisper 模型名（如 `base`、`small`、`turbo`）。 |

---

## 9. 致谢与许可协议

### 致谢
- 核心零样本保持音色翻唱流程与对齐算法源自 [Ornn8/yue2-cover](https://github.com/Ornn8/yue2-cover)。
- 基础音乐生成与扒谱模型来自 M-A-P（Multimodal Art Projection）开源的 [YuE2](https://huggingface.co/m-a-p/YuE2-3B)、[SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 与 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong)，以及 Comfy-Org 打包的原生节点与权重 [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2)。
- 真实音频语义 Tokenizer Head 与 NAR 解码器 LoRA 来自 [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4)。

### 许可协议
- **本仓库代码**：遵循 **Apache License 2.0** 开源协议。
- **模型权重**：插件下载与调用的模型权重（YuE2-3B、YuE2-Vae、SheetSage2、MERT-v2-FullSong 及 realaudio-tokenizer-v4）**并非 Apache 协议**，均遵循各自发布方的 **CC BY-NC 4.0（非商业使用）** 许可（其中 M-A-P 对个人创作者有额外补充授权说明，企业或商业产品使用需向模型版权方另行获取商业授权）。
- **版权合规提示**：请仅使用你拥有合法授权的人声音色与词曲素材进行生成，翻唱作品本身不代表获得原词曲的商业授权。
