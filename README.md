# yyskill — 野阳的实用 AI Agent 技能合集（Colab 云显卡 & 效率实操）

> 持续沉淀经过真机实测的开源 Agent Skills（支持 Antigravity、Claude Code、Codex、Cursor 等主流工具），目前首发 Colab 云显卡系列：配合 Google 官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)，一句话借云端显卡、自动装环境、跑开源大模型、拉回成品并安全关机停费。

---

## 已收录技能（Skills）

| Skill 名称 | 一句话作用 | 核心开源技术栈 | 适用显卡 |
| :--- | :--- | :--- | :---: |
| **[`colab-image-restorer`](skills/colab-image-restorer/SKILL.md)** | 老照片高清修复与自然上色、人像去糊防塑料脸、二次元糊图变高清壁纸、整目录模糊图片批量翻新 | `Real-ESRGAN` · `4x-UltraSharp` · `CodeFormer` · `GFPGAN` · `DDColor` · `SeedVR2` · `spandrel` | `T4` / `L4` |
| **[`colab-video-restorer`](skills/colab-video-restorer/SKILL.md)** | 低清老片稳帧超分、480i 隔行老 DV 去斑马纹抢救、360p VFR 会议录屏防飘移 + PPT 双轨自救、RIFE 防转场鬼影补帧 | `FlashVSR+ (Triton)` · `SeedVR2 3B FP8` · `Real-ESRGAN` · `4x-UltraSharp` · `CodeFormer` · `Practical-RIFE v4.25` · `FFmpeg` | `T4` / `L4` |

*(后续将陆续开源 3D 云渲染、开源视频生成、音频批量转写等 Colab 实操技能，欢迎 Watch / Star 本仓库。)*

---

## 快速安装

### 方式 1：使用 Skills CLI 一键安装（推荐）

```bash
# 交互选择安装本仓库中的技能
npx skills add jett2046/yyskill

# 安装图片超分修复技能
npx skills add jett2046/yyskill --skill colab-image-restorer

# 安装视频超分修复技能
npx skills add jett2046/yyskill --skill colab-video-restorer
```

### 方式 2：手动克隆安装

将 `skills/<skill-name>` 复制或软链接到你的 AI Agent 全局技能目录：
- **Codex / 通用标准**：`~/.agents/skills/<skill-name>`
- **Claude Code**：`~/.claude/skills/<skill-name>`
- **Antigravity**：`~/.gemini/config/skills/<skill-name>`

---

## 前置准备

1. 拥有已开通 Colab 算力单元（或 Google AI 会员自带算力单元）的 Google 账号；
2. 本机已安装 **Python 3.10+**（视频超分技能还会检查本机 `ffmpeg` / `ffprobe`）；
3. **不用手动折腾复杂依赖**：安装完 Skill 后直接跟 Agent 说你想修什么图或视频，Skill 会自动运行环境体检脚本检查 `uv`、`google-colab-cli`、`ffmpeg`、`Pillow`、`NumPy` 与登录状态，缺什么会列清楚并征得你的同意再帮忙安装。

---

## 1. `colab-image-restorer`（图片超分与老照片修复）

直接发一句大白话（附单张图片路径或整个文件夹路径）：

- **黑白 / 模糊老照片复活 + 自然上色**：`“帮我把这张模糊黑白老照片高清修复并自然上色，别修成塑料假人：./old_family.jpg”`
- **人像糊脸保真修复**：`“帮我修复这张人像糊照，保留本人皱纹和神态：./portrait_blur.jpg”`
- **二次元 / 插画 / 表情包变高清壁纸**：`“把这张 320px 糊掉的二次元图放大成高清壁纸：./anime_small.jpg”`
- **整文件夹几十张模糊素材图批量翻新**：`“把这个文件夹里的模糊产品图全部批量 4 倍超分：./blur_goods/”`
- **重度烂图深度纹理重建（字节 `SeedVR2 3B` 一步扩散）**：`“这张图糊得太厉害了，上 L4 用 SeedVR2 扩散重绘修一下：./heavy_blur.jpg”`

### 实测参考（L4 / T4）
- 经典超分 / 修脸 / 批处理：L4 均速约 **1 秒/张**（7 张批处理约 7.2 秒），全套 5 案例 35 张成品总耗约 **0.30 CU**。
- *无 Colab 本地替代*：偶尔修 1～2 张常规糊图，可直接用本地免费开源软件 [Upscayl](https://github.com/upscayl/upscayl)。

---

## 2. `colab-video-restorer`（视频超分、去隔行、会议双轨自救与补帧）

直接发一句大白话（附视频路径或视频目录）：

- **低清老片 / 糊视频稳帧高清化（`FlashVSR+` Triton 扩散或字节 `SeedVR2 3B`）**：
  > “帮我把这段 360p 糊视频上 Colab L4 用 FlashVSR+ 超分到 720p，先跑 2 秒小样验真：`./blurry_clip.mp4`”
- **480i 隔行扫描老 DV / VHS 录像抢救（自动 `bwdif` 去隔行防斑马纹焊死）**：
  > “帮我把这段老家用 480i DV 录像去隔行并超分修复，别出横条斑马纹：`./old_dv_480i.mp4`”
- **360p VFR 会议/网课录屏抢救（锁 CFR 防音画飘移 + PPT 原图双轨防火星文）**：
  > “帮我修复这段 360p 会议录屏，把 PPT 原图叠回来只修主讲人脸，别把中文字修乱码：`./meeting_vfr.mp4`”
- **24/30fps 丝滑补帧（`Practical-RIFE v4.25` + 强制硬切场景检测防双重曝光鬼影）**：
  > “把这段 24fps 片段补帧到 48fps，务必打开转场检测防鬼影：`./clip_24fps.mp4`”

### 默认内置 6 重视频工程护栏
1. **开机前 `ffprobe + idet` 免费体检**：自动识别 VFR 可变帧率与 480i/576i 隔行扫描，先锁 CFR（`aresample=async=1000`）与 `bwdif` 去隔行再喂 AI。
2. **零盘满 FFmpeg 内存管道**：经典超分全程在内存中拆帧 → GPU 推理 → 编码，不向 Colab 临时盘写数万张 4K PNG。
3. **`FlashVSR+` 零编译纯 Triton 加速**：自动安装仓库内自带的 `operators/flashvsr_attn` 与 128 整除网格对齐，L4 上免编译跑出 **~1.0 FPS**。
4. **防发灰 BT.709 强制封装 + 半分辨率胶片颗粒**：默认锁死 `out_color_matrix=bt709:out_range=tv` 与容器色彩标签，按需 `--film-grain` 破除塑料磨皮感。
5. **后台脱管执行 + 跨平台物理关机保险丝**：所有多分钟视频任务均通过 `colab exec -f` 后台运行并轮询（彻底杜绝 stdin 卡死或 30 秒空闲超时），结束无条件 `colab stop` + 归零双核验。
6. **文字与车牌物理红线**：严禁对糊死车牌/监控取证或密排 PPT 小字直接硬喂扩散模型（实测会把中文字编成乱码火星文）。

### 实测参考（NVIDIA L4 / T4）
- **经典极速轨（`Real-ESRGAN x4v3` + NVENC）**：L4 实测 **9.23 FPS**（峰值显存仅 70.2 MB）；T4 去隔行+超分+胶片颗粒 2 秒冒烟实测 **2.83 FPS**（`21.2s`）。
- **2026 流式扩散轨（`FlashVSR+` Triton）**：L4 实测 **0.93–1.04 FPS**（81 帧 720p 仅 **77.9 秒**）。
- **2026 一步扩散轨（字节 `SeedVR2 3B FP8`）**：L4 实测 84 帧 720p（含首次下载 ~3.8 GB 权重）**271.3 秒**，织物与人脸皮肤纹理最自然。
- **丝滑补帧（`Practical-RIFE v4.25`）**：L4 实测 72→143 帧（48fps）仅 **1.80 秒**，精准拦截第 35 帧硬切转场零鬼影。
- **综合成本参考**：全套 4 类视频案例 16 条成片实测总耗仅 **1.59 CU**（约合人民币 1.1 元），而海外同类商用云超分约 35–86 元/分钟。
- *无 Colab 本地替代*：本地有独立显卡的读者可直接用免费开源桌面工具 **[Video2X](https://github.com/k4yt3x/video2x)**（23k+ Star），或把本仓库 `scripts/remote_video_restore.py` 放到国内按小时租卡平台运行。

---

## 开源协议与上游模型声明

- 本仓库中的 Skill 文档与脚本代码采用 **[MIT License](LICENSE)** 开源。
- 运行时自动下载的第三方开源模型权重各自遵循其原仓库许可协议：
  - `Real-ESRGAN`：BSD-3-Clause
  - `GFPGAN`：Apache-2.0（含第三方组件条款）
  - `DDColor`（阿里达摩院）：Apache-2.0
  - `SeedVR2`（ByteDance-Seed / `numz` CLI）：Apache-2.0
  - `FlashVSR+`（OpenImagingLab）：Apache-2.0
  - `Practical-RIFE`（hzwer）：MIT
  - `spandrel`：MIT
  - `CodeFormer`（南洋理工 S-Lab）：**非商用研究协议**（如需严格商业合规人脸修复，图片场景改用 `--face-model gfpgan`，视频场景改用纯 `FlashVSR+` / `SeedVR2`）
