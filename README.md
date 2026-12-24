# yyskill — 野阳的实用 AI Agent 技能合集（Colab 云显卡 & 效率实操）

> 持续沉淀经过真机实测的开源 Agent Skills（支持 Antigravity、Claude Code、Codex、Cursor 等主流工具），目前首发 Colab 云显卡系列：配合 Google 官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)，一句话借云端显卡、自动装环境、跑开源大模型、拉回成品并安全关机停费。

---

## 已收录技能（Skills）

| Skill 名称 | 一句话作用 | 核心开源技术栈 | 适用显卡 |
| :--- | :--- | :--- | :---: |
| **[`colab-image-restorer`](skills/colab-image-restorer/SKILL.md)** | 老照片高清修复与自然上色、人像去糊防塑料脸、二次元糊图变高清壁纸、整目录模糊图片批量翻新 | `Real-ESRGAN` · `4x-UltraSharp` · `CodeFormer` · `GFPGAN` · `DDColor` · `SeedVR2` · `spandrel` | `T4` / `L4` |

*(后续将陆续开源视频超分、3D 云渲染、开源视频模型、音频批量转写等 Colab 实操技能，欢迎 Watch / Star 本仓库。)*

---

## 快速安装

### 方式 1：使用 Skills CLI 一键安装（推荐）

```bash
# 交互选择安装本仓库中的技能
npx skills add jett2046/yyskill

# 或直接指定安装图片超分修复技能
npx skills add jett2046/yyskill --skill colab-image-restorer
```

### 方式 2：手动克隆安装

将 `skills/colab-image-restorer` 复制或软链接到你的 AI Agent 全局技能目录：
- **Codex / 通用标准**：`~/.agents/skills/colab-image-restorer`
- **Claude Code**：`~/.claude/skills/colab-image-restorer`
- **Antigravity**：`~/.gemini/config/skills/colab-image-restorer`

---

## 前置准备

1. 拥有已开通 Colab 算力单元（或 Google AI 会员自带算力单元）的 Google 账号；
2. 本机已安装 **Python 3.10+**；
3. **不用手动折腾复杂依赖**：安装完 Skill 后直接跟 Agent 说你想修什么图，Skill 会自动运行环境体检脚本检查 `uv`、`google-colab-cli`、`Pillow`、`NumPy` 与登录状态，缺什么会列清楚并征得你的同意再帮忙安装。

---

## `colab-image-restorer` 能帮你做什么？

你只需要直接发一句大白话（附单张图片路径或整个文件夹路径）：

- **黑白 / 模糊老照片复活 + 自然上色**：
  > “帮我把这张模糊黑白老照片高清修复并自然上色，别修成塑料假人：`./old_family.jpg`”
- **人像糊脸保真修复**：
  > “帮我修复这张人像糊照，保留本人皱纹和神态：`./portrait_blur.jpg`”
- **二次元 / 插画 / 表情包变高清壁纸**：
  > “把这张 320px 糊掉的二次元图放大成高清壁纸：`./anime_small.jpg`”
- **整文件夹几十张模糊素材图批量翻新**：
  > “把这个文件夹里的模糊产品图全部批量 4 倍超分：`./blur_goods/`”
- **重度烂图深度纹理重建（字节开源 `SeedVR2 3B` 一步扩散）**：
  > “这张图糊得太厉害了，上 L4 用 SeedVR2 扩散重绘修一下：`./heavy_blur.jpg`”

### 默认内置 4 重工程保护
1. **零 `basicsr` 依赖崩溃**：在 Colab 最新 Python 3.12 / 3.13 + PyTorch 2.x 下改用 `spandrel` 轻量推理引擎，装环境仅需几秒。
2. **防塑料假人默认调优**：`CodeFormer` 默认保真权重 `w=0.75` + 与超分底图 `65%` 混合（注：官方参数 `w` 越大越像本人，越小越偏重绘）。
3. **跨平台物理关机保险丝 + 归零双核验**：启动前自动挂接脱离 Agent 会话的兜底定时器（Windows 走任务计划程序、macOS/Linux 走独立后台进程），结束无论成败均强制 `colab stop` 并复查 `Active assignments: 0`，彻底防止忘关显卡空烧算力。
4. **物理与法律红线前置拦截**：对于已糊成色块的车牌、监控取证、模糊合同与密排小字，AI 只会按概率编造看似清晰但完全错误的伪字符，本 Skill 会在体检阶段明确提示劝阻。

---

## 实测算力参考（NVIDIA L4 / T4）

- **单张经典超分 / 修脸 / 批处理**：L4 均速约 **1 秒/张**（7 张整目录批处理总计约 7.2 秒），T4 亦可在几秒内完成；
- **老照片全流程（含阿里 `DDColor` 上色或字节 `SeedVR2 3B` 一步扩散）**：热启动后单张约 **11–21 秒**；
- **综合成本参考**：全套 5 类测试案例共 35 张成品实测仅消耗约 **0.30 计算单元（Compute Units）**。
- *（轻度提示：如果你本地电脑有独立显卡，且只是偶尔放大 1～2 张常规清晰度图片，直接使用免费开源桌面软件 [Upscayl](https://github.com/upscayl/upscayl) 更省事。）*

---

## 开源协议与上游模型声明

- 本仓库中的 Skill 文档与脚本代码采用 **[MIT License](LICENSE)** 开源。
- 运行时自动下载的第三方开源模型权重各自遵循其原仓库许可协议：
  - `Real-ESRGAN`：BSD-3-Clause
  - `GFPGAN`：Apache-2.0（含第三方组件条款）
  - `DDColor`（阿里达摩院）：Apache-2.0
  - `SeedVR2`（ByteDance-Seed / `numz` CLI）：Apache-2.0
  - `spandrel`：MIT
  - `CodeFormer`：南洋理工 S-Lab **非商用研究协议**（如需严格商业合规人脸修复，请改用 `--face-model gfpgan` 或纯 `SeedVR2`）
