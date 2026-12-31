# References

Video: [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI), Andrej Karpathy, 2025-02.

## 1. Links in the video description

| 章节 | 名称 | 用途 | 链接 |
|---|---|---|---|
| 01 | FineWeb blog post | 预训练数据集是怎么做出来的 | https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1 |
| 02 | Tiktokenizer | 在线看文本被切成哪些 token | https://tiktokenizer.vercel.app/ |
| 04 | LLM 3D visualizer (bbycroft) | Transformer 内部的 3D 可视化 | https://bbycroft.net/llm |
| 06 | llm.c: Let's reproduce GPT-2 | Karpathy 复现 GPT-2 的过程 | https://github.com/karpathy/llm.c/discussions/677 |
| 07 | The Llama 3 Herd of Models (Meta) | Llama 3 论文 | https://arxiv.org/abs/2407.21783 |
| 07 | Hyperbolic | 在线跑 base model (Llama 3.1 405B Base) | https://app.hyperbolic.xyz/ |
| 09 | InstructGPT paper | SFT 和人类标注员指南 | https://arxiv.org/abs/2203.02155 |
| - | Hugging Face inference playground | 在线试开放模型 | https://huggingface.co/spaces/huggingface/inference-playground |
| 17 | DeepSeek-R1 paper | 用 RL 训练推理模型 | https://arxiv.org/abs/2501.12948 |
| 17, 22 | Together AI playground | 在线跑开放权重模型 (如 DeepSeek-R1) | https://api.together.xyz/playground |
| 18 | AlphaGo Zero paper (Nature, PDF) | 纯 RL 超越人类 | https://discovery.ucl.ac.uk/id/eprint/10045895/1/agz_unformatted_nature.pdf |
| 18 | AlphaGo Move 37 video | 李世石对局第 37 手 | https://www.youtube.com/watch?v=HT-UZkiOLv8 |
| 21 | LM Arena | 模型排行榜 | https://lmarena.ai/ |
| 21 | AI News newsletter | 每日 AI 新闻汇总 | https://buttondown.com/ainews |
| 22 | LM Studio | 在自己电脑上跑模型 | https://lmstudio.ai/ |
| - | ChatGPT | 全程演示用 | https://chatgpt.com/ |
| - | Excalidraw | 视频里画图用的白板工具 | https://excalidraw.com/ |
| - | 视频里画的完整 Excalidraw 图 | 可以下载下来对照着看 | https://drive.google.com/file/d/1EZh5hNDzxMMy05uLhVryk061QYQGTxiN/view?usp=sharing |
| - | Eureka Labs Discord | 讨论区 | https://discord.gg/3zy8kqD9Cp |
| - | karpathy.ai, X | 作者主页 | https://karpathy.ai/ , https://x.com/karpathy |
| - | [1hr Talk] Intro to Large Language Models | 描述里提到的一年前的旧版讲座 | https://www.youtube.com/watch?v=zjkBMFhNj_g |

## 2. Shown or named in the video, not in the description

| 章节 | 名称 | 用途 | 链接 |
|---|---|---|---|
| 01 | Common Crawl | 爬取互联网的非营利组织, 预训练数据的起点 | https://commoncrawl.org/ |
| 01 | FineWeb dataset | 数据集本身 (Hugging Face) | https://huggingface.co/datasets/HuggingFaceFW/fineweb |
| 02 | Tiktokenizer, cl100k_base | GPT-4 的 tokenizer | https://tiktokenizer.vercel.app/?model=cl100k_base |
| 06 | GPT-2 `model.py` (OpenAI) | GPT-2 的原始代码 | https://github.com/openai/gpt-2/blob/master/src/model.py |
| 09 | OpenAssistant (oasst1) | 人工写的对话数据集 | https://huggingface.co/datasets/OpenAssistant/oasst1 |
| 09 | UltraChat | LLM 生成的合成对话数据集 | https://github.com/thunlp/UltraChat |
| 09 | Nomic Atlas map of UltraChat | 合成数据覆盖哪些话题的可视化 | https://atlas.nomic.ai/map/0ce65783-c3a9-40b5-895d-384933f50081/a7b46301-022f-45d8-bbf4-98107eabdbac |
| 11 | OLMo 2 hard-coded (Allen AI) | "你是谁"一类的硬编码自我介绍数据 | https://huggingface.co/datasets/allenai/olmo-2-hard-coded |
| 17 | DeepSeek chat | 官方网页版 DeepSeek-R1 | https://chat.deepseek.com/ |
| 17 | Google AI Studio | Gemini 2.0 Flash Thinking Experimental | https://aistudio.google.com/ |

## 3. Models named in the video

| 模型 | 类型 | 章节 |
|---|---|---|
| GPT-2 (OpenAI, 2019, 1.6B) | 早期 base model, 复现对象 | 06 |
| Llama 3.1 405B (Meta) | 开放权重 base model 和 instruct model | 07 |
| GPT-4o (OpenAI) | 主要是 SFT 助手模型 | 09, 17 |
| o1, o3-mini, o3-mini-high (OpenAI) | RL thinking 模型 | 17 |
| DeepSeek-R1 | 开放权重 (MIT 许可) 的 RL thinking 模型 | 17, 21 |
| Gemini 2.0 Flash Thinking Experimental (Google) | RL thinking 模型 | 17 |
| OLMo 2 (Allen AI) | 完全开源的模型 (数据也公开) | 11 |
| AlphaGo (DeepMind) | 围棋 RL 的例子 | 18 |

## Sources

- Section 1: the YouTube video description. Shortened links resolved to full URLs.
- Section 2: from the lecture notes in [beingcognitive's notes repo](https://github.com/beingcognitive/--Lecture-Note---Andrej-Karpathy-_Deep-Dive-into-LLMs-like-ChatGPT-_FEB-2025), which follow the video section by section with screenshots. The YouTube transcript itself could not be downloaded, so something said only out loud in the video may be missing from this list.
