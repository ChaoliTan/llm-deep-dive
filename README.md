# llm-deep-dive

Notes for Andrej Karpathy's [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) (2025-02, 3h31m). It's a general-audience talk, not a coding lecture, so this repo is notes only.

- [outline.md](outline.md) - 中文大纲, one section per video chapter, with timestamp links
- [references.md](references.md) - every website, paper, dataset and tool in the video

The talk covers how a ChatGPT-style model is built, in three stages:

```
互联网文本 --预训练--> base model --SFT (对话数据)--> 助手模型 --RL--> thinking 模型
 (知识)                (互联网文本模拟器)     (模仿人类标注员)           (自己练出推理)
```

How it connects to the other repos here:

- 00:07:47 tokenization -> `../minbpe` (Let's build the GPT Tokenizer)
- 00:31:09 GPT-2 training -> `../build-nanogpt` (Let's reproduce GPT-2) and `../nanogpt` (Let's build GPT)
