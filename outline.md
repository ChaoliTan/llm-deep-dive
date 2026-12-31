# 大纲: Deep Dive into LLMs like ChatGPT

每节标题里的时间点可以直接点开视频跳转。链接见 [references.md](references.md)。

**一句话总结:** 跟 ChatGPT 对话时, 你得到的回答 = 预训练学到的互联网知识 + SFT 学到的"像人类标注员那样回答" + (如果是 thinking 模型) RL 练出来的推理过程。

---

## 第一部分: 预训练 (Pretraining) - 得到 base model

### 1. 预训练数据 [00:01:00](https://youtu.be/7xTGNNLPyMI?t=60)
- 起点是 **Common Crawl**: 从 2007 年起不停地爬网页, 到 2024 年已有约 27 亿个网页。
- 原始网页要经过一条清洗流水线, 以 **FineWeb** 为例:
  - URL 过滤 (屏蔽恶意、垃圾、成人网站)
  - 从 HTML 里抽出正文
  - 语言过滤 (FineWeb 只保留主要是英文的页面)
  - 去重、去掉个人信息 (PII)
- 结果: 约 44TB 文本, 约 15 万亿个 token。数据量其实没有想象中大, 一块大硬盘就能装下。

### 2. Tokenization [00:07:47](https://youtu.be/7xTGNNLPyMI?t=467)
- 神经网络需要的是"有限个符号组成的一维序列"。
- 文本 -> UTF-8 字节 (256 种符号) -> **BPE** 把常出现的相邻字节对不断合并成新符号。
- GPT-4 的词表有 100,277 个 token。用 Tiktokenizer (选 cl100k_base) 可以亲眼看到一句话被切成哪些 token。
- 要点: 模型看到的是 token id, 不是字母。

### 3. 神经网络的输入和输出 [00:14:27](https://youtu.be/7xTGNNLPyMI?t=867)
- 从数据里随机截一段 token 作为上下文, 让网络预测**下一个 token**。
- 输出是对词表中每个 token 的概率 (100,277 个数)。
- 训练 = 不断微调参数, 让"真正的下一个 token"概率变高。在海量数据上并行做这件事。

### 4. 神经网络内部 [00:20:11](https://youtu.be/7xTGNNLPyMI?t=1211)
- 网络就是一个有几十亿参数的巨大数学表达式, 参数一开始是随机的。
- 结构是 **Transformer** (embedding -> attention -> MLP ...), bbycroft 的 3D 可视化能看清每一步。
- 别把"神经元"想成真的大脑神经元, 它没有记忆, 只是固定的计算。

### 5. 推理 (Inference) [00:26:01](https://youtu.be/7xTGNNLPyMI?t=1561)
- 生成文本 = 预测下一个 token 的概率 -> 按概率**随机采样**一个 -> 接到序列后面 -> 重复。
- 因为有随机性, 同一个提示每次的回答都不一样。
- 生成的内容是训练数据的"统计混音", 不是照抄。

### 6. GPT-2: 训练和推理 [00:31:09](https://youtu.be/7xTGNNLPyMI?t=1869)
- GPT-2 (OpenAI, 2019): 16 亿参数, 上下文 1024 个 token, 训练了约 1000 亿 token。
- 2019 年训练它大约要 4 万美元; Karpathy 用 llm.c 复现只花了约 600 美元 (数据更好, 硬件和软件更快)。
- 训练时盯着 **loss** 往下降; 每隔一段时间采样看看模型写出来的东西是否越来越像样。
- 训练跑在 GPU 上 (如 8 块 H100 组成的节点), 这就是大家抢 GPU、NVIDIA 值钱的原因。
- 动手版: `../build-nanogpt`。

### 7. Llama 3.1 base model 推理 [00:42:52](https://youtu.be/7xTGNNLPyMI?t=2572)
- Llama 3.1 405B (Meta): 4050 亿参数, 训练了约 15 万亿 token, 权重公开。在 Hyperbolic 上可以直接玩 base model。
- **base model 只是"互联网文本模拟器"**, 不是助手: 你问它问题, 它只会接着往下写网页。
- 它会背书: 给维基百科开头, 它能几乎逐字背下去 (高质量数据训练时看了很多遍)。
- 训练截止日期之后的事, 它会自信地瞎编。
- **few-shot / in-context learning**: 在提示里给几个例子 (如英文 -> 韩文), 它就能照着做。
- 把提示写成"人类和 AI 助手的对话"网页格式, base model 也能装成助手。

### 8. 从预训练到后训练 [00:59:23](https://youtu.be/7xTGNNLPyMI?t=3563)
- 预训练最贵 (几个月、几千万美元), 产物是 base model。
- 接下来的后训练 (post-training) 便宜得多, 目标是把它变成助手。

---

## 第二部分: 监督微调 (SFT) - 得到助手模型

### 9. 后训练数据: 对话 [01:01:06](https://youtu.be/7xTGNNLPyMI?t=3666)
- 把训练数据换成**对话数据集**, 用同样的算法接着训练, 模型就学会了助手的说话方式。
- 对话用特殊 token 编码, 例如 GPT-4o 的 `<|im_start|>` 和 `<|im_end|>`, 标出谁在说话。
- **InstructGPT (2022)**: 人类标注员按照公司写的指南 (helpful, truthful, harmless) 写出理想回答。
- 现在大多由 LLM 帮忙生成, 人类再修改, 即合成数据 (如 UltraChat)。
- **心智模型**: 跟 ChatGPT 说话, 相当于在跟"一个按指南作答的人类标注员"的统计模拟说话。

### 10. 幻觉, 工具使用, 知识 vs 工作记忆 [01:20:32](https://youtu.be/7xTGNNLPyMI?t=4832)
- **幻觉的来源**: 训练数据里"X 是谁?"的回答总是自信的, 模型就学会了自信地编。
- 缓解方法 1: 先测出模型不知道哪些事, 再给这些问题加上"我不知道"的训练样本 (Llama 3 论文的做法)。
- 缓解方法 2: **工具使用**。模型输出 `<SEARCH_START>查询<SEARCH_END>`, 程序去搜索, 把结果塞回上下文窗口, 模型再接着回答。
- **重要心智模型**:
  - 参数里的知识 = 很久前读过的东西, 模糊回忆
  - 上下文窗口里的内容 = 工作记忆, 可以直接看到
  - 所以要让它总结一本书的某章, 最好把原文贴进去, 别只靠它的记忆。

### 11. 自我认知 [01:41:46](https://youtu.be/7xTGNNLPyMI?t=6106)
- 模型没有持续存在的"自我", 每次对话都从零开始。
- 问"你是谁", 答案来自: 硬编码的训练数据 (OLMo 2 里有 240 条这样的对话), 或者系统提示词 (system prompt)。
- 如果都没有, 它常说自己是 ChatGPT, 因为网上讲 ChatGPT 的文本最多。

### 12. 模型需要 token 来思考 [01:46:56](https://youtu.be/7xTGNNLPyMI?t=6416)
- 每生成一个 token, 网络只做固定量的计算, 一步算不了太多。
- 所以数学题的好答案要把推理**分散到很多 token 上**, 最后才给结果; 一上来就报答案是坏的训练样本。
- 算数、数数这类事, 让模型**写代码用工具算**, 比"心算"可靠得多。

### 13. 再谈 tokenization: 模型不擅长拼写 [02:01:11](https://youtu.be/7xTGNNLPyMI?t=7271)
- 模型看到的是 token 而不是字母, 所以"strawberry 里有几个 r"这种题容易错。
- 解决办法同上: 让它用代码。

### 14. 参差不齐的智能 (jagged intelligence) [02:04:53](https://youtu.be/7xTGNNLPyMI?t=7493)
- 能做奥数题, 却可能说 9.11 比 9.9 大。有研究发现这时激活的神经元跟圣经章节号 (Bible verse) 有关。
- 能力像瑞士奶酪, 中间有洞: 把它当工具, 检查它的输出。

---

## 第三部分: 强化学习 (RL) - 得到 thinking 模型

### 15. 从 SFT 到强化学习 [02:07:28](https://youtu.be/7xTGNNLPyMI?t=7648)
- 用课本打比方:
  - 正文讲解 = 预训练 (背景知识)
  - 例题和标准解答 = SFT (模仿专家)
  - 课后习题 (只给答案, 自己做) = RL (自己练)

### 16. 强化学习 [02:14:42](https://youtu.be/7xTGNNLPyMI?t=8082)
- 同一道题让模型写出很多种解法, 检查哪些答案对, 再训练模型多走那些通向正确答案的路。
- 为什么不只用人写的解答? 人不知道哪种 token 序列对模型来说最容易, 应该让模型自己去发现。

### 17. DeepSeek-R1 [02:27:47](https://youtu.be/7xTGNNLPyMI?t=8867)
- 公开论文第一次展示了 RL 对 LLM 的大效果: 训练中 AIME 数学题的准确率不断上升。
- 回答越来越长, 自己学会了"Wait, let me re-check..."式的反思, 也就是**思维链 (chain of thought)** 自然涌现, 没人教过。
- 这类叫 **thinking / reasoning 模型**: OpenAI 的 o1, o3-mini 是, GPT-4o 主要是 SFT 模型; Google AI Studio 里的 Gemini 2.0 Flash Thinking Experimental 也是。
- DeepSeek-R1 权重开放, 可以在 chat.deepseek.com 或 together.ai 上用。

### 18. AlphaGo [02:42:07](https://youtu.be/7xTGNNLPyMI?t=9727)
- 只模仿人类棋手, 水平会卡在人类上限; 用 RL 自己下, 可以超过人类。
- **第 37 手 (Move 37)**: 对李世石时下出的一步人类几乎不会下的棋, 后来证明是妙手。
- 启示: LLM 的 RL 将来也可能发现人类想不到的思考方式。

### 19. 基于人类反馈的强化学习 (RLHF) [02:48:26](https://youtu.be/7xTGNNLPyMI?t=10106)
- 写笑话、写诗这类**无法自动判对错**的任务, 不能直接做 RL。
- 办法: 让人类给几个回答**排序**, 用这些数据训练一个**奖励模型 (reward model)** 来模拟人类的打分, 再拿它做 RL。
- 优点: 排序比亲手写好答案容易, 模型效果确实变好。
- 缺点: 奖励模型可以被"钻空子", 训久了模型会找到骗高分的怪输出 (比如 "the the the ...")。所以只能训几百步就停。
- 结论: RLHF 名字里有 RL, 但更像一次微调, 不是能无限练下去的真正 RL。

---

## 第四部分: 展望与实用建议

### 20. 未来会有什么 [03:09:39](https://youtu.be/7xTGNNLPyMI?t=11379)
- **多模态**: 音频、图像也切成 token, 用同一套方法处理。
- **Agent**: 能长时间连续完成任务, 人类负责监督和汇报验收 (类似工厂里的"人机比")。
- 无处不在、嵌入到各种工具里; 能直接操作电脑 (键盘鼠标)。
- 还有很多研究问题, 比如推理时也能更新参数 (test-time training)。

### 21. 怎么跟进 LLM 的进展 [03:15:15](https://youtu.be/7xTGNNLPyMI?t=11715)
- **LM Arena**: 人类盲评的模型排行榜。
- **AI News** newsletter: 每天汇总, 内容很全。
- X (Twitter) 上关注业内的人。

### 22. 在哪里用 LLM [03:18:34](https://youtu.be/7xTGNNLPyMI?t=11914)
- 闭源模型: 去各家的网站 (ChatGPT, Gemini 等)。
- 开放权重模型: together.ai 等推理服务商。
- base model: Hyperbolic。
- 在自己电脑上跑小模型 (蒸馏或量化过的): LM Studio。

### 23. 总结 [03:21:46](https://youtu.be/7xTGNNLPyMI?t=12106)
- 回顾三个阶段: 预训练 -> SFT -> RL。
- 把 LLM 当作很强但会出错的工具: 用它找灵感、写初稿, 但要自己检查结果, 对自己的工作负责。
