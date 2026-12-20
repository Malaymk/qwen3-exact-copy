# 来源与改动

- 任务原型来自 [Bojie Li 等维护的 ai-agent-book / exact-copy-sft](https://github.com/bojieli/ai-agent-book/tree/dbc046eb896ac4e39aa19c7774c8bf49583b89a6/chapter8/exact-copy-sft)。旧格式合成训练集及测试集来自该任务的复现实验，保留原始 JSONL 字段。随附[上游 Apache 2.0 许可文本](UPSTREAM-LICENSE.txt)，仅对应上游材料。
- 此实验扩展了目标位置、近似干扰、多行布局和不可见字符类型。[合成器](../copylab/synthetic.py) 从实验工具中提取，保留随机种子与候选构造规则。用于检索后按标记转录的模拟，未采集企业文档。
- [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) 独立下载。基础权重与本地训练的 LoRA 均未随仓库分发。
- 本仓库针对历史实验整理了跨环境的训练入口和离线复算脚本。历史输出只保留样本 ID 和必要的预测、奖励、训练统计，未包含机器目录、完整终端日志、凭据或面试资料。
