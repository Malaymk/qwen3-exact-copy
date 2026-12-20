# 复现协议与证据范围

[返回首页](../README.md) · [历史环境和选模记录](../evidence/run.json) · [数据说明](SOURCES.md)

## 1　训练和评测各用哪些样本

用三个候选片段模拟工具返回值。标签后的第一个等号和分隔符前的换行用于定位边界。若值末尾本身带换行，必须原样保留。所有文本均为合成样本。测试模型在指定标记下保留字节的能力，不覆盖检索质量、证据选择或业务问答正确率。

| 挑战集 | 生成种子 | 数量 | 用途 |
|---|---:|---:|---|
| train | 64117 | 1,024 | 同一题面用于有标准答案的 SFT 和在线 GRPO |
| validation | 64217 | 1,024 | 固定分层抽 256 题选模，完整验证集用于诊断 |
| test | 64317 | 1,024 | 早期已看过的对照集，排除在主结果外 |
| blind | 64517 | 1,024 | 第四轮先确定权重和续训决策，再评测 |

各划分中，目标在末位和非末位各占一半，普通和近似干扰各占一半，单行与多行各占一半。每格含 8 种文本形态。近似干扰只改动 1–2 个字符。生成器按来源家族隔离数据，跨划分共 4,096 个家族和 12,288 个不同候选值。旧格式集另计，来自复现归档。

历史盲测现在已随生成器公开。改动配方后若继续调参，应另行封存新题。单次训练只能说明这次配置的表现。

## 2　字节级匹配为何需要检查分词器

例如 `e` 加组合重音符的 UTF-8 是 `65 cc 81`，预组字符 é 是 `c3 a9`。它们外观相同，经过 NFC 归一化后区分信息会丢失。第四轮所有路线在内存中关闭同一分词器的 normalizer，包括原模型。评测前不对答案做 strip 或 Unicode 归一化。不要用默认解码配置复算这里的基线。

```bash
python -c "import unicodedata as u; x='e\\u0301'; print(x.encode().hex(), u.normalize('NFC', x).encode().hex())"
```

## 3　单卡复现实验

使用 Linux、Python 3.11、BF16 GPU。历史实验为 RTX PRO 6000 Blackwell Server Edition，PyTorch 2.8.0+cu128。下列示例在仓库根目录执行，按本机驱动选用匹配的 PyTorch 版本。历史环境参见 run.json。首次下载需要网络和足够磁盘空间。CPU 复算无需以下安装。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
export MODEL=models/Qwen3-8B
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir "$MODEL"
```

先训练单阶段 B。如需比较旧任务保留，再训练 C 和 G。输出目录必须为新目录。每轮保存 LoRA 权重，挑战集选模用 256 题的严格匹配数，平分取较早轮次。旧格式阶段固定取第 2 轮。

```bash
python -m copylab.sft challenge --model "$MODEL" --out runs/B
python -m copylab.sft legacy --model "$MODEL" --out runs/C
python -m copylab.sft challenge --model "$MODEL" --adapter runs/C/epoch-2 --out runs/G
```

冻结选择后再运行评测。每个模型的 1,024 条新题与 256 条旧题输出分文件保存。评测指令不训练模型。

```bash
python -m copylab.sft evaluate --model "$MODEL" --out runs/eval-A
for route in B G; do
    epoch=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "runs/$route/selection.json")
    python -m copylab.sft evaluate --model "$MODEL" --adapter "runs/$route/epoch-$epoch" --out "runs/eval-$route"
done
```

每阶段 1,024 题 × 2 轮，微批 2、梯度累积 4、共 256 步。LoRA 覆盖注意力与 MLP 的七个投影层，秩 16、alpha 32、dropout 0.05，可训练参数 43,646,976。AdamW 学习率 1e-4、权重衰减 0.01、梯度裁剪 1.0、种子 719。仅监督回答及 EOS，提示词与右侧补齐标签设为 -100。总长度超过 768 则停止。G 继续训练 C 的同一适配器，重建优化器。两阶段用过额外旧数据和计算量，不能只把差异归因于训练顺序。

推理禁用思考模式，批量 16，贪心生成至多 256 个新 token，在 151645 或 151643 处停止。历史评测还检查了每步最高分 token。精简入口复用同一生成配置，未包含历史调度器及逐步断言。设备、库与浮点计算的差异均可能影响生成。

## 4　GRPO 对照与续训判断

D 从原模型开始，F 从 C 开始。每题采样 4 次，逐字正确得 1，否则得 0。使用组内标准化优势、零 KL 系数，温度 0.7、top-p 0.95、top-k 0，学习率 5e-6，256 步。SFT 和 GRPO 的训练题面与起点可以配对，监督信息和生成成本不同。

E 原计划从 B 出发。完整验证集为 1,022/1,024，但两批训练探针的 256 组回答均为全对，每组优势均为零，因此没有开始 E。结论只适用于本次采样，不能推断继续强化学习的收益为零。仓库提供 D、F 的历史输出和 E 的两批探针复算，GPU 重训入口覆盖 SFT。

## 5　证据索引

- [blind.jsonl](../evidence/blind.jsonl) 和 [legacy_test.jsonl](../evidence/legacy_test.jsonl) 按 ID 保留六路解码文本。JSON 转义仅影响存储，读取后再比较字节。
- [primary.jsonl](../evidence/primary.jsonl) 与 [confirm.jsonl](../evidence/confirm.jsonl) 保存各 128 个四回答组。复算时重新比对标准答案。
- [B_steps.jsonl](../evidence/B_steps.jsonl) 与 [G_steps.jsonl](../evidence/G_steps.jsonl) 为实际训练的逐步损失与梯度范数。历史权重指纹见 run.json，仓库不含模型。
