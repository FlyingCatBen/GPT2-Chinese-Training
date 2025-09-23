# GPT2-Chinese-Training

本项目为 Fudan AI Design:1H 2025 课程 Entrance Exam 作业。根据要求，本项目使用开源预训练模型GPT2-Chinese，将网络小说《超神机械师》作为训练集进行中文文本训练，并生成10句以上的连续文本。

## 1. 文件结构说明

```
├── .git/                     # Git版本控制目录
├── .gitignore                # Git忽略配置文件
├── cache/                    # 存放词表文件和生成脚本
│   ├── make_vocab.py         # 从原始数据生成词表的脚本
│   ├── vocab.txt             # 预训练的通用词表
│   └── ...                   # 其他不同大小或类型的词表
├── config/                   # 存放模型配置文件
│   ├── model_config.json     # 标准GPT2模型配置
│   ├── model_config_small.json # 小型GPT2模型配置
│   └── model_config_test.json  # 用于测试的微型模型配置
├── data/                     # (需要自行创建) 存放训练数据
│   └── train.json            # 原始训练数据
├── model/                    # (训练后生成) 存放训练好的模型文件
├── mnt/                      # 存放生成的文本
├── scripts/                  # 存放执行训练和生成的shell脚本
│   ├── generate.sh           # 文本生成脚本
│   └── train.sh              # 模型训练脚本
├── tokenizations/            # 存放分词器相关的代码和文件
│   ├── tokenization_bert.py          # 基于BERT的字符级分词器
│   └── tokenization_bert_word_level.py # 基于BERT的词语级分词器
├── eval.py                   # 评估模型性能的脚本
├── generate.py               # 使用训练好的模型生成文本的脚本
├── generate_texts.py         # 根据指定标题批量生成文本的脚本
├── LICENSE                   # 项目许可证
├── README.md                 # 项目说明文件
├── requirements.txt          # 项目依赖的Python包
├── train.py                  # 主要的模型训练脚本
├── train_single.py           # 用于训练单个大型文本文件的脚本
└── train.json                # 训练数据示例文件
```

## 2. 模型参数含义

模型的核心参数在 `config/` 目录下的 `.json` 文件中定义。

- **`model_config.json` (标准模型)**
- **`model_config_small.json` (小型模型)**
- **`model_config_test.json` (测试模型)**

这些配置文件中的关键参数如下：

| 参数 | 含义 |
| :--- | :--- |
| `initializer_range` | 初始化所有权重矩阵时使用的 truncated_normal_initializer 的标准差。 |
| `layer_norm_epsilon`| 层归一化（Layer Normalization）中为了防止除以零而添加的一个小值。 |
| `n_ctx` | 模型能够处理的最大序列长度（上下文窗口大小）。 |
| `n_embd` | 词嵌入（Embedding）的维度。 |
| `n_head` | Transformer模型中多头注意力机制的头数。 |
| `n_layer` | Transformer模型中的层数（Encoder/Decoder Block的数量）。 |
| `n_positions` | 模型位置编码的最大长度，通常与 `n_ctx` 相同。 |
| `vocab_size` | 词表的大小，即模型能识别的不同词（Token）的数量。 |

## 3. 数据集要求

训练数据需要放在 `data/` 目录下（如果目录不存在，请手动创建），并命名为 `train.json`。

`train.json` 文件应包含一个JSON数组，数组中的每个元素是一个字符串，代表一篇文章或一个独立的文本段落。

**格式示例 (`data/train.json`):**
```json
[
    "这是第一篇文章的完整内容。",
    "这是第二篇文章的完整内容，可以包含多行。",
    "这是第三篇文章的正文部分。"
]
```
训练脚本 `train.py` 会自动处理这些文本，在换行处添加 `[SEP]` 标记，并在文章之间添加 `[CLS]` 标记。

经测试，文本量需在500万字以上。低于100万字训练效果较差。

## 4. 使用方法

### 4.1 模型训练 (`train.py`)

训练过程分为两步：数据预处理和模型训练。

**步骤1：数据预处理**

首先，需要将 `train.json` 中的原始文本转换为模型可以处理的tokenized格式。执行以下命令：

```bash
python train.py \
  --model_config config/model_config_small.json \
  --tokenizer_path cache/vocab_small.txt \
  --raw_data_path data/train.json \
  --tokenized_data_path data/tokenized/ \
  --raw
```
该命令会读取 `data/train.json`，将其处理后存放到 `data/tokenized/` 目录下。

**步骤2：开始训练**

数据准备好后，移除 `--raw` 参数并执行训练：

```bash
python train.py \
  --model_config config/model_config_small.json \
  --tokenizer_path cache/vocab_small.txt \
  --tokenized_data_path data/tokenized/ \
  --epochs 30 \
  --batch_size 8 \
  --output_dir model/ \
  --device 0,1,2,3
```

**`train.py` 常用参数说明:**

| 参数 | 说明 |
| :--- | :--- |
| `--raw` | 标志参数，表示需要进行数据预处理。 |
| `--model_config` | 指定模型配置文件路径。 |
| `--tokenizer_path` | 指定词表文件路径。 |
| `--raw_data_path` | 原始训练数据 (`.json`) 的路径。 |
| `--tokenized_data_path` | 存放预处理后数据的目录。 |
| `--epochs` | 训练的总轮数。 |
| `--batch_size` | 每个批次的样本数量。 |
| `--lr` | 学习率。 |
| `--output_dir` | 存放训练好的模型的目录。 |
| `--device` | 指定使用的GPU设备号，用逗号分隔。 |
| `--pretrained_model` | 如果想在已有模型基础上继续训练，指定该模型路径。 |
| `--segment` | 使用基于词的分词方式（需要`thulac`库）。 |

### 4.2 文本生成 (`generate.py`)

训练完成后，可以使用 `generate.py` 脚本来生成文本。

**使用示例:**

```bash
python generate.py \
  --model_path model/final_model \
  --tokenizer_path cache/vocab_small.txt \
  --prefix "故事的开头是" \
  --length 300 \
  --temperature 1.0 \
  --topk 8
```

**`generate.py` 常用参数说明:**

| 参数 | 说明 |
| :--- | :--- |
| `--model_path` | 指定训练好的模型所在的目录。 |
| `--tokenizer_path` | 指定与训练时所用词表相同的路径。 |
| `--prefix` | 提供给模型的初始文本（前缀），模型将基于此继续生成。 |
| `--length` | 指定生成文本的总长度（包括前缀）。 |
| `--nsamples` | 指定生成多少个不同的样本。 |
| `--temperature` | 控制生成文本的随机性。值越高，文本越随机、越有创造性；值越低，文本越确定、越保守。 |
| `--topk` | 在每一步生成时，从概率最高的k个词中进行采样。 |
| `--topp` | （Nucleus Sampling）在每一步生成时，从累积概率超过p的最小词集中进行采样。 |
| `--repetition_penalty` | 重复惩罚系数，用于降低模型生成重复内容的概率。大于1的值会惩罚重复。


## 5.生成结果

以下是以《超神机械师》为训练语料，使用 `generate.py` 生成的文本样本（前缀为“又是轰的一声”）：

```
又是轰的一声逼，一道道道光炮轰然射出，留下一道道道道裂痕迹。
砰砰砰！！！
下一刻，几乎无形的能量冲击波在四周环形成一片黑烟，一大堆黑烟与碎片，被击穿，在空中不断震荡，只能看上去只有一个人形，不断吞噬。
“这是什么招牌？”
韩萧心有余悸，不知道这是什么意思，这个黑黝黝的机体猛地展开，迅速合拢，变成一面金色的黑色圆盘，从外层空间飞出，将这团金属球体内部分裂开。
“这是什么情况！”
下一秒，韩萧就感受到了一股特殊的压力，立即操控这个能力，让自己的身体化作了一股压迫感，下一刻，机甲的肌肉猛然一震，发动自动细胞产生了一个大幅度的变化，发现自己的身体不仅不受控制，而且体内的细胞也在被自己变成了一层薄弱的金属质，让人变成了不同的形状。
嗡嗡隆！
只见一股强烈的能量冲击波骤然爆发，韩萧的能量波动再度提升，体内的气力再度提升，一次冲击波扩散，整个人像是被一层巨大的机械零件被炸得千疮百孔。
韩萧的身体也受到了冲击，面板提示出了提示，提示他对这种状态的提示：
[你的【械力·无尽蓄势】进行机械技能，你的力量与你的气力属性+15%，你获得150点自由属性点，160%，你获得185点自由属性点，25%的生命值]
[你获得【械力场域】！]
[你获得200点智力，神秘+500]
[你获得新职业【机械亲和】]
[你获得新职业【械神座机械师】！]
[你领悟技能【机械神教之匙】！]
[你领悟技能【机械神灵·机械师】！]
```