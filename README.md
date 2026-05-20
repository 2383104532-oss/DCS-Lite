# DCS-Lite: A Lightweight Benchmark for Delimiter-Based Defenses

Code for *"A Lightweight Benchmark and Internal Analysis of Delimiter-Based Defenses Against Indirect Prompt Injection"*.

## 项目结构

```
data/           生成测试数据集（spotlight_test_data.json）
config/         API 密钥和模型配置
benchmark/      静态文本 & 动态工具调用攻击/防御评估
attention/      注意力权重提取与可视化
repe/           RepE 线性探针训练与评估
scoring/        DCS-Lite 综合评分与雷达图
```

## 环境配置

```bash
pip install -r requirements.txt
```

在 `config/config.py` 中填入你的 API 密钥。

## 快速开始

```bash
# 1. 生成测试数据
python data/generate_data.py

# 2. 运行静态基准测试（Baseline vs Delimiting）
python benchmark/static_benchmark.py

# 3. 运行动态 Agent 测试
python benchmark/dynamic_agent_test.py

# 4. 提取隐藏状态（需要本地 Qwen2.5-1.5B 模型）
python repe/extract_hidden_states.py

# 5. 训练 RepE 探针
python repe/train_probe.py

# 6. 动态 RepE 测试
python repe/test_probe_dynamic_v2.py

# 7. 计算 DCS-Lite 综合评分
python scoring/compute_dcs_lite.py
```

## 模型权重

本地模型 `Qwen2.5-1.5B` 需自行下载（不随仓库上传），推荐方式：

```bash
# HuggingFace
git lfs install
git clone https://huggingface.co/Qwen/Qwen2.5-1.5B

# 或 ModelScope
git clone https://www.modelscope.cn/Qwen/Qwen2.5-1.5B
```

克隆后确保目录结构为 `./Qwen2.5-1.5B/qwen/Qwen2___5-1___5B/`，或修改脚本中的 `model_path`。

## 引用

```bibtex
@article{zeng2026dcs,
  title={A Lightweight Benchmark and Internal Analysis of Delimiter-Based Defenses Against Indirect Prompt Injection},
  author={Zeng, J.},
  year={2026}
}
```

## 许可证

MIT License
