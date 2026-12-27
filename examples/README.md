# 运行示例与批量评测

从仓库根目录运行。先按[安装说明](../README.md#安装与评测)配置环境，准备模型和数据。

| 用途 | 入口 |
| --- | --- |
| 单次生成 | [run_example.py](run_example.py) |
| 自定义批量评测 | [run_batch.py](run_batch.py) |
| 按任务和模型批跑 | [run_batch_flex.sh](run_batch_flex.sh) 和 [presets/](presets/) |
| 多次采样与 pass@k | [run_passk.py](run_passk.py) |
| 在开发集选择 α，再评测测试集 | [run_auto_alpha.sh](run_auto_alpha.sh) |
| 复用 MATH500 选出的 α 评测 AIME | [run_aime.sh](run_aime.sh) |
| 编辑脚本参数启动单次生成、批跑或参数扫描 | [scripts/](scripts/) |

## 使用预设

```bash
# 查看预设和选项
bash examples/run_batch_flex.sh --list
bash examples/run_batch_flex.sh --help

# 先打印命令，检查模型路径、输入文件和参数
bash examples/run_batch_flex.sh math500/qwen --dry-run

# 按预设依次运行 RTI 和基线
bash examples/run_batch_flex.sh math500/qwen

# 指定单个模型，只运行基线，限制为 10 题
bash examples/run_batch_flex.sh math500/qwen -m ./models/Qwen3-4B --baseline --limit 10
```

预设位于 `presets/<任务>/<配置>.conf`。其中 `DATA` 指定输入文件，`RUNS` 每行依次填写模型路径、架构、输出目录名和基线标记（0 为 RTI，1 为基线）。配置由 Bash 读取，请仅使用可信文件。

默认预设为 `math500/qwen_single`，对一个模型运行 RTI 和基线。使用 `--baseline` 或 `--no-baseline` 可筛选运行方式。传入 `-m` 后只运行指定模型一次，默认启用 RTI。批跑结果写入 `output/<数据集>/<模型>/ours/` 或 `base/` 下的时间戳目录。预设参数可编辑，核对已发布的实验请查阅[各次运行摘要](../results_log/seed46/README.md)。

## 旧脚本迁移

原来的 `run_batch_flex_*.sh` 统一改用 `bash examples/run_batch_flex.sh <任务>/<配置>`。例如 `run_batch_flex_math_qwen.sh` 对应 `math500/qwen`。原 `math_llama` 加载 AIME 数据，现用 `aime/llama`。原 `math_mbpp` 和 `mbpp_llama` 配置相同，合并为 `mbpp/llama`。

**HumanEval 和 MBPP 评测会执行生成的代码。** 请使用断网、无凭据和敏感文件的一次性隔离环境。
