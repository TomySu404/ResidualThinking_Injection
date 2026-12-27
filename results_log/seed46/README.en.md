**EN** / [CH](README.md) · [Project overview](../../README.en.md)

# Seed 46 · Reproduction results and logs

We ran 23 paired experiments in the new environment. Each row compares baseline (`base`) and RTI (`ours`) accuracy for one model on one benchmark. The change is RTI accuracy minus baseline accuracy in percentage points.

All runs used engine seed 46, with no separate sampling seed. Select a score to view the run summary. In the same directory, `scores.jsonl` lists the zero-based row index, correctness, and output token count in the original order. The sanitized run log is in `run.log`.

|Benchmark|Model|Questions|Base (%)|RTI (%)|Change (pp)|α|Max tokens|
|---|---|---:|---:|---:|---:|---:|---:|
|HumanEval|GLM4-9B|164|[67.68](humaneval/GLM4-9B/base/batch_output.summary.json)|[67.07](humaneval/GLM4-9B/ours/batch_output.summary.json)|-0.61|0.5|8192|
|HumanEval|Llama3.1-8B|164|[59.15](humaneval/Llama3.1-8B/base/batch_output.summary.json)|[61.59](humaneval/Llama3.1-8B/ours/batch_output.summary.json)|+2.44|0.5|8192|
|HumanEval|Llama3.2-3B|164|[48.17](humaneval/Llama3.2-3B/base/batch_output.summary.json)|[51.83](humaneval/Llama3.2-3B/ours/batch_output.summary.json)|+3.66|0.5|8192|
|HumanEval|Qwen3-4B|164|[81.71](humaneval/Qwen3-4B/base/batch_output.summary.json)|[87.20](humaneval/Qwen3-4B/ours/batch_output.summary.json)|+5.49|0.5|8192|
|HumanEval|Qwen3-8B|164|[85.98](humaneval/Qwen3-8B/base/batch_output.summary.json)|[87.20](humaneval/Qwen3-8B/ours/batch_output.summary.json)|+1.22|0.5|8192|
|HumanEval|Qwen3.5-27B|164|[90.24](humaneval/Qwen3.5-27B/base/batch_output.summary.json)|[91.46](humaneval/Qwen3.5-27B/ours/batch_output.summary.json)|+1.22|0.5|8192|
|HumanEval|Qwen3.5-35B|164|[95.73](humaneval/Qwen3.5-35B/base/batch_output.summary.json)|[95.73](humaneval/Qwen3.5-35B/ours/batch_output.summary.json)|+0.00|0.5|8192|
|IFEval|GLM4-9B|541|[66.73](ifeval/GLM4-9B/base/batch_output.summary.json)|[69.32](ifeval/GLM4-9B/ours/batch_output.summary.json)|+2.59|0.03|4096|
|IFEval|Llama3.1-8B|541|[72.27](ifeval/Llama3.1-8B/base/batch_output.summary.json)|[71.35](ifeval/Llama3.1-8B/ours/batch_output.summary.json)|-0.92|0.03|4096|
|IFEval|Llama3.2-3B|541|[66.36](ifeval/Llama3.2-3B/base/batch_output.summary.json)|[69.69](ifeval/Llama3.2-3B/ours/batch_output.summary.json)|+3.33|0.03|4096|
|IFEval|Qwen3-0.6B|441|[60.77](ifeval/Qwen3-0.6B/base/batch_output.summary.json)|[61.68](ifeval/Qwen3-0.6B/ours/batch_output.summary.json)|+0.91|0.03|4096|
|IFEval|Qwen3-4B|441|[77.78](ifeval/Qwen3-4B/base/batch_output.summary.json)|[79.82](ifeval/Qwen3-4B/ours/batch_output.summary.json)|+2.04|0.03|4096|
|IFEval|Qwen3-8B|441|[82.54](ifeval/Qwen3-8B/base/batch_output.summary.json)|[80.27](ifeval/Qwen3-8B/ours/batch_output.summary.json)|-2.27|0.03|4096|
|IFEval|Qwen3.5-27B|441|[84.13](ifeval/Qwen3.5-27B/base/batch_output.summary.json)|[84.81](ifeval/Qwen3.5-27B/ours/batch_output.summary.json)|+0.68|0.03|4096|
|IFEval|Qwen3.5-35B|441|[81.18](ifeval/Qwen3.5-35B/base/batch_output.summary.json)|[84.81](ifeval/Qwen3.5-35B/ours/batch_output.summary.json)|+3.63|0.03|4096|
|MATH500|GLM4-9B|400|[50.50](math500/GLM4-9B/base/batch_output.summary.json)|[48.75](math500/GLM4-9B/ours/batch_output.summary.json)|-1.75|0.8|8192|
|MATH500|Llama3.1-8B|400|[45.25](math500/Llama3.1-8B/base/batch_output.summary.json)|[46.75](math500/Llama3.1-8B/ours/batch_output.summary.json)|+1.50|0.02|8192|
|MATH500|Llama3.2-3B|400|[44.50](math500/Llama3.2-3B/base/batch_output.summary.json)|[45.50](math500/Llama3.2-3B/ours/batch_output.summary.json)|+1.00|0.8|8192|
|MATH500|Qwen3-0.6B|400|[66.50](math500/Qwen3-0.6B/base/batch_output.summary.json)|[68.00](math500/Qwen3-0.6B/ours/batch_output.summary.json)|+1.50|0.03|8192|
|MATH500|Qwen3-4B|400|[86.25](math500/Qwen3-4B/base/batch_output.summary.json)|[87.25](math500/Qwen3-4B/ours/batch_output.summary.json)|+1.00|0.8|8192|
|MATH500|Qwen3-8B|400|[83.75](math500/Qwen3-8B/base/batch_output.summary.json)|[85.50](math500/Qwen3-8B/ours/batch_output.summary.json)|+1.75|1.0|8192|
|MBPP|Qwen3.5-27B|257|[91.83](mbpp/Qwen3.5-27B/base/batch_output.summary.json)|[94.94](mbpp/Qwen3.5-27B/ours/batch_output.summary.json)|+3.11|0.5|4096|
|MBPP|Qwen3.5-35B|257|[91.83](mbpp/Qwen3.5-35B/base/batch_output.summary.json)|[93.39](mbpp/Qwen3.5-35B/ours/batch_output.summary.json)|+1.56|0.02|4096|
