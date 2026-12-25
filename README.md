# Prefill 与 Decode 独立测速

**特别注意：本工具并非开箱即用，测速前需要推理引擎做一些适配，详见[服务端要求](docs/server.md)**

本工具通过 `/v1/completions` 分别测试推理服务处理输入（Prefill）和生成输出（Decode）的性能，主要看单卡吞吐和单条请求的生成速度。

测速前请完成模型预热。使用 Agent 接入时先读 [AGENTS.md](AGENTS.md)。输入和输出长度均按 token 数计算，1k = 1000，1M = 1000000。

## 构建客户端

在 `go.mod` 所在目录用 Go 1.22 或更新版本构建客户端。

```bash
go build -trimpath -buildvcs=false -o batched-benchmark ./cmd/benchmark
```

运行方式、接口约定和测速口径见 [Prefill 测速](docs/prefill.md) 和 [Decode 测速](docs/decode.md)。

## 通用参数

- `-endpoint` 必填，指定完整的 Completions URL。客户端直连服务，忽略代理环境变量。
- `-num-gpus` 必填。GPU 泛指 GPU、NPU、TPU 等硬件加速器。填写该阶段实际参与推理的物理设备总数，覆盖所有节点和并行实例。
- `-workload` 指定 JSON 负载文件。客户端按顺序运行全部测试点，试跑时可选取少量测试点组成新的 JSON 数组。
- `-out` 必填，每次指定一个新的结果目录。
- 默认省略 `model`。需要模型名或鉴权时，可追加 `-model my-model -header "Authorization: Bearer $TOKEN"`。`-header` 可重复指定。

## 查看成绩

`summary.jsonl` 每行对应一个测试点。先看 `valid`，无效点的吞吐为 `null`，原因见 `reason`。在相同设备型号、精度和负载下比较以下指标，TPS 表示每秒处理的 token 数。

| 指标 | 含义 |
| --- | --- |
| `prefill_tps_per_gpu` | Prefill 单卡吞吐 |
| `decode_tps_per_gpu` | Decode 单卡吞吐 |
| `tps_per_request` | Decode 单条请求的平均生成速度 |
