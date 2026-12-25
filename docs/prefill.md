# 独立 Prefill 接口与计分

客户端发送完整输入，服务端为前缀准备历史 KV，只计算未命中的部分。客户端不发送前缀预热请求。

## 负载

[公共负载](../workloads/prefill.json)覆盖 8k、32k、128k、256k、512k、1M 六档输入长度。每档分别测无前缀、目标前缀占 99%、固定 4000 个 token 后缀三种情况。

- N 为输入长度 `prompt_tokens`，P 为目标前缀长度 `num_prefix_tokens`，标称后缀长度 S = N − P。
- C 为目标并发 `concurrency`。客户端维持最多 2C 条在途请求，便于服务端按目标并发 C 满载执行。每收完一条就补发一条，直到发满 16C 条。

例如 N = 128000、P = 124000、C = 4 时，客户端发 64 条请求，同时最多 8 条在途。

## 运行测速

在 `go.mod` 所在目录运行已构建的客户端。以下示例使用公共负载，服务端使用 8 张卡。

```bash
./batched-benchmark prefill -endpoint http://127.0.0.1:8000/v1/completions \
  -workload workloads/prefill.json -num-gpus 8 -out prefill-run
```

按实际部署修改 `-endpoint` 和 `-num-gpus`，每次用 `-out` 指定新目录。自定义负载须满足 `num_request = 16 × concurrency`。

## 请求

每条请求向 `/v1/completions` 提交完整的 N 个随机 Token ID。以 P = 4、S = 3、C = 2 为例。

```http
POST /v1/completions HTTP/1.1
Content-Type: application/json
X-Benchmark-Prefix-Length: 4
X-Benchmark-Concurrency: 2

{"prompt":[1001,1002,1003,1004,1010,1011,1012],"max_tokens":1,"stream":false}
```

- `X-Benchmark-Prefix-Length` 指定目标前缀长度 P。服务端按 [GPU KV Cache 管理](server.md#3-gpu-kv-cache-管理)要求准备历史 KV，直接模拟前缀缓存命中，无需预热前缀或按输入内容匹配前缀。P = 0 时无前缀命中，服务端计算完整输入。
- `X-Benchmark-Concurrency` 提供目标并发 C，服务端可根据此提示调整调度策略以尽量达到满载。

## 响应

完成剩余输入的计算和 KV 写入后返回 HTTP 200。按实际命中量填写 `cached_tokens`，零命中时也须显式返回 0。

```json
{"usage":{"prompt_tokens":7,"prompt_tokens_details":{"cached_tokens":4}}}
```

每条响应须满足 `prompt_tokens = N` 和 `0 ≤ cached_tokens ≤ P`。请在服务端核对实际计算的输入长度为 `N − cached_tokens`。若最后一个输入 token 留给 Decode，允许少算一个。

## 测速口径

Prefill 测速的核心指标为 uncached token 吞吐（`prefill_tps`），每条请求按标称后缀长度 S 计入吞吐。

客户端提前准备好全部请求数据，从发起第一条 HTTP 请求到收完最后一条响应计时。每个测试点共发送 16C 条请求，以降低启动和收尾阶段对测速结果的影响。

```text
prefill_tps         = 16 × C × S / elapsed_seconds
prefill_tps_per_gpu = prefill_tps / num_gpus
```

上例中 128k 输入的测试点按 64 × 4000 = 256000 个 token 计分。若某条请求因为对齐限制等原因仅命中 123904 个 token，额外 96 个 token 的计算耗时计入总时间，分子仍保持不变。

## 测速结果

`summary.jsonl` 每行对应一个测试点，主要包含以下指标。

| 字段 | 含义 |
| --- | --- |
| `prefill_tps` | 总吞吐（token/s） |
| `prefill_tps_per_gpu` | 单卡吞吐（token/s/GPU） |
| `elapsed_ns` | 测速总耗时（纳秒） |

每行还记录负载参数和各请求的相对起止时间、缓存命中量，便于复核结果。

任一请求失败、响应计数缺失或不符时，该测试点记为 `valid=false`，吞吐为 `null`，失败原因见 `reason`。
