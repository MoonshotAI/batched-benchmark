# 独立 Decode 接口与计分

独立测试 Decode 时，客户端仍发送完整的 N 个输入 token。服务端为前 N−1 个位置准备历史 KV 缓存，跳过这部分输入的 Prefill，只用最后一个输入 token 启动生成，再通过 SSE 流式返回输出。

## 负载

每条请求固定输出 **4096 个 token**。填写 `capacity.json` 时，按每条请求独立占用 KV 估算最大并发，考虑输出增长、投机解码开销（如有）、其他状态和框架限制。

每个支持的上下文长度都测上限以内的 2 的幂及上限本身。例如，某个输入长度的并发上限为 100 时，最后两档并发为 64、100。不同容量表生成的同一编号可能对应不同测试点，比较时应匹配上下文长度、输出长度和并发。

每点只发送一轮请求，要求 `num_request = concurrency = C`。

## 运行测速

在 `go.mod` 所在目录运行已构建的客户端。首次运行时先复制[容量模板](../workloads/capacity.json)。

```bash
cp workloads/capacity.json capacity.json
```

将 `capacity.json` 中各输入长度的 `max_concurrency` 改为服务端能持续支持的最大并发数。六个长度都要填，不支持的填 0。然后生成负载并测速。

```bash
./batched-benchmark generate-decode -capacity capacity.json > decode.json
./batched-benchmark decode -endpoint http://127.0.0.1:8000/v1/completions \
  -workload decode.json -num-gpus 8 -spec-n 0 -out decode-run
```

按实际部署修改 `-endpoint` 和 `-num-gpus`，每次用 `-out` 指定新目录。示例使用 8 张卡，未启用投机解码。

客户端必填 `-spec-n`。未启用[投机解码](server.md#6-投机解码)时填 0。启用时，在服务端设置每轮候选 token 数并模拟 100% 接受率，`-spec-n` 填相同的候选 token 数。客户端只记录该值，不随请求发送。

## 请求

客户端为每条请求生成独立的完整输入，预先序列化后同时发出。为便于展示，以下请求和响应均缩短了输入和输出。

```http
POST /v1/completions HTTP/1.1
Content-Type: application/json
Accept: text/event-stream

{"prompt":[1001,27531,8092,1000],"max_tokens":5,"ignore_eos":true,"stream":true,"return_token_ids":true}
```

- `prompt` 包含 N 个整数 Token ID，N 等于负载中的 `prompt_tokens`。输入由测试点在负载文件中的顺序和请求编号确定，ID 范围为 `[1000, 32000)`，最后一个 Token ID 固定为 1000。
- `max_tokens` 取负载中的 `output_tokens`。服务端忽略 EOS，生成指定数量的 token。
- `return_token_ids` 要求逐帧返回新增的输出 ID。建议服务端省略首帧的 `prompt_token_ids`，避免长输入回传占用带宽和内存。客户端不请求 usage，也不把回传的输入 ID 计入输出。

请在客户端为同一测试点的所有序列化请求体预留足够的内存。

## 历史状态初始化

服务端从 `N = len(prompt)` 得到输入长度，无需额外的长度字段或请求头。请逐请求核实首步计算只处理 `prompt[N-1]`，并使用前 N−1 个位置的历史 KV。执行完整 Prefill 或忽略历史都不符合独立 Decode 的计分要求。

按[服务端要求](server.md#3-gpu-kv-cache-管理)初始化历史状态并隔离并发请求。若模型采用动态稀疏注意力，每次生成都须按模型规则打分、选择并访问相应的 KV。

## 响应

返回 HTTP 200，`Content-Type: text/event-stream`。每个事件以空行结束。以下示例分两帧返回 5 个 token。

```text
data: {"choices":[{"index":0,"token_ids":[42,43,44,45]}]}

data: {"choices":[{"index":0,"token_ids":[46]}]}

data: [DONE]

```

- 每个生成事件只有一个 choice，`index=0`。`choices[0].token_ids` 只放本帧新增的 ID。示例中两帧分别计 4 和 1，客户端累计得到 5。输入 ID、文本和 usage 均不参与计数。
- 及时发送每轮输出，关闭中间层缓冲。无输出时可发空 ID 数组，`choices: []` 的附加信息帧不计分。仅返回文本或累计用量无法计分。
- 收齐指定数量的输出 ID 后，若另发空文本结束帧（`finish_reason` 为 `length` 或 `stop`），可省略 `token_ids` 或设为 `null`。最后仍须发送 `[DONE]` 并结束 HTTP 响应体。
- 连接及单次读取的超时时间为 3600 秒。不跟随重定向。HTTP 错误、流中断、输出长度不符或提前停止均记为失败，不重发请求。

## 测速口径

只统计所有请求共同生成的时间窗口，以客户端收到输出 token 的时间为准。

- 所有请求都收到首个输出 token 时，窗口**开始**。
- 一旦有请求收到最后一个输出 token，窗口就**结束**。

统计所有请求在窗口内收到的新增 token，不含开始时刻，含结束时刻。

```text
decode_tps         = 窗口内新增 token 总数 / 窗口时长（秒）
decode_tps_per_gpu = decode_tps / num_gpus
tps_per_request    = decode_tps / concurrency
```

任一请求失败、共同窗口时长小于或等于零，或窗口内没有新增 token 时，该测试点记为无效。

## 测速结果

`summary.jsonl` 每行对应一个测试点，主要包含以下指标。

| 字段 | 含义 |
| --- | --- |
| `decode_tps` | 总吞吐（token/s） |
| `decode_tps_per_gpu` | 单卡吞吐（token/s/GPU） |
| `tps_per_request` | 单条请求的平均生成速度（token/s） |
| `window_tokens` | 共同窗口内新增的 token 总数 |
| `window_ns` | 共同窗口时长（纳秒） |

每行还记录客户端填写的 `spec_n`。无效点保留该值，吞吐为 `null`，失败原因见 `reason`。

### 结果目录

```text
decode-run/
├── summary.jsonl
└── case-<编号>/
    ├── requests.jsonl
    └── events.bin
```

每个测试点的 `requests.jsonl` 和 `events.bin` 用于本地复算和排查问题。`requests.jsonl` 按请求分配顺序记录 HTTP 状态、错误、起止时间和事件数 `events`。所有时间相对该测试点的起点。

`events.bin` 按相同的请求顺序排列，每个请求有 `events` 条记录。每条共 12 字节，小端序，前 8 字节为 uint64 接收时间（纳秒），后 4 字节为 uint32 累计输出 token 数。输出不包含原始 token 内容或服务地址。
