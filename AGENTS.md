# 推理服务接入指南

请在推理引擎服务端完成适配，保持测速客户端的请求格式、响应校验和计分逻辑不变。

1. 按 [README](README.md) 构建客户端，按[服务端要求](docs/server.md)完成适配，部署并预热模型。Prefill 和 Decode 分别用 `-num-gpus` 填写实际参与推理的物理加速器总数。
2. 使用公共负载进行 [Prefill 测速](docs/prefill.md)。
3. 按服务端容量生成负载，进行 [Decode 测速](docs/decode.md)。
4. 分别整理 Prefill 和 Decode 的[测速结果](README.md#查看成绩)。
