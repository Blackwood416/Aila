# 执行阶段持久记录

`AILA_EXECUTION_TRACE_DIR` 提供共享推理执行域的持久化阶段诊断记录（JSONL），用于收窄设备故障或超时发生的阶段边界。开关默认关闭，不影响正常推理路径。

## 覆盖范围

`AILA_EXECUTION_TRACE_DIR` 非空时，共享推理 `DeviceRuntime` 在创建 SYCL Context 前创建记录器，直到 Context 的 stream/queue 全部析构后才关闭记录器。每个设备执行域独占创建一份 `execution-<PID>-<UTC ns>-<序号>.jsonl`，不会追加到旧文件。开关在进程内只读取一次，应在创建运行时前设置。

记录覆盖共享 Model/Session API 下的 Qwen3 NF4、Qwen3.5 Hybrid NF4/BF16，包括使用这些 API 的 IPC Worker 和 HTTP 服务。旧 CLI/旧 ABI 自行创建的 Context 默认没有记录器；不能用没有记录的旧路径代替本诊断入口。尚未增加每一层/每一个 kernel 的标记。

默认不创建记录器或文件。启用后使用独立 CPU 文件写入，不经过可延迟的 AILA 日志回调；Windows 使用独占新文件、write-through 和逐条 `FlushFileBuffers`，允许其他工具只读查看。没有增加 GPU 同步点、修改内核或改变数值计算。但写盘会延缓主机提交，诊断运行不能作为性能数据，也不能用“不再复现”单独证明故障已消除。

每个记录器有固定64MiB上限；到达上限也属于记录失败，会阻止新设备工作，并使Worker关闭返回失败。长期创建释放测试应与短功能诊断拆成独立Worker：短阶段保留完整trace，长循环在启动前移除 `AILA_EXECUTION_TRACE_DIR`，继续保留请求结果、USM/进程采样、机器守卫和Job/watchdog。不能让trace耗尽冒充设备计算故障，也不能通过无限扩大记录上限来维持长稳运行。

## 记录的含义

| operation | begin / end 的边界 |
| --- | --- |
| `model_load` / `session_create` | 共享模型/会话初始化及已有的最终队列排空 |
| `forward` | 一个实际 token chunk 的执行；正常 end 前已完成现有最终排空 |
| `decode_batch` | 一个含 2..4 个独立 Session 的 decode 步骤；`token_count` 为实际行数，正常 end 前已排空；不是单条序列的 prompt 长度 |
| `backend_forward` | 后端调用的主机入口/返回；**end 不表示 GPU 已完成** |
| `sampling` / `logits_read` | 采样或读取 logits 的主机调用；合批中若全部行均为 greedy 且不捕获 logits，`argmax_rows` 只发一个继承共享批宽（Session ID 未绑定）的 `sampling` scope，另一路径逐行打点；scope 结束仍可能早于统一 D2H，完成边界以相关 `copy_d2h_wait` 或 `decode_batch` 正常结束为准 |
| `queue_wait` | 现有 `Context::synchronize()` 的入口与成功返回 |
| `copy_h2d_wait` / `copy_d2h_wait` | 现有 blocking copy、event wait 和异步异常检查 |
| `session_reset` / `session_truncate` | 显式状态变更及已有排空；不是 HTTP 断连的必经路径 |
| `session_destroy` / `model_destroy` | 持执行锁后的排空与拥有资源的释放 |
| `usm_free` | `sycl::free` 调用；记录记账字节数和 device/pinned-host 类别 |
| `workspace_release` | Context 工作区、primitive cache 和共享 scratch 的释放 |
| `context_initialize` / `context_release` | Context 构造体内的 oneDNN 初始化 / 析构体内的资源清理；不包围 SYCL queue 的成员构造/析构 |
| `device_shutdown` | DeviceState 析构体的最终 drain；之后仍会执行 Context 成员析构 |

每行包含 `schema_version=1`、本文件 `trace_id`、连续 `seq`、PID/TID、UTC/单调时钟纳秒、scope/parent ID、operation、event/status，以及可继承的模型/Session ID、phase、token_count、position、target_position。`phase` 跟随后端形状：一个 token 的 prompt 也使用 decode 路径。`-1` 表示未知/不适用；model/session 的 `0` 表示未绑定。

合批外层只绑定共享模型，Session ID 与位置未绑定；逐行采样/读 logits 路径下子 scope 重新绑定各自 Session、位置与 `token_count=1`，而全行 greedy 无 logits 捕获的 `argmax_rows` 路径只发一个继承批宽的 `sampling` scope（Session ID 未绑定）。B=1 仍记录原 `forward`，不能仅凭配置上限推断发生了多行执行。分析器接受新增的 `decode_batch` 操作并验证 scope 的字段继承与配对；未需要读取 logits 或采样的 Finalizing 行不会产生对应子 scope。

模型/Session ID 属于诊断记录，不是 IPC 句柄；不会写 prompt、生成 token ID、权重或张量内容。没有全局逐 kernel 完成序列。单调时钟用于本文件排序，UTC 用于与 runner/系统事件关联；系统校时可能让 UTC 回退。

`begin` 后必须显式完成才记录 `end/status=ok`；异常或未完成的 scope 析构记录 `end/status=error`。`trace_open` 和 `trace_close` 表示记录器的生命周期。最末 begin、缺少 end 或缺少 close 只能说明现有证据未完成，不能直接认定该操作就是根因；驱动延迟恢复和未持久化的尾部仍可能影响判断。

## 记录失败与验收

记录器在写入/flush 失败或超过每文件 64 MiB 后锁存失败并停止追加，不重写、不重试部分记录。失败在持有写锁时锁存，其他线程不能继续追加进损坏的尾部。scope 记录与析构不抛异常，确保已有排空和释放仍会尝试；Context 的提交/分配访问点及共享推理边界拒绝后续工作，原有设备异常优先保留。

失败同时保存在进程级原子标记中，直到进程结束都不清除。最终 `trace_close` 有可能整行可读，但其 flush 返回失败；此时仅解析文件无法辨别。IPC Worker 在 `Stop()` 释放运行时、Context 和记录器之后检查该标记，以非零退出码报告失败；宿主已有的进程退出检查将其传播为关闭失败。不能只凭文件完整或关闭响应成功验收，也不从析构抛异常。

HTTP runner 的 `--execution-trace` 只允许与短 `--mode probe` 一起使用（probe 固定 `sessions=1`、`concurrency=[1]`，因此不能通过该入口产生 2–4 行 `decode_batch` 证据；验证多行 `decode_batch` trace 需使用 `tests/server/batching_gpu_tests.py` 或独立启动带 `AILA_EXECUTION_TRACE_DIR` 的并发 Server）。它在本次新 run 目录创建 `execution-trace` 子目录并设置 Worker 环境；未指定该选项时移除父进程继承的 `AILA_EXECUTION_TRACE_DIR`（注意：若 `AilaServer.exe` 同目录存在 `aila-server.json`，其配置仍可能重新注入环境变量，基准运行应确保无意外同目录配置或显式指定受控 `--config`）。

`--probe-cancel` 进一步要求 `--mode probe --execution-trace`，固定执行三个串行步骤：完整独立参考、首个内容事件后断连、创建新 Session 并对照原参考。普通 probe 仍只执行两次完整请求。取消目标默认最多 16 个生成 token，必须满足 `new-tokens < cancel-new-tokens <= 16`；会话数仍为 1、context 不超过 512、整轮 watchdog 不超过 60 秒。此入口复用 batch 的取消计数、具体请求 retirement、idle 与参考一致性检查，不进入至少 257 次请求的 lifecycle 循环。目标提前完成、被超时取消或复用输出改变都算失败。

runner 先清理 owned Job，再读取 trace，最后才可提交 guard 成功。需满足：至少一份完整 trace、文件名和 trace_id 一致、PID 等于本轮已识别的 Worker、无缺号/非法 JSON/错误 scope/未关闭 scope，并有最终 trace_close。解析结果及原始文件 SHA-256 写入 `result.json`；已有的退出码、服务最终报告和 guard/result 哈希门禁继续生效。读取失败同样不能提交成功。

`tools/diagnostics/execution_trace.py` 可离线读取已有文件。它限制每文件 64 MiB、每条物理记录 1536 字节（含换行），按 C++ 整数范围验证字段，并检查每线程嵌套、父子关系与连续序号，保留有效前缀摘要和未关闭 scope。截断、NUL、重复 JSON 键、错误 end、缺少 close 均不能视为完整通过。文件逻辑关闭不等于进程已成功退出，进程退出及服务最终报告由 runner 单独核实。

## 验证入口

`tools/diagnostics/execution_trace.py` 与 C++ writer/parser 单测（`ctest -L 'cpu|abi'`）覆盖正常退出、中断未关闭 scope、`trace_close` flush 失败及进程非零退出检测。启用 `AILA_EXECUTION_TRACE_DIR` 会引入逐条写盘开销，诊断运行结果不作为性能基准数据。
