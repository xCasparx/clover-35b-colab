# 归档：旧架构（不再维护）

这里的文件是**整合之前的两套方案**，保留作参考。**现在不要用它们。**

## 为什么归档

项目前后有过三套架构，它们互相冲突（端口、启动方式、依赖都不同）：

| 时期 | 架构 | 入口 | 状态 |
| --- | --- | --- | --- |
| 12-02 ~ 12-03 | Colab notebook 分步部署 + 手动起服务 | `colab/*.py` | ❌ 归档 |
| 12-04 ~ 12-10 | 本地 SSH 隧道 + 本地壳转发 | `start.sh` + `server.py` | ❌ 归档 |
| **12-11 起** | **单端口一体化服务 + notebook 一键启动** | **`app/serve.sh` + `app/bd_server.py`** | ✅ **当前** |

## 文件说明

| 文件 | 原用途 | 为什么废弃 |
| --- | --- | --- |
| `start.sh` | 本地建 SSH 隧道（8080→8888），再起本地界面（8787） | 需要 OAuth、依赖 `colab_cli`、两个端口 |
| `server.py` | 本地壳：静态页 + 转发到隧道另一端 | 已被 `bd_server.py` 取代（它自己就提供静态页 + SSE） |
| `setup_colab.py` | 早期分步部署（装依赖、编 llama.cpp） | 已被 `bench/redeploy.py` 取代 |
| `serve_colab.py` | 早期起 `llama-server` | 已被 `bd_server.py` 的 `/api/mode` 取代 |
| `status_colab.py` / `health_colab.py` | 早期状态检查 | 已被 `/api/health` 取代 |
| `bd_server.py` | 早期只有 AR/BD 二选一 | 已被 `app/bd_server.py` 取代（三档模式 + 流式） |
| `clover_colab.ipynb` / `kaggle_clover.ipynb` | 早期 notebook | 已被 `Clover-T4-一键启动.ipynb` 取代 |

## 现在该用什么

```bash
python3 bench/redeploy.py      # 部署
bash app/serve.sh              # 起服务（单端口 8889）
```

或者直接用根目录的 `Clover-T4-一键启动.ipynb`。
