# 病历张力检测器 (Medical Record Tension Detector)

用 LLM 自动提取电子病历中的事实主张，检测跨记录类型（手术记录 ↔ 护理记录 ↔ 病程记录）的逻辑矛盾对，输出「张力评分」报告，辅助医院质控科识别重点审查对象。

## 功能特性

- **主张提取**：使用 LLM 从电子病历文本中自动提取结构化事实主张
- **矛盾检测**：基于规则 + LLM 双重检测机制，识别跨记录类型的逻辑矛盾
- **张力评分**：综合严重程度和数量计算患者病历张力评分
- **CLI 工具**：支持批量扫描多个患者病历，生成汇总报告
- **Web 界面**：单患者分析和结果可视化展示
- **规则管理**：可配置的矛盾检测规则，支持 YAML 自定义规则
- **数据导出**：支持 JSON/CSV/HTML 多种报告格式
- **性能优化**：支持异步并发提取、批量大小控制、内存监控

## 性能特性

### 异步并发提取

主张提取支持异步并发模式（`--async-mode`），使用 `asyncio` + `httpx` 实现真正的异步 IO：

```bash
# 使用异步模式（需要真实 API 密钥）
python -m src.cli analyze -i data/sample.json --async-mode

# 异步批量分析
python -m src.cli batch -i data/generated --async-mode --max-workers 10
```

**优势**：
- 更高的并发吞吐量（受 API 限流限制）
- 更低的内存占用（事件驱动而非线程池）
- 更好的网络 IO 利用率

### 批量大小控制

`--batch-size` 参数控制每次 LLM 调用包含的病历数量，可节省 Token 用量：

```bash
# 每批 5 条病历（减少 API 调用次数，节省 Token）
python -m src.cli analyze -i data/sample.json --batch-size 5

# 批量分析，每批 10 条
python -m src.cli batch -i data/generated --batch-size 10
```

**注意事项**：
- 批量过大会超过 LLM 上下文窗口限制
- 推荐值：1-10 条病历/批次
- 默认值：1（单条处理）

### 内存监控

内置内存监控，防止大批量处理时 OOM：

- 内存阈值可配置（默认 500MB）
- 超过阈值时输出警告日志
- 使用 `tracemalloc` 进行精确内存追踪

### 性能基准参考

| 模式 | 10条病历 | 50条病历 | 100条病历 |
|------|----------|----------|-----------|
| 同步 (5 workers) | ~5s | ~25s | ~50s |
| 异步 (10 concurrency) | ~3s | ~15s | ~30s |

*实际性能取决于 API 响应速度和网络条件*

## 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                     CLI / Web Interface                  │
├─────────────────────────────────────────────────────────┤
│                      Analysis Pipeline                   │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │ Extractor │→│ Engine   │→│  Report Aggregator  │   │
│  └──────────┘  └──────────┘  └────────────────────┘   │
│       ↓             ↓                                    │
│  LLM Claims    Rule-based + LLM                         │
│  Extraction    Contradiction                            │
├─────────────────────────────────────────────────────────┤
│                    Data Models (Pydantic)               │
└─────────────────────────────────────────────────────────┘
```

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 生成测试数据

```bash
python -m src.cli generate --n-patients 5 --output-dir data/generated
```

### CLI 单患者分析

```bash
python -m src.cli analyze --input data/sample_contradiction.json --patient-id P001
```

### CLI 批量分析

```bash
python -m src.cli batch --input-dir data/generated --output batch_report.json
```

### Web 服务

```bash
uvicorn src.api:app --reload --port 8000
```

访问 http://localhost:8000 查看 Web 界面。

## 项目结构

```
medical-record-tension-detector/
├── src/
│   ├── __init__.py
│   ├── models.py          # Pydantic 数据模型
│   ├── simulator.py       # 模拟病历数据生成
│   ├── extractor.py       # LLM 主张提取
│   ├── contradiction_engine.py  # 矛盾检测引擎
│   ├── pipeline.py        # 完整分析流水线
│   ├── cli.py             # 命令行工具
│   ├── api.py             # FastAPI 后端
│   └── config.py          # 配置管理
├── web/
│   ├── index.html         # Web 主界面
│   ├── record_builder.html # 病历构建工具
│   ├── rules_editor.html   # 规则编辑器
│   ├── styles.css         # 样式
│   ├── rules_editor.css   # 规则编辑器样式
│   ├── app.js             # 前端逻辑
│   └── rules_editor.js    # 规则编辑器逻辑
├── config/
│   ├── contradiction_rules.yaml  # 矛盾检测规则
│   └── tension_thresholds.yaml   # 张力阈值配置
├── data/
│   ├── sample_normal.json       # 正常病历样本
│   └── sample_contradiction.json # 含矛盾病历样本
├── tests/                # 单元测试
├── requirements.txt
└── README.md
```

## 配置说明

创建 `.env` 文件（参考 `.env.example`）：

```
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1  # 支持代理
LLM_MODEL=gpt-4
LLM_TEMPERATURE=0.0
```

## CLI 命令参考

### analyze - 单患者分析

```bash
python -m src.cli analyze --input <病历JSON文件> [--patient-id <患者ID>] [选项]
```

**主要选项：**

| 选项 | 说明 |
|------|------|
| `-i, --input` | 输入病历 JSON 文件路径（必填） |
| `--patient-id` | 患者 ID（可选） |
| `-o, --output` | 输出报告文件路径（JSON格式） |
| `-m, --model` | LLM 模型名称（默认: gpt-4o-mini） |
| `--rules` | 自定义矛盾检测规则 YAML 文件 |
| `-f, --format` | 输出格式：json 或 text（默认: text） |
| `-v, --verbose` | 显示详细日志 |
| `--save-extracted <文件>` | 保存提取的主张到指定文件 |
| `--no-llm-detection` | 禁用 LLM 矛盾检测，仅使用规则检测 |
| `--max-workers` | 主张提取并发数（默认: 5） |
| `--batch-size` | 每次 LLM 调用的病历数量（默认: 1） |
| `--async-mode` | 使用异步模式进行主张提取 |

**示例：**

```bash
# 基本用法
python -m src.cli analyze --input data/sample_contradiction.json --patient-id P001

# 输出 JSON 格式并保存主张
python -m src.cli analyze -i data/sample_contradiction.json -o report.json --save-extracted claims.json -f json

# 仅使用规则检测（不调用 LLM）
python -m src.cli analyze --input data/sample_contradiction.json --no-llm-detection

# 自定义规则和模型
python -m src.cli analyze -i data/sample_contradiction.json --rules config/my_rules.yaml -m gpt-4
```

### batch - 批量分析

```bash
python -m src.cli batch --input-dir <目录> [选项]
```

**主要选项：**

| 选项 | 说明 |
|------|------|
| `-i, --input-dir` | 输入目录（含患者 JSON 文件）或 CSV 文件 |
| `-o, --output` | 输出汇总报告（默认: batch_summary.json） |
| `-m, --model` | LLM 模型名称（默认: gpt-4o-mini） |
| `--rules` | 自定义矛盾检测规则 YAML 文件 |
| `-f, --format` | 输出格式：json 或 text（默认: json） |
| `-v, --verbose` | 显示详细日志 |
| `--no-llm-detection` | 禁用 LLM 矛盾检测 |
| `--dry-run` | 仅扫描不调用 LLM（测试数据流） |
| `--max-workers` | 并发数（默认: 5） |
| `--batch-size` | 每次 LLM 调用的病历数量（默认: 1） |
| `--async-mode` | 使用异步模式进行主张提取 |

**示例：**

```bash
# 基本用法
python -m src.cli batch --input-dir data/generated

# 测试模式（不调用 LLM）
python -m src.cli batch -i data/generated --dry-run

# 输出文本格式
python -m src.cli batch -i data/generated -f text
```

### generate - 生成模拟数据

```bash
python -m src.cli generate [选项]
```

**主要选项：**

| 选项 | 说明 |
|------|------|
| `-o, --output-dir` | 输出目录（默认: data/generated） |
| `-n, --n-patients` | 生成患者数量（默认: 5） |
| `-r, --contradiction-rate` | 矛盾病历比例 0.0-1.0（默认: 0.3） |
| `--preview` | 仅生成 1 个样本并打印（不保存） |
| `--days` | 每个患者病历时间跨度（默认: 5） |

**示例：**

```bash
# 生成 5 个患者数据
python -m src.cli generate -n 5

# 生成 10 个患者，矛盾比例 50%
python -m src.cli generate -n 10 -r 0.5

# 预览样本（不保存）
python -m src.cli generate --preview
```

## Web 使用指南

### 启动 Web 服务

```bash
uvicorn src.api:app --reload --port 8000
```

### 访问地址

- Web 主界面：http://localhost:8000
- Web 界面（record_builder）：http://localhost:8000/record_builder.html
- 规则编辑器：http://localhost:8000/rules_editor.html
- API 文档（Swagger UI）：http://localhost:8000/docs
- API 文档（ReDoc）：http://localhost:8000/redoc

### 主要功能

1. **单患者分析**：在 Web 界面输入患者 ID 和病历文本，获取张力报告
2. **矛盾可视化**：以颜色编码展示矛盾严重程度
3. **历史记录**：最近 10 次分析结果保存在浏览器本地
4. **规则编辑器**：完整的矛盾检测规则管理界面

### 规则编辑器

规则编辑器提供可视化的规则管理功能：

**功能列表：**
- 规则表格展示（支持按启用状态筛选）
- 添加新规则
- 编辑现有规则（内置规则仅可查看，不可修改核心内容）
- 启用/禁用规则（内置规则不可禁用）
- 删除自定义规则（内置规则受保护）
- 规则测试：输入两条主张文本，实时测试哪些规则会匹配
- 规则导入/导出（YAML 格式）
- 规则变更历史记录

**使用示例：**
1. 打开 http://localhost:8000/rules_editor.html
2. 点击「刷新规则」加载当前所有规则
3. 使用「规则测试」区域，输入两条主张文本，点击「测试规则」查看匹配结果
4. 点击「导出YAML」下载当前规则配置
5. 点击「导入YAML」可批量导入规则

## API 文档

### 基础信息

- **Base URL**: `http://localhost:8000`
- **Content-Type**: `application/json`

### 认证

API 使用 API Key 认证，请在请求头中添加：

```
X-API-Key: your_api_key_here
```

（配置见 `config/api_config.yaml`）

### 端点列表

#### 健康检查

```
GET /health
```

返回服务健康状态。

#### 单患者分析

```
POST /analyze
```

**请求体：**

```json
{
  "patient_id": "P001",
  "records": [
    {
      "record_id": "R001",
      "record_type": "OPERATIVE_NOTE",
      "author": "张医生",
      "datetime": "2026-03-20T10:00:00",
      "content": "于全麻下行腹腔镜胆囊切除术，术中顺利，无并发症。"
    }
  ]
}
```

**响应：**

```json
{
  "patient_id": "P001",
  "total_records": 5,
  "total_claims": 12,
  "contradiction_pairs": [...],
  "tension_score": 7.5,
  "generated_at": "2026-03-23T10:00:00"
}
```

#### 批量分析

```
POST /analyze/batch
```

**请求体：**

```json
{
  "records": [
    {
      "patient_id": "P001",
      "records": [...]
    }
  ]
}
```

#### 流式分析（Server-Sent Events）

```
POST /analyze/stream
```

实时返回分析进度（主张提取进度、矛盾发现）。

#### 患者病历查询

```
GET /patients/{patient_id}/records
```

返回指定患者的模拟病历数据。

#### 矛盾规则管理

```
GET    /contradiction-rules      # 获取所有规则
POST   /contradiction-rules      # 添加新规则
PUT    /contradiction-rules/{id} # 更新规则
DELETE /contradiction-rules/{id} # 删除规则
```

### 错误响应

```json
{
  "detail": "错误描述"
}
```

常见错误码：
- `400`: 请求参数错误
- `404`: 资源不存在
- `500`: 服务器内部错误

## 配置说明

### 环境变量 (.env)

创建 `.env` 文件（参考 `.env.example`）：

```bash
# OpenAI API 配置
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1  # 支持代理

# LLM 模型配置
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.0
```

### 规则配置 (config/contradiction_rules.yaml)

```yaml
rules:
  - id: "no_complication_vs_fever"
    description: "无并发症记录 vs 发热"
    pattern_a: "无并发症"
    pattern_b: "发热.*38"
    type: "COMPLICATION_CONTRADICTION"
    severity: 4
    enabled: true
```

### 张力阈值 (config/tension_thresholds.yaml)

```yaml
thresholds:
  low: 3.0
  medium: 6.0
  high: 9.0
  critical: 12.0
```

## 错误排查

### 日志级别

使用 `--log-level` 或 `-L` 选项控制日志详细程度：

```bash
# 查看详细信息（包含调试信息）
python -m src.cli analyze -i data/sample.json -L DEBUG

# 仅显示警告和错误
python -m src.cli analyze -i data/sample.json -L WARNING
```

可用级别：`DEBUG`、`INFO`、`WARNING`、`ERROR`、`CRITICAL`

### 常见问题

#### 1. OPENAI_API_KEY 未设置

**症状**：程序使用模拟 LLM 客户端，输出警告信息

**解决**：
```bash
# 设置环境变量
export OPENAI_API_KEY=your_api_key_here

# 或创建 .env 文件
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

#### 2. 病历文件加载失败

**症状**：`错误：加载病历文件失败`

**解决**：
- 检查文件路径是否正确
- 确认 JSON 格式有效
- 使用 `--verbose` 查看详细错误信息

#### 3. LLM API 调用失败

**症状**：`LLM API call failed`

**可能原因**：
- API 密钥无效或已过期
- 网络连接问题
- API 配额已用完

**解决**：
- 检查网络连接
- 确认 API 密钥有效
- 使用 `--no-llm-detection` 仅使用规则检测

#### 4. 矛盾检测结果为空

**症状**：未发现矛盾对

**可能原因**：
- 病历中确实没有矛盾
- 主张提取失败（使用模拟客户端时）
- 时间窗口不匹配

**解决**：
- 使用 `--verbose` 查看主张提取详情
- 检查病历内容是否包含可检测的矛盾类型

#### 5. 批量分析超时

**症状**：`操作超时`

**解决**：
- 减少批量大小
- 增加超时时间（通过配置）
- 使用 `--dry-run` 测试数据流

### 调试模式

启用调试模式查看完整堆栈跟踪：

```bash
python -m src.cli analyze -i data/sample.json -L DEBUG
```

### 退出码

| 退出码 | 含义 |
|--------|------|
| 0 | 成功 |
| 1 | 错误 |
| 124 | 超时 |
| 130 | 被 Ctrl+C 中断 |

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
