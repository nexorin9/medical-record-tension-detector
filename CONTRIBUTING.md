# 贡献指南

感谢您对病历张力检测器的关注！欢迎提交 Issue 和 Pull Request。

## 开发环境

### 环境要求

- Python 3.10+
- OpenAI API Key（可选，用于真实 LLM 调用）

### 安装开发依赖

```bash
pip install -r requirements.txt
pip install ruff mypy pytest pytest-asyncio pytest-cov
```

## 代码规范

### Python 代码风格

本项目使用 **Ruff** 进行代码检查和格式化：

```bash
# 检查代码
ruff check .

# 自动修复
ruff check --fix .

# 格式化代码
ruff format .
```

### 类型检查

```bash
mypy src/
```

### 测试

```bash
# 运行所有测试
pytest

# 运行测试并生成覆盖率报告
pytest --cov=src --cov-report=term-missing

# 运行特定测试文件
pytest tests/test_models.py
```

## Commit 规范

本项目使用 [Conventional Commits](https://www.conventionalcommits.org/) 规范：

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Type 类型

| 类型 | 说明 |
|------|------|
| `feat` | 新功能 |
| `fix` | Bug 修复 |
| `docs` | 文档更新 |
| `style` | 代码格式（不影响功能） |
| `refactor` | 重构 |
| `perf` | 性能优化 |
| `test` | 测试相关 |
| `chore` | 构建/工具变更 |

### 示例

```
feat(extractor): 添加批量主张提取功能

- 支持并行提取多个病历主张
- 添加指数退避重试机制
- 实现断点续传功能

Closes #123
```

## 分支管理

- `main`: 主分支，稳定版本
- `feature/*`: 功能分支
- `fix/*`: 修复分支
- `refactor/*`: 重构分支

## Issue 规范

提交 Issue 时请包含：

- **功能请求**：描述问题/需求、预期行为、使用场景
- **Bug 报告**：复现步骤、环境信息、错误日志
- **问题分类**：使用标签（bug, enhancement, question 等）

## Pull Request 规范

1. Fork 仓库并创建功能分支
2. 遵循代码规范（ruff format + ruff check）
3. 添加或更新测试
4. 确保所有测试通过
5. 填写清晰的 PR 描述

## 项目结构

```
medical-record-tension-detector/
├── src/                  # 核心源码
│   ├── models.py        # Pydantic 数据模型
│   ├── simulator.py     # 模拟数据生成
│   ├── extractor.py     # LLM 主张提取
│   ├── contradiction_engine.py  # 矛盾检测
│   ├── pipeline.py      # 分析流水线
│   ├── cli.py           # 命令行工具
│   ├── api.py           # FastAPI 后端
│   └── config.py        # 配置管理
├── web/                  # Web 前端
├── config/               # 配置文件
├── data/                 # 数据目录
└── tests/                # 测试文件
```

## 核心模块说明

### 主张提取 (extractor.py)

从病历文本中提取结构化事实主张，使用 LLM 进行自然语言理解。

### 矛盾检测 (contradiction_engine.py)

采用规则 + LLM 双重检测机制：
- **规则检测**：基于预定义的正则表达式规则，高置信度
- **LLM 检测**：处理复杂、模糊的潜在矛盾

### 分析流水线 (pipeline.py)

串联所有模块：主张提取 → 候选对生成 → 规则检测 → LLM 检测 → 报告聚合

## 许可证

提交代码即表示您同意将代码按 MIT 许可证发布。
