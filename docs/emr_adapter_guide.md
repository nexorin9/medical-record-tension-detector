# EMR 适配器对接指南

## 概述

病历张力检测器支持通过适配器模式接入不同的 EMR（电子病历）数据源。所有数据处理均在本地完成，**不涉及任何外部数据上传**。

## 数据安全声明

- 所有病历数据处理在本地执行
- 不上传任何患者信息到外部服务
- 数据仅存在于运行本工具的机器内存/文件系统中
- 建议医院信息科在部署时确认数据隔离策略

## 内置适配器

### 1. MockEMRAdapter（本地JSON）

从本地 JSON 文件加载病历数据。

**使用方法：**

```bash
python -m src.cli analyze --emr-adapter mock --patient-id P001 --emr-source data/
```

**数据目录结构：**

```
data/
├── patient_p001.json   # 患者 P001 的所有病历
├── patient_p002.json   # 患者 P002 的所有病历
└── ...
```

**JSON 文件格式：**

```json
[
  {
    "record_id": "R001",
    "patient_id": "P001",
    "record_type": "OPERATIVE_NOTE",
    "author": "张三",
    "record_datetime": "2024-01-15T10:30:00",
    "content": "手术记录内容..."
  }
]
```

### 2. CSVEMRAdapter（CSV文件）

从 CSV 文件加载病历数据。

**使用方法：**

```bash
python -m src.cli analyze --emr-adapter csv --patient-id P001 --emr-source data/records.csv
```

**CSV 文件格式：**

| 列名 | 说明 | 示例 |
|------|------|------|
| record_id | 病历记录ID | R001 |
| patient_id | 患者ID | P001 |
| record_type | 记录类型 | OPERATIVE_NOTE |
| author | 记录作者 | 张三 |
| record_datetime | 记录时间 | 2024-01-15 10:30:00 |
| content | 病历文本内容 | 手术记录... |

**record_type 可选值：**

- `OPERATIVE_NOTE` - 手术记录
- `NURSING_RECORD` - 护理记录
- `PROGRESS_NOTE` - 病程记录
- `DISCHARGE_SUMMARY` - 出院小结
- `ORDER` - 医嘱
- `LAB_RESULT` - 检验结果
- `OTHER` - 其他

## 对接真实 EMR 系统

如需对接医院真实 EMR 系统，需要实现自定义适配器。

### 步骤 1：实现 EMRAdapter

```python
from src.emr_adapter import EMRAdapter
from src.models import MedicalRecord, RecordType
from datetime import datetime

class YourEMRAdapter(EMRAdapter):
    """对接医院HIS系统的适配器示例"""

    def __init__(self, api_url: str, api_key: str):
        self.api_url = api_url
        self.api_key = api_key

    def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
        """从医院HIS系统获取患者病历"""
        # TODO: 调用医院HIS API获取数据
        # response = requests.get(f"{self.api_url}/patients/{patient_id}/records")

        # 转换为 MedicalRecord 对象
        records = []
        # for item in response.json():
        #     records.append(MedicalRecord(
        #         record_id=item["id"],
        #         patient_id=item["patient_id"],
        #         record_type=RecordType(item["type"]),
        #         author=item["author"],
        #         record_datetime=datetime.fromisoformat(item["datetime"]),
        #         content=item["content"]
        #     ))

        return records

    def close(self) -> None:
        """关闭连接，释放资源"""
        # 如果有数据库连接或HTTP会话，在此关闭
        pass
```

### 步骤 2：注册适配器

修改 `src/emr_adapter.py` 中的 `create_emr_adapter` 函数：

```python
elif adapter_type == "your-emr":
    return YourEMRAdapter(**kwargs)
```

或在代码中直接使用：

```python
from src.emr_adapter import YourEMRAdapter

adapter = YourEMRAdapter(api_url="http://his.hospital.com/api", api_key="your-key")
records = adapter.load_patient_records("P001")
```

### 步骤 3：API 对接要点

1. **认证**：根据医院API要求实现认证（Token/API Key/OAuth等）
2. **分页**：如果患者病历很多，注意分页获取
3. **时区**：确保 datetime 格式统一（建议 UTC）
4. **错误处理**：网络异常、API限流等情况的处理
5. **日志**：记录获取数据的耗时，便于性能分析

## 适配器接口参考

### EMRAdapter 抽象类

```python
class EMRAdapter(ABC):
    @abstractmethod
    def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
        """加载指定患者的所有病历"""
        ...

    def close(self) -> None:
        """关闭资源（可选实现）"""
        pass
```

### MedicalRecord 数据模型

```python
class MedicalRecord(BaseModel):
    record_id: str           # 病历记录唯一标识
    patient_id: str          # 患者标识
    record_type: RecordType  # 记录类型（枚举值）
    author: str              # 记录作者
    record_datetime: datetime # 记录时间
    content: str             # 原始病历文本内容
```

### RecordType 枚举值

```python
class RecordType(str, Enum):
    OPERATIVE_NOTE = "OPERATIVE_NOTE"     # 手术记录
    NURSING_RECORD = "NURSING_RECORD"     # 护理记录
    PROGRESS_NOTE = "PROGRESS_NOTE"       # 病程记录
    DISCHARGE_SUMMARY = "DISCHARGE_SUMMARY" # 出院小结
    ORDER = "ORDER"                       # 医嘱
    LAB_RESULT = "LAB_RESULT"              # 检验结果
    OTHER = "OTHER"                        # 其他
```

## 常见问题

### Q: 如何批量导入患者数据？

A: 有两种方式：

1. **CSV 批量导入**：将所有患者数据放入单个 CSV 文件，使用 `--emr-adapter csv` 参数

2. **批量分析模式**：
   ```bash
   # 将每个患者的病历保存为单独的JSON文件
   python -m src.cli batch --input-dir data/generated/
   ```

### Q: EMR 系统 API 响应慢怎么办？

A: 建议在适配器中实现：
- 连接超时和读取超时设置
- 重试机制（指数退避）
- 结果缓存（避免重复请求）

### Q: 如何确保数据安全？

A:
- 所有处理在本地完成，不上传外部
- 如需网络传输，使用 HTTPS
- 敏感字段可在适配器层脱敏
- 定期清理临时文件

### Q: 支持哪些编程语言实现的 EMR 系统？

A: 适配器使用 Python 实现，但可以通过：
- REST API 对接任何语言的系统
- 数据库直连（需 SQL 适配器）
- 文件交换（CSV/JSON）
