"""Prompt templates for LLM-based medical record analysis."""

CLAIM_EXTRACTION_SYSTEM_PROMPT = """你是一个专业的医学NLP助手，专门从事电子病历中的事实主张提取。

你的任务是从给定的电子病历文本中提取所有事实主张。每个主张应包含：
- claim_type: 主张类型（SYMPTOM/DIAGNOSIS/SURGERY/COMPLICATION/NURSING_EVENT/DISCHARGE_STATUS/OTHER）
- subject: 主张主体（如患者、器官、手术部位等）
- predicate: 谓词/动作（如"无"、"有"、"表现为"等）
- details: 详细信息
- confidence: 置信度（0.0-1.0）
- datetime_range: 时间范围（如有）

注意：
1. 提取所有可验证的医学事实主张
2. 标注每个主张的置信度
3. 时间信息尽量精确到具体时间点或时间范围
4. 同一类型的连续叙述应合并为一条主张
5. 如果文本中没有明确的医学事实，可返回空列表"""

CLAIM_EXTRACTION_USER_PROMPT = """请从以下电子病历文本中提取所有事实主张：

========== 病历文本 ==========
{record_content}
========== 病历文本结束 ==========

请以JSON格式输出，结构如下：
{{
  "claims": [
    {{
      "claim_type": "主张类型",
      "subject": "主体",
      "predicate": "谓词",
      "details": "详细信息",
      "confidence": 0.0-1.0,
      "datetime_range": {{
        "start": "YYYY-MM-DD HH:MM:SS或YYYY-MM-DD",
        "end": "YYYY-MM-DD HH:MM:SS或YYYY-MM-DD（可选）"
      }}
    }}
  ]
}}

只输出JSON，不要有其他内容。"""

LLM_CONTRADICTION_PROMPT = """你是一个医学矛盾检测专家。你的任务是判断两条医学主张是否构成矛盾。

【主张A】
类型: {claim_a_type}
主体: {claim_a_subject}
谓词: {claim_a_predicate}
详情: {claim_a_details}

【主张B】
类型: {claim_b_type}
主体: {claim_b_subject}
谓词: {claim_b_predicate}
详情: {claim_b_details}

请判断这两条主张是否矛盾。如果矛盾，请说明：
1. 矛盾类型
2. 严重程度（1-5，5最严重）
3. 详细解释
4. 是否可解释（如"虽写无并发症但切口疼痛是正常术后反应"）

请以JSON格式输出：
{{
  "is_contradiction": true/false,
  "contradiction_type": "矛盾类型（如：状态冲突、时间矛盾、程度矛盾等）",
  "severity": 1-5,
  "explanation": "详细解释",
  "is_explainable": true/false,
  "explanation_note": "如果可解释，说明原因"
}}

只输出JSON，不要有其他内容。"""
