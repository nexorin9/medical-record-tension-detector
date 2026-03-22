"""Simulator for generating synthetic medical record data."""

import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from .models import MedicalRecord, RecordType


# Templates for each record type with realistic medical content
TEMPLATES = {
    RecordType.OPERATIVE_NOTE: [
        {
            "author": "张明华",
            "content": "在全麻下行腹腔镜胆囊切除术。手术经过：常规消毒铺巾，取脐上缘弧形切口，气腹建立后置入腹腔镜。探查腹腔见胆囊大小约8cm×4cm，壁厚约0.3cm，胆囊三角关系清晰。顺利切除胆囊，术中出血约20ml，未输血。手术顺利，术后患者安返病房。",
        },
        {
            "author": "李建国",
            "content": "在腰硬联合麻醉下行右下腹直肌旁切口阑尾切除术。切开腹壁各层，进入腹腔。探查见盲肠位置正常，阑尾位于盲肠后位，长约8cm，直径约1.2cm，表面充血肿胀，阑尾动脉结扎切断，残端荷包缝合包埋。术毕彻底止血，清点器械无误，逐层关腹。手术历时45分钟，术中生命体征平稳。",
        },
        {
            "author": "王丽华",
            "content": "在全麻下行甲状腺全切除术+中央组淋巴结清扫术。术中见甲状腺左叶约3cm×2cm×2cm，右叶约2.5cm×2cm×1.5cm，峡部约1cm。双侧甲状腺质地偏硬，边界不清。依次游离甲状腺上极、下极，离断血管，保留喉上神经外支及喉返神经。术毕置引流管一根。手术时间2小时30分，术中出血约50ml。",
        },
        {
            "author": "陈志刚",
            "content": "硬膜外麻醉下行左侧全髋关节置换术。侧卧位，常规消毒铺巾，取左髋关节后外侧切口，依次切开皮肤、皮下组织、阔筋膜张肌，显露关节囊。脱位髋关节，截除股骨头，安装股骨柄及髋臼假体，复位关节。冲洗伤口，彻底止血，放置引流管一根，逐层缝合。术中输注浓缩红细胞2单位。",
        },
        {
            "author": "刘秀英",
            "content": "在全麻下行胃大部分切除术(Billroth II式)。上腹正中切口进腹，探查腹腔，胃窦部可及约4cm×3cm肿块，质硬，边界不清。游离胃大弯、胃小弯，离断胃右动脉、胃左动脉上支及网膜右动脉。闭合器切断胃体，移除标本。行胃空肠吻合。术中冰冻提示腺癌。手术时间3小时15分，出血约300ml，输血400ml。",
        },
    ],
    RecordType.NURSING_RECORD: [
        {
            "author": "赵红",
            "content": "患者术后返回病房，神志清，精神差，生命体征平稳。术后6小时血压波动在120-135/70-85mmHg，心率72-88次/分。切口敷料干燥，无渗血渗液。持续心电监护，留置导尿管引流出淡黄色尿液约200ml。遵医嘱给予补液、抗感染治疗。",
        },
        {
            "author": "孙燕",
            "content": "术后第一天，患者诉切口疼痛，NRS评分6分。给予盐酸曲马多注射液100mg肌注，30分钟后疼痛缓解，评分3分。协助患者翻身拍背，指导有效咳嗽咳痰，咳出少量白色粘痰。切口换药见敷料清洁干燥。指导患者早期下床活动。",
        },
        {
            "author": "周敏",
            "content": "患者神志清楚，体温37.8°C，脉搏82次/分，血压128/78mmHg。术后24小时胃肠减压引流液为暗红色血性液，约150ml。腹部切口无红肿，硬膜外镇痛泵自控按压3次。排气后拔除胃管，饮水30ml后无恶心呕吐。",
        },
        {
            "author": "吴琼",
            "content": "术后第二天，患者一般情况好，切口疼痛轻，可耐受。体温37.2°C，血常规示白细胞8.5×10^9/L。切口换药见愈合良好，无红肿渗出。引流管引流出淡血性液体约30ml。遵医嘱停止心电监护，停导尿管。鼓励下床活动。",
        },
        {
            "author": "郑晓",
            "content": "患者诉腹胀，叩诊鼓音，肠鸣音未恢复。遵医嘱给予开塞露20ml纳肛，5分钟后排稀便一次，量约100g。腹胀较前缓解。协助床边坐起，开始进流质饮食（米汤），无不适主诉。继续观察排气排便情况。",
        },
    ],
    RecordType.PROGRESS_NOTE: [
        {
            "author": "张明华",
            "content": "患者因胆囊结石伴慢性胆囊炎入院，入院后完善相关检查，无手术禁忌症。向患者及家属交代病情及手术风险，患者表示理解并签署知情同意书。拟明日在全麻下行腹腔镜胆囊切除术。",
        },
        {
            "author": "李建国",
            "content": "患者术后第三天，体温正常，切口换药见愈合良好，已拆线。腹部无压痛反跳痛，肠鸣音恢复正常（4次/分），已排气排便。复查血常规示白细胞6.2×10^9/L，中性粒细胞比例正常。患者一般情况可，可予以出院。",
        },
        {
            "author": "王丽华",
            "content": "患者甲状腺术后第三天，无声嘶呛咳，进食进水正常。引流液约15ml，颜色淡血性。切口敷料干燥，切口愈合良好。钙剂口服至术后1周，复查血钙1.98mmol/L，在正常范围。密切观察有无甲状腺危象征象。",
        },
        {
            "author": "陈志刚",
            "content": "患者左髋关节置换术后第五天，伤口愈合良好，已拆线。X线片示假体位置满意。助行器辅助下床活动，无明显疼痛及不适主诉。继续行功能锻炼，嘱出院后定期复查。",
        },
        {
            "author": "刘秀英",
            "content": "患者胃癌术后第八天，恢复流质饮食，无恶心呕吐。病理回报：胃窦腺癌，II级，侵及浆膜层，淋巴结转移0/15。切口愈合良好，腹部平软，肛门已排气排便。拟行进一步化疗方案，请肿瘤科会诊。",
        },
    ],
    RecordType.DISCHARGE_SUMMARY: [
        {
            "author": "张明华",
            "content": '患者因"胆囊结石伴慢性胆囊炎"入院。入院后完善检查，无手术禁忌，在全麻下行腹腔镜胆囊切除术，手术顺利，术后恢复良好，住院7天出院。出院诊断：胆囊结石伴慢性胆囊炎。出院医嘱：注意休息，低脂饮食，1周后门诊复查。',
        },
        {
            "author": "李建国",
            "content": '患者因"急性阑尾炎"入院，急诊在腰硬联合麻醉下行阑尾切除术，术中见阑尾化脓坏疽，术后给予抗感染补液治疗，恢复顺利，住院5天出院。出院诊断：急性化脓性阑尾炎。出院医嘱：注意饮食卫生，避免剧烈运动，如有腹痛发热及时就诊。',
        },
        {
            "author": "王丽华",
            "content": '患者因"甲状腺占位"入院，术前诊断甲状腺结节，在全麻下行甲状腺全切除术+中央组淋巴结清扫术，术后恢复良好，无声音嘶哑手足抽搐等并发症，住院6天出院。出院诊断：甲状腺乳头状癌(pT2N0M0)。出院医嘱：口服左甲状腺素片，定期复查甲功及颈部B超。',
        },
        {
            "author": "陈志刚",
            "content": '患者因"左髋关节骨关节炎"入院，在腰硬联合麻醉下行左侧全髋关节置换术，术后恢复良好，住院10天出院。出院诊断：左髋关节骨关节炎。出院医嘱：继续功能锻炼，扶双拐部分负重行走，术后1、3、6月复查X线。',
        },
        {
            "author": "刘秀英",
            "content": '患者因"胃窦癌"入院，完善检查后在全麻下行胃癌根治术(Billroth II式)，术后恢复顺利，住院14天出院。出院诊断：胃窦腺癌II级(pT3N0M0)。出院医嘱：注意饮食调节，少食多餐，补充营养，2周后肿瘤科进一步治疗。',
        },
    ],
    RecordType.ORDER: [
        {
            "author": "张明华",
            "content": "长期医嘱：II级护理，普通饮食。临时医嘱：明日8:00在全麻下行腹腔镜胆囊切除术，术前禁食水，术前30分钟阿托品0.5mg im。",
        },
        {
            "author": "李建国",
            "content": "长期医嘱：II级护理，半流质饮食。临时医嘱：急诊在全麻下行阑尾切除术，术前备皮，血型鉴定，交叉配血。",
        },
        {
            "author": "王丽华",
            "content": "长期医嘱：I级护理，留陪一人，低碘饮食。临时医嘱：明日9:00在全麻下行甲状腺全切除术，术前备皮，术前评估心肺功能，预约术中冰冻。",
        },
        {
            "author": "陈志刚",
            "content": "长期医嘱：I级护理，留陪一人，低脂饮食。临时医嘱：联系输血科备血悬浮红细胞2单位，术前谈话签字。",
        },
        {
            "author": "刘秀英",
            "content": "长期医嘱：I级护理，留陪一人，半流质饮食。临时医嘱：术前肠道准备（复方聚乙二醇电解质散），术前留置胃管，术前谈话签字，预约术中冰冻。",
        },
    ],
    RecordType.LAB_RESULT: [
        {
            "author": "检验科",
            "content": "血常规：白细胞12.5×10^9/L↑，中性粒细胞比例78%↑，血红蛋白120g/L，血小板200×10^9/L。C反应蛋白45mg/L↑。提示可能存在细菌感染。",
        },
        {
            "author": "检验科",
            "content": "肝功能：ALT 65U/L↑，AST 58U/L↑，ALP 120U/L，γ-GT 85U/L↑，白蛋白38g/L，总胆红素18μmol/L。结合胆红素6μmol/L。提示肝功能轻度异常。",
        },
        {
            "author": "检验科",
            "content": "肾功能：尿素氮6.5mmol/L，肌酐78μmol/L，尿酸320μmol/L。电解质：钾4.2mmol/L，钠142mmol/L，氯105mmol/L。血糖(空腹)5.4mmol/L。肾功能正常。",
        },
        {
            "author": "检验科",
            "content": "凝血功能：PT 12秒，APTT 28秒，TT 18秒，FIB 3.0g/L。凝血功能正常。肿瘤标志物：AFP 3.2ng/ml，CEA 2.5ng/ml，CA19-9 18U/ml。均正常范围。",
        },
        {
            "author": "检验科",
            "content": "血常规：白细胞6.8×10^9/L，中性粒细胞比例65%，血红蛋白135g/L，血小板210×10^9/L。血培养：无细菌生长。各项指标基本正常。",
        },
    ],
}


def generate_record_id() -> str:
    """Generate a unique record ID."""
    return f"REC-{uuid.uuid4().hex[:8].upper()}"


def generate_claim_id() -> str:
    """Generate a unique claim ID."""
    return f"CLM-{uuid.uuid4().hex[:8].upper()}"


def generate_patient_records(patient_id: str, n_days: int = 5) -> list[MedicalRecord]:
    """Generate medical records for a patient over a period of days.

    Args:
        patient_id: Patient identifier
        n_days: Number of days to generate records for

    Returns:
        List of MedicalRecord objects
    """
    records = []
    base_date = datetime.now() - timedelta(days=n_days)
    record_types = list(TEMPLATES.keys())

    for day in range(n_days):
        # Generate 2-4 records per day
        n_records = random.randint(2, 4)
        day_date = base_date + timedelta(days=day, hours=random.randint(8, 18))

        for i in range(n_records):
            record_type = random.choice(record_types)
            template = random.choice(TEMPLATES[record_type])

            record = MedicalRecord(
                record_id=generate_record_id(),
                patient_id=patient_id,
                record_type=record_type,
                author=template["author"],
                record_datetime=day_date + timedelta(hours=i),
                content=template["content"],
            )
            records.append(record)

    # Sort by datetime
    records.sort(key=lambda r: r.record_datetime)
    return records


def generate_contradiction_case() -> list[MedicalRecord]:
    """Generate medical records containing contradictory claims.

    Contradictions include:
    - Operative note says "no complications" but nursing record says patient has fever/pain
    - Operative note says "no blood transfusion" but nursing record indicates transfusion
    - Doctor claims "absolute bed rest" but nursing record says patient ambulated

    Returns:
        List of MedicalRecord objects with intentional contradictions
    """
    base_date = datetime.now() - timedelta(days=3)
    records = []

    # Day 1: Pre-operative
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.PROGRESS_NOTE,
        author="张明华",
        record_datetime=base_date,
        content='患者因"胆囊结石伴慢性胆囊炎"入院，入院后完善相关检查，无手术禁忌症。向患者及家属交代病情及手术风险，患者表示理解并签署知情同意书。拟明日行腹腔镜胆囊切除术。',
    ))

    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.ORDER,
        author="张明华",
        record_datetime=base_date,
        content="长期医嘱：II级护理，普通饮食。临时医嘱：明日8:00在全麻下行腹腔镜胆囊切除术，术前禁食水，术前30分钟阿托品0.5mg im。",
    ))

    # Day 2: Surgery - claims NO complications
    surgery_date = base_date + timedelta(days=1, hours=10)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.OPERATIVE_NOTE,
        author="张明华",
        record_datetime=surgery_date,
        content="在全麻下行腹腔镜胆囊切除术。手术经过：常规消毒铺巾，取脐上缘弧形切口，气腹建立后置入腹腔镜。探查腹腔见胆囊大小约8cm×4cm，壁厚约0.3cm，胆囊三角关系清晰。顺利切除胆囊，术中出血约20ml，未输血。手术顺利，术后患者安返病房。",
    ))

    # Day 2 evening: Nursing record - CONTRADICTS with no complications
    evening_date = surgery_date + timedelta(hours=6)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.NURSING_RECORD,
        author="赵红",
        record_datetime=evening_date,
        content="患者术后返回病房，神志清，精神差，生命体征平稳。术后6小时血压波动在120-135/70-85mmHg，心率72-88次/分。但患者诉切口疼痛剧烈，NRS评分7分，体温38.6°C，物理降温后效果不佳。切口敷料可见渗血约5ml。遵医嘱给予补液、抗感染、解热镇痛治疗。",
    ))

    # Day 3: Progress note - CONTRADICTS with no complications
    day3_date = base_date + timedelta(days=2, hours=9)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.PROGRESS_NOTE,
        author="张明华",
        record_datetime=day3_date,
        content="患者术后第一天，生命体征平稳，切口愈合良好，无红肿渗出。术后恢复顺利，无并发症发生。继续当前治疗方案，密切观察。",
    ))

    # Day 3 morning nursing - CONTRADICTS with "no complications"
    day3_nurse_date = base_date + timedelta(days=2, hours=7)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.NURSING_RECORD,
        author="孙燕",
        record_datetime=day3_nurse_date,
        content="术后第二天早晨，患者仍诉切口疼痛，NRS评分5分，夜间睡眠差。体温38.2°C，遵医嘱给予冰袋物理降温。切口换药见切口周围红肿，有淡黄色渗液约3ml。已通知值班医师，予以加强抗感染治疗。",
    ))

    # Day 3 Lab result - CONTRADICTS with normal recovery
    day3_lab_date = base_date + timedelta(days=2, hours=8)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.LAB_RESULT,
        author="检验科",
        record_datetime=day3_lab_date,
        content="血常规：白细胞15.2×10^9/L↑，中性粒细胞比例88%↑，血红蛋白95g/L↓，血小板180×10^9/L。C反应蛋白128mg/L↑。降钙素原0.8ng/ml↑。提示可能存在术后感染及贫血，需密切监测。",
    ))

    # Day 4: Discharge summary - claims smooth recovery
    day4_date = base_date + timedelta(days=3, hours=10)
    records.append(MedicalRecord(
        record_id=generate_record_id(),
        patient_id="CONTRA-P001",
        record_type=RecordType.DISCHARGE_SUMMARY,
        author="张明华",
        record_datetime=day4_date,
        content='患者因"胆囊结石伴慢性胆囊炎"入院。入院后完善检查，在全麻下行腹腔镜胆囊切除术，手术顺利，术后恢复良好，住院4天出院。出院诊断：胆囊结石伴慢性胆囊炎。出院医嘱：注意休息，低脂饮食，1周后门诊复查。',
    ))

    records.sort(key=lambda r: r.record_datetime)
    return records


def save_to_json(records: list[MedicalRecord], filepath: str | Path) -> None:
    """Save medical records to a JSON file.

    Args:
        records: List of MedicalRecord objects
        filepath: Path to save the JSON file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = [record.model_dump(mode="json") for record in records]

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_from_json(filepath: str | Path) -> list[MedicalRecord]:
    """Load medical records from a JSON file.

    Args:
        filepath: Path to the JSON file

    Returns:
        List of MedicalRecord objects
    """
    filepath = Path(filepath)

    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for item in data:
        # Handle datetime parsing
        if isinstance(item.get("record_datetime"), str):
            item["record_datetime"] = datetime.fromisoformat(item["record_datetime"])
        records.append(MedicalRecord(**item))

    return records


def create_sample_files() -> None:
    """Create sample JSON files in the data directory."""
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)

    # Generate normal case
    normal_records = generate_patient_records("NORMAL-P001", n_days=5)
    save_to_json(normal_records, data_dir / "sample_normal.json")

    # Generate contradiction case
    contradiction_records = generate_contradiction_case()
    save_to_json(contradiction_records, data_dir / "sample_contradiction.json")


if __name__ == "__main__":
    create_sample_files()
    print("Sample files created successfully!")
