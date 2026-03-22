/**
 * 病历张力检测系统 - Web前端
 *
 * 功能：
 * - 调用 /analyze API 进行单患者分析
 * - 展示张力报告（矛盾列表、严重程度颜色编码）
 * - 加载动画（分析中显示 spinner）
 * - 错误处理（网络错误、LLM超时）
 * - 历史记录（localStorage 保存最近10次分析结果）
 */

const API_BASE = 'http://localhost:8000';
const HISTORY_KEY = 'tension_detector_history';
const MAX_HISTORY = 10;

// Record type to Chinese mapping
const RECORD_TYPE_MAP = {
    'OPERATIVE_NOTE': '手术记录',
    'NURSING_RECORD': '护理记录',
    'PROGRESS_NOTE': '病程记录',
    'DISCHARGE_SUMMARY': '出院小结',
    'ORDER': '医嘱',
    'LAB_RESULT': '检验结果',
    'OTHER': '其他'
};

// Claim type to Chinese mapping
const CLAIM_TYPE_MAP = {
    'SYMPTOM': '症状',
    'DIAGNOSIS': '诊断',
    'SURGERY': '手术',
    'COMPLICATION': '并发症',
    'NURSING_EVENT': '护理事件',
    'DISCHARGE_STATUS': '出院状态',
    'OTHER': '其他'
};

// DOM Elements
const patientIdInput = document.getElementById('patient-id');
const recordsInput = document.getElementById('records-input');
const btnLoadSample = document.getElementById('btn-load-sample');
const btnAnalyze = document.getElementById('btn-analyze');
const btnClear = document.getElementById('btn-clear');
const resultSection = document.getElementById('result-section');
const errorSection = document.getElementById('error-section');
const loadingSpinner = document.getElementById('loading-spinner');
const contradictionsList = document.getElementById('contradictions-list');
const noContradictions = document.getElementById('no-contradictions');
const errorMessage = document.getElementById('error-message');
const historyList = document.getElementById('history-list');
const historyCount = document.getElementById('history-count');

// Score badge elements
const scoreBadge = document.getElementById('score-badge');
const tensionScore = document.getElementById('tension-score');
const reportPatientId = document.getElementById('report-patient-id');
const reportTotalRecords = document.getElementById('report-total-records');
const reportTotalClaims = document.getElementById('report-total-claims');
const reportGeneratedAt = document.getElementById('report-generated-at');

// Export button elements
const btnExportJson = document.getElementById('btn-export-json');
const btnExportCsv = document.getElementById('btn-export-csv');
const btnExportHtml = document.getElementById('btn-export-html');

// Store last report for export
let lastReport = null;

// Sample data
const SAMPLE_RECORDS = [
    {
        record_id: 'REC-27C5AAA7',
        patient_id: 'CONTRA-P001',
        record_type: 'PROGRESS_NOTE',
        author: '张明华',
        record_datetime: '2026-03-20T02:32:41.028803',
        content: '患者因"胆囊结石伴慢性胆囊炎"入院，入院后完善相关检查，无手术禁忌症。向患者及家属交代病情及手术风险，患者表示理解并签署知情同意书。拟明日行腹腔镜胆囊切除术。'
    },
    {
        record_id: 'REC-4EF0A123',
        patient_id: 'CONTRA-P001',
        record_type: 'ORDER',
        author: '张明华',
        record_datetime: '2026-03-20T02:32:41.028803',
        content: '长期医嘱：II级护理，普通饮食。临时医嘱：明日8:00在全麻下行腹腔镜胆囊切除术，术前禁食水，术前30分钟阿托品0.5mg im。'
    },
    {
        record_id: 'REC-94402DAD',
        patient_id: 'CONTRA-P001',
        record_type: 'OPERATIVE_NOTE',
        author: '张明华',
        record_datetime: '2026-03-21T12:32:41.028803',
        content: '在全麻下行腹腔镜胆囊切除术。手术经过：常规消毒铺巾，取脐上缘弧形切口，气腹建立后置入腹腔镜。探查腹腔见胆囊大小约8cm×4cm，壁厚约0.3cm，胆囊三角关系清晰。顺利切除胆囊，术中出血约20ml，未输血。手术顺利，术后患者安返病房。'
    },
    {
        record_id: 'REC-F8EA84C3',
        patient_id: 'CONTRA-P001',
        record_type: 'NURSING_RECORD',
        author: '赵红',
        record_datetime: '2026-03-21T18:32:41.028803',
        content: '患者术后返回病房，神志清，精神差，生命体征平稳。术后6小时血压波动在120-135/70-85mmHg，心率72-88次/分。但患者诉切口疼痛剧烈，NRS评分7分，体温38.6°C，物理降温后效果不佳。切口敷料可见渗血约5ml。遵医嘱给予补液、抗感染、解热镇痛治疗。'
    },
    {
        record_id: 'REC-62697D0A',
        patient_id: 'CONTRA-P001',
        record_type: 'NURSING_RECORD',
        author: '孙燕',
        record_datetime: '2026-03-22T09:32:41.028803',
        content: '术后第二天早晨，患者仍诉切口疼痛，NRS评分5分，夜间睡眠差。体温38.2°C，遵医嘱给予冰袋物理降温。切口换药见切口周围红肿，有淡黄色渗液约3ml。已通知值班医师，予以加强抗感染治疗。'
    },
    {
        record_id: 'REC-C4106EFD',
        patient_id: 'CONTRA-P001',
        record_type: 'LAB_RESULT',
        author: '检验科',
        record_datetime: '2026-03-22T10:32:41.028803',
        content: '血常规：白细胞15.2×10^9/L↑，中性粒细胞比例88%↑，血红蛋白95g/L↓，血小板180×10^9/L。C反应蛋白128mg/L↑。降钙素原0.8ng/ml↑。提示可能存在术后感染及贫血，需密切监测。'
    },
    {
        record_id: 'REC-A101CC1C',
        patient_id: 'CONTRA-P001',
        record_type: 'PROGRESS_NOTE',
        author: '张明华',
        record_datetime: '2026-03-22T11:32:41.028803',
        content: '患者术后第一天，生命体征平稳，切口愈合良好，无红肿渗出。术后恢复顺利，无并发症发生。继续当前治疗方案，密切观察。'
    },
    {
        record_id: 'REC-F788DD02',
        patient_id: 'CONTRA-P001',
        record_type: 'DISCHARGE_SUMMARY',
        author: '张明华',
        record_datetime: '2026-03-23T12:32:41.028803',
        content: '患者因"胆囊结石伴慢性胆囊炎"入院。入院后完善检查，在全麻下行腹腔镜胆囊切除术，手术顺利，术后恢复良好，住院4天出院。出院诊断：胆囊结石伴慢性胆囊炎。出院医嘱：注意休息，低脂饮食，1周后门诊复查。'
    }
];

// Event Listeners
btnLoadSample.addEventListener('click', loadSampleData);
btnAnalyze.addEventListener('click', analyzePatient);
btnClear.addEventListener('click', clearForm);
btnExportJson.addEventListener('click', () => exportReport('json'));
btnExportCsv.addEventListener('click', () => exportReport('csv'));
btnExportHtml.addEventListener('click', () => exportReport('html'));

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadHistory();
});

/**
 * Load sample data into the form
 */
function loadSampleData() {
    patientIdInput.value = 'CONTRA-P001';
    recordsInput.value = JSON.stringify(SAMPLE_RECORDS, null, 2);
}

/**
 * Clear the form
 */
function clearForm() {
    patientIdInput.value = '';
    recordsInput.value = '';
    hideResult();
    hideError();
}

/**
 * Analyze patient records
 */
async function analyzePatient() {
    const patientId = patientIdInput.value.trim();
    let records;

    // Validate inputs
    if (!patientId) {
        showError('请输入患者ID');
        return;
    }

    if (!recordsInput.value.trim()) {
        showError('请输入病历记录');
        return;
    }

    try {
        records = JSON.parse(recordsInput.value.trim());
        if (!Array.isArray(records) || records.length === 0) {
            showError('病历记录必须是包含至少一条记录的非空数组');
            return;
        }
    } catch (e) {
        showError(`JSON解析错误: ${e.message}`);
        return;
    }

    // Show loading
    showLoading();
    hideError();
    hideResult();

    try {
        const response = await callAnalyzeAPI(patientId, records);
        displayResult(response);
        saveToHistory(patientId, records, response);
    } catch (error) {
        hideLoading();
        showError(`分析失败: ${error.message}`);
    }
}

/**
 * Call the /analyze API
 */
async function callAnalyzeAPI(patientId, records) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000); // 60s timeout

    try {
        const response = await fetch(`${API_BASE}/analyze`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                patient_id: patientId,
                records: records,
                enable_llm_detection: false, // Default to rule-based for web UI
                llm_model: 'gpt-4o-mini',
                llm_temperature: 0.1,
                time_window_hours: 72
            }),
            signal: controller.signal
        });

        clearTimeout(timeoutId);

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `HTTP ${response.status}: ${response.statusText}`);
        }

        return await response.json();
    } catch (error) {
        clearTimeout(timeoutId);
        if (error.name === 'AbortError') {
            throw new Error('请求超时（60秒），请稍后重试');
        }
        throw error;
    }
}

/**
 * Display analysis result
 */
function displayResult(report) {
    hideLoading();

    // Store report for export
    lastReport = report;

    // Update header info
    tensionScore.textContent = report.tension_score.toFixed(2);
    reportPatientId.textContent = report.patient_id;
    reportTotalRecords.textContent = report.total_records;
    reportTotalClaims.textContent = report.total_claims;
    reportGeneratedAt.textContent = formatDateTime(new Date(report.generated_at));

    // Update score badge color based on severity
    updateScoreBadgeColor(report.tension_score);

    // Clear previous results
    contradictionsList.innerHTML = '';

    if (!report.contradiction_pairs || report.contradiction_pairs.length === 0) {
        noContradictions.classList.remove('hidden');
    } else {
        noContradictions.classList.add('hidden');

        // Sort by severity descending
        const sortedPairs = [...report.contradiction_pairs].sort((a, b) => b.severity - a.severity);

        sortedPairs.forEach(pair => {
            const card = createContradictionCard(pair);
            contradictionsList.appendChild(card);
        });
    }

    resultSection.classList.remove('hidden');
}

/**
 * Create a contradiction card element
 */
function createContradictionCard(pair) {
    const card = document.createElement('div');
    card.className = 'contradiction-card';

    const severityClass = `severity-${pair.severity}`;

    card.innerHTML = `
        <div class="contradiction-header">
            <span class="contradiction-type">${escapeHtml(pair.contradiction_type)}</span>
            <span class="severity-badge ${severityClass}">严重程度 ${pair.severity}/5</span>
        </div>
        <div class="claim-pair">
            <div class="claim-box">
                <span class="claim-label">主张 A</span>
                <div class="claim-type">${escapeHtml(CLAIM_TYPE_MAP[pair.claim_a.claim_type] || pair.claim_a.claim_type)}</div>
                <div class="claim-subject">${escapeHtml(pair.claim_a.subject)}</div>
                <div class="claim-predicate">${escapeHtml(pair.claim_a.predicate)}</div>
                ${pair.claim_a.details ? `<div class="claim-details">${escapeHtml(pair.claim_a.details)}</div>` : ''}
            </div>
            <div class="claim-box">
                <span class="claim-label">主张 B</span>
                <div class="claim-type">${escapeHtml(CLAIM_TYPE_MAP[pair.claim_b.claim_type] || pair.claim_b.claim_type)}</div>
                <div class="claim-subject">${escapeHtml(pair.claim_b.subject)}</div>
                <div class="claim-predicate">${escapeHtml(pair.claim_b.predicate)}</div>
                ${pair.claim_b.details ? `<div class="claim-details">${escapeHtml(pair.claim_b.details)}</div>` : ''}
            </div>
        </div>
        <div class="explanation-box">
            <div class="explanation-label">解释</div>
            <div class="explanation-text">${escapeHtml(pair.explanation)}</div>
            <span class="explainable-tag ${pair.is_explainable}">
                ${pair.is_explainable ? '可解释' : '难以解释'}
            </span>
        </div>
    `;

    return card;
}

/**
 * Update score badge color based on tension score
 */
function updateScoreBadgeColor(score) {
    let bgColor, textColor;

    if (score < 3) {
        bgColor = 'linear-gradient(135deg, #10b981 0%, #059669 100%)'; // Green
    } else if (score < 6) {
        bgColor = 'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)'; // Yellow/Orange
    } else if (score < 10) {
        bgColor = 'linear-gradient(135deg, #f97316 0%, #ea580c 100%)'; // Orange
    } else {
        bgColor = 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)'; // Red
    }

    scoreBadge.style.background = bgColor;
}

/**
 * Show loading spinner
 */
function showLoading() {
    loadingSpinner.classList.remove('hidden');
    btnAnalyze.disabled = true;
    btnLoadSample.disabled = true;
    btnClear.disabled = true;
}

/**
 * Hide loading spinner
 */
function hideLoading() {
    loadingSpinner.classList.add('hidden');
    btnAnalyze.disabled = false;
    btnLoadSample.disabled = false;
    btnClear.disabled = false;
}

/**
 * Show error message
 */
function showError(message) {
    errorMessage.textContent = message;
    errorSection.classList.remove('hidden');
}

/**
 * Hide error message
 */
function hideError() {
    errorSection.classList.add('hidden');
}

/**
 * Hide result section
 */
function hideResult() {
    resultSection.classList.add('hidden');
}

/**
 * Save analysis to localStorage history
 */
function saveToHistory(patientId, records, result) {
    const history = getHistory();

    const entry = {
        id: Date.now(),
        patientId: patientId,
        records: records,
        result: result,
        timestamp: new Date().toISOString()
    };

    history.unshift(entry);

    // Keep only last MAX_HISTORY entries
    while (history.length > MAX_HISTORY) {
        history.pop();
    }

    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    loadHistory();
}

/**
 * Get history from localStorage
 */
function getHistory() {
    try {
        const data = localStorage.getItem(HISTORY_KEY);
        return data ? JSON.parse(data) : [];
    } catch {
        return [];
    }
}

/**
 * Load and display history
 */
function loadHistory() {
    const history = getHistory();

    if (history.length === 0) {
        historyList.innerHTML = '<p style="color: var(--gray-500); text-align: center; padding: 16px;">暂无历史记录</p>';
        historyCount.textContent = '';
        return;
    }

    historyCount.textContent = `(${history.length}/${MAX_HISTORY})`;

    historyList.innerHTML = history.map(entry => `
        <div class="history-item" data-id="${entry.id}">
            <div>
                <div class="history-item-patient">${escapeHtml(entry.patientId)}</div>
                <div class="history-item-meta">${entry.result.contradiction_pairs?.length || 0} 个矛盾 | ${entry.result.total_records} 条记录</div>
            </div>
            <div style="text-align: right;">
                <div class="history-item-score">${(entry.result.tension_score || 0).toFixed(2)}</div>
                <div class="history-item-time">${formatRelativeTime(entry.timestamp)}</div>
            </div>
        </div>
    `).join('');

    // Add click handlers
    historyList.querySelectorAll('.history-item').forEach(item => {
        item.addEventListener('click', () => {
            const id = parseInt(item.dataset.id);
            const entry = history.find(h => h.id === id);
            if (entry) {
                loadHistoryEntry(entry);
            }
        });
    });
}

/**
 * Load a history entry into the form
 */
function loadHistoryEntry(entry) {
    patientIdInput.value = entry.patientId;
    recordsInput.value = JSON.stringify(entry.records, null, 2);
    displayResult(entry.result);
}

/**
 * Format date/time
 */
function formatDateTime(date) {
    return date.toLocaleString('zh-CN', {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
}

/**
 * Format relative time (e.g., "2分钟前")
 */
function formatRelativeTime(timestamp) {
    const now = Date.now();
    const time = new Date(timestamp).getTime();
    const diff = now - time;

    const minutes = Math.floor(diff / 60000);
    const hours = Math.floor(diff / 3600000);
    const days = Math.floor(diff / 86400000);

    if (minutes < 1) return '刚刚';
    if (minutes < 60) return `${minutes}分钟前`;
    if (hours < 24) return `${hours}小时前`;
    return `${days}天前`;
}

/**
 * Escape HTML to prevent XSS
 */
function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Export report in the specified format
 */
function exportReport(format) {
    if (!lastReport) {
        alert('请先进行分析后再导出报告');
        return;
    }

    if (format === 'json') {
        exportAsJson();
    } else if (format === 'csv') {
        exportAsCsv();
    } else if (format === 'html') {
        exportAsHtml();
    }
}

/**
 * Export report as JSON file
 */
function exportAsJson() {
    const jsonStr = JSON.stringify(lastReport, null, 2);
    downloadFile(jsonStr, `tension_report_${lastReport.patient_id}_${getTimestamp()}.json`, 'application/json');
}

/**
 * Export report as CSV file
 */
function exportAsCsv() {
    const fieldnames = [
        'patient_id', 'total_records', 'total_claims', 'tension_score',
        'pair_id', 'contradiction_type', 'severity', 'is_explainable',
        'claim_a_type', 'claim_a_subject', 'claim_a_predicate', 'claim_a_details',
        'claim_b_type', 'claim_b_subject', 'claim_b_predicate', 'claim_b_details',
        'explanation'
    ];

    let csvContent = fieldnames.join(',') + '\n';

    if (lastReport.contradiction_pairs && lastReport.contradiction_pairs.length > 0) {
        lastReport.contradiction_pairs.forEach(pair => {
            const row = [
                escapeCsv(lastReport.patient_id),
                lastReport.total_records,
                lastReport.total_claims,
                lastReport.tension_score.toFixed(2),
                escapeCsv(pair.pair_id),
                escapeCsv(pair.contradiction_type),
                pair.severity,
                pair.is_explainable ? '是' : '否',
                escapeCsv(pair.claim_a.claim_type),
                escapeCsv(pair.claim_a.subject),
                escapeCsv(pair.claim_a.predicate),
                escapeCsv(pair.claim_a.details || ''),
                escapeCsv(pair.claim_b.claim_type),
                escapeCsv(pair.claim_b.subject),
                escapeCsv(pair.claim_b.predicate),
                escapeCsv(pair.claim_b.details || ''),
                escapeCsv(pair.explanation)
            ];
            csvContent += row.join(',') + '\n';
        });
    } else {
        // No contradictions
        const row = [
            escapeCsv(lastReport.patient_id),
            lastReport.total_records,
            lastReport.total_claims,
            lastReport.tension_score.toFixed(2),
            '', '', '', '',
            '', '', '', '',
            '', '', '', '',
            '未检测到矛盾对'
        ];
        csvContent += row.join(',') + '\n';
    }

    downloadFile(csvContent, `tension_report_${lastReport.patient_id}_${getTimestamp()}.csv`, 'text/csv');
}

/**
 * Export report as HTML file
 */
function exportAsHtml() {
    const label = getTensionLabel(lastReport.tension_score);
    const scoreColor = getScoreColor(lastReport.tension_score);
    const generatedAt = new Date(lastReport.generated_at).toLocaleString('zh-CN');

    // Build severity breakdown
    const severityBreakdown = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0};
    if (lastReport.contradiction_pairs) {
        lastReport.contradiction_pairs.forEach(p => {
            if (severityBreakdown[p.severity] !== undefined) {
                severityBreakdown[p.severity]++;
            }
        });
    }

    // Build contradiction rows
    let contradictionRows = '';
    if (lastReport.contradiction_pairs && lastReport.contradiction_pairs.length > 0) {
        const sortedPairs = [...lastReport.contradiction_pairs].sort((a, b) => b.severity - a.severity);
        sortedPairs.forEach(pair => {
            const stars = '★'.repeat(pair.severity) + '☆'.repeat(5 - pair.severity);
            contradictionRows += `
                <tr>
                    <td>${escapeHtml(pair.contradiction_type)}</td>
                    <td><span class="severity-${pair.severity}">${stars} (${pair.severity}/5)</span></td>
                    <td>${escapeHtml(pair.claim_a.claim_type)}</td>
                    <td>${escapeHtml(pair.claim_a.subject)}</td>
                    <td>${escapeHtml(pair.claim_a.predicate)}</td>
                    <td>${escapeHtml(pair.claim_b.claim_type)}</td>
                    <td>${escapeHtml(pair.claim_b.subject)}</td>
                    <td>${escapeHtml(pair.claim_b.predicate)}</td>
                    <td>${escapeHtml(pair.explanation)}</td>
                    <td>${pair.is_explainable ? '是' : '否'}</td>
                </tr>
            `;
        });
    }

    const html = `<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>病历张力报告 - ${escapeHtml(lastReport.patient_id)}</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.6; color: #1f2937; background: #f9fafb; }
        .container { max-width: 1000px; margin: 0 auto; padding: 20px; }
        .cover { background: linear-gradient(135deg, #1e3a5f, #2563eb); color: white; padding: 40px; border-radius: 12px; text-align: center; margin-bottom: 24px; }
        .cover h1 { font-size: 28px; margin-bottom: 8px; }
        .score-badge { display: inline-block; background: ${scoreColor}; color: white; padding: 16px 32px; border-radius: 50%; font-size: 36px; font-weight: bold; margin-bottom: 16px; }
        .score-label { display: block; font-size: 14px; opacity: 0.9; }
        .report-meta { display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; margin-top: 16px; }
        .report-meta span { background: rgba(255,255,255,0.2); padding: 6px 14px; border-radius: 20px; font-size: 14px; }
        .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 24px; }
        .card { background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }
        .card h3 { font-size: 13px; color: #6b7280; margin-bottom: 8px; }
        .card .value { font-size: 28px; font-weight: bold; }
        table { width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        th { background: #1e3a5f; color: white; padding: 12px 8px; text-align: left; font-size: 12px; }
        td { padding: 10px 8px; border-bottom: 1px solid #e5e7eb; font-size: 13px; vertical-align: top; }
        tr:last-child td { border-bottom: none; }
        .severity-1 { background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 4px; }
        .severity-2 { background: #fef9c3; color: #854d0e; padding: 2px 8px; border-radius: 4px; }
        .severity-3 { background: #fed7aa; color: #9a3412; padding: 2px 8px; border-radius: 4px; }
        .severity-4 { background: #fecaca; color: #b91c1c; padding: 2px 8px; border-radius: 4px; }
        .severity-5 { background: #fca5a5; color: #991b1b; padding: 2px 8px; border-radius: 4px; }
        .footer { text-align: center; padding: 16px; color: #9ca3af; font-size: 12px; margin-top: 24px; }
        @media print { body { background: white; } .cover { box-shadow: none; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="cover">
            <h1>🏥 病历张力检测报告</h1>
            <div class="score-badge">
                <span class="score-label">张力评分</span>
                ${lastReport.tension_score.toFixed(2)}
            </div>
            <p style="font-size: 18px; margin-bottom: 8px;">${label}</p>
            <div class="report-meta">
                <span>👤 ${escapeHtml(lastReport.patient_id)}</span>
                <span>📋 ${lastReport.total_records} 条记录</span>
                <span>💡 ${lastReport.total_claims} 条主张</span>
                <span>⏰ ${generatedAt}</span>
            </div>
        </div>

        <div class="summary-cards">
            <div class="card"><h3>张力评分</h3><div class="value" style="color: ${scoreColor}">${lastReport.tension_score.toFixed(2)}</div></div>
            <div class="card"><h3>矛盾对数量</h3><div class="value">${lastReport.contradiction_pairs ? lastReport.contradiction_pairs.length : 0}</div></div>
            <div class="card"><h3>病历记录数</h3><div class="value">${lastReport.total_records}</div></div>
            <div class="card"><h3>提取主张数</h3><div class="value">${lastReport.total_claims}</div></div>
        </div>

        <table>
            <thead>
                <tr>
                    <th>矛盾类型</th>
                    <th>严重程度</th>
                    <th>主张A类型</th>
                    <th>主张A主体</th>
                    <th>主张A描述</th>
                    <th>主张B类型</th>
                    <th>主张B主体</th>
                    <th>主张B描述</th>
                    <th>解释</th>
                    <th>可解释</th>
                </tr>
            </thead>
            <tbody>
                ${contradictionRows || '<tr><td colspan="10" style="text-align:center;padding:40px;color:#6b7280;">未检测到矛盾对</td></tr>'}
            </tbody>
        </table>

        <div class="footer">
            <p>由病历张力检测系统自动生成 | 仅供参考，实际使用请遵循医院规定</p>
            <p>生成时间：${generatedAt}</p>
        </div>
    </div>
</body>
</html>`;

    downloadFile(html, `tension_report_${lastReport.patient_id}_${getTimestamp()}.html`, 'text/html');
}

/**
 * Escape a value for CSV format
 */
function escapeCsv(value) {
    if (value === null || value === undefined) return '';
    const str = String(value);
    if (str.includes(',') || str.includes('"') || str.includes('\n')) {
        return '"' + str.replace(/"/g, '""') + '"';
    }
    return str;
}

/**
 * Get tension label for a score
 */
function getTensionLabel(score) {
    if (score < 3) return '低张力';
    if (score < 6) return '中张力';
    if (score < 10) return '高张力';
    return '极高张力';
}

/**
 * Get color for tension score
 */
function getScoreColor(score) {
    if (score < 3) return '#10b981';
    if (score < 6) return '#f59e0b';
    if (score < 10) return '#f97316';
    return '#ef4444';
}

/**
 * Get timestamp string for filenames
 */
function getTimestamp() {
    const now = new Date();
    return now.toISOString().slice(0, 19).replace(/[:-]/g, '').replace('T', '_');
}

/**
 * Download a file with given content
 */
function downloadFile(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
}
