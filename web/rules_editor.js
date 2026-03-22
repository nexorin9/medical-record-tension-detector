/**
 * 规则编辑器 - Web前端
 *
 * 功能：
 * - 表格展示所有规则
 * - 添加/编辑/删除规则
 * - 启用/禁用规则
 * - 规则测试功能
 * - 规则导入/导出YAML
 * - 规则变更历史
 * - 内置规则锁定功能
 */

const API_BASE = 'http://localhost:8000';
const HISTORY_KEY = 'rule_editor_history';
const MAX_HISTORY = 50;
const BUILT_IN_RULES = ['R001', 'R002', 'R003', 'R004', 'R005', 'R006', 'R007', 'R008', 'R009', 'R010'];

// Claim type mapping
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
const rulesTableBody = document.getElementById('rules-tbody');
const rulesTable = document.getElementById('rules-table');
const loadingRules = document.getElementById('loading-rules');
const noRules = document.getElementById('no-rules');
const filterEnabled = document.getElementById('filter-enabled');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');

// Buttons
const btnRefresh = document.getElementById('btn-refresh');
const btnAddRule = document.getElementById('btn-add-rule');
const btnExport = document.getElementById('btn-export');
const btnImport = document.getElementById('btn-import');

// Rule Modal
const ruleModal = document.getElementById('rule-modal');
const modalTitle = document.getElementById('modal-title');
const ruleForm = document.getElementById('rule-form');
const editRuleId = document.getElementById('edit-rule-id');
const btnCloseModal = document.getElementById('btn-close-modal');
const btnCancelModal = document.getElementById('btn-cancel-modal');
const btnSaveRule = document.getElementById('btn-save-rule');

// Import Modal
const importModal = document.getElementById('import-modal');
const importText = document.getElementById('import-text');
const btnCloseImportModal = document.getElementById('btn-close-import-modal');
const btnCancelImport = document.getElementById('btn-cancel-import');
const btnConfirmImport = document.getElementById('btn-confirm-import');

// Test Section
const testClaimA = document.getElementById('test-claim-a');
const testClaimB = document.getElementById('test-claim-b');
const testTypeA = document.getElementById('test-type-a');
const testTypeB = document.getElementById('test-type-b');
const btnTestRules = document.getElementById('btn-test-rules');
const btnClearTest = document.getElementById('btn-clear-test');
const testResults = document.getElementById('test-results');
const testResultsList = document.getElementById('test-results-list');
const testLoading = document.getElementById('test-loading');

// History
const ruleHistoryList = document.getElementById('rule-history-list');

// State
let allRules = [];

// Event Listeners
btnRefresh.addEventListener('click', loadRules);
btnAddRule.addEventListener('click', openAddModal);
btnExport.addEventListener('click', exportRules);
btnImport.addEventListener('click', openImportModal);

btnCloseModal.addEventListener('click', closeModal);
btnCancelModal.addEventListener('click', closeModal);
btnSaveRule.addEventListener('click', saveRule);

btnCloseImportModal.addEventListener('click', closeImportModal);
btnCancelImport.addEventListener('click', closeImportModal);
btnConfirmImport.addEventListener('click', importRules);

btnTestRules.addEventListener('click', testRules);
btnClearTest.addEventListener('click', clearTest);

filterEnabled.addEventListener('change', renderRules);

// Modal overlay clicks
ruleModal.querySelector('.modal-overlay').addEventListener('click', closeModal);
importModal.querySelector('.modal-overlay').addEventListener('click', closeImportModal);

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadRules();
    loadHistory();
});

/**
 * Load rules from API
 */
async function loadRules() {
    showLoading();
    hideError();

    try {
        const response = await fetch(`${API_BASE}/contradiction-rules`);
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${response.statusText}`);
        }
        allRules = await response.json();
        renderRules();
    } catch (error) {
        showError(`加载规则失败: ${error.message}`);
        console.error('Failed to load rules:', error);
    } finally {
        hideLoading();
    }
}

/**
 * Render rules table
 */
function renderRules() {
    const showEnabledOnly = filterEnabled.checked;
    const rules = showEnabledOnly ? allRules.filter(r => r.enabled) : allRules;

    if (rules.length === 0) {
        rulesTable.classList.add('hidden');
        noRules.classList.remove('hidden');
        return;
    }

    rulesTable.classList.remove('hidden');
    noRules.classList.add('hidden');

    rulesTableBody.innerHTML = rules.map(rule => {
        const isBuiltIn = BUILT_IN_RULES.includes(rule.rule_id);
        const severityDots = Array.from({ length: 5 }, (_, i) =>
            `<span class="severity-dot ${i < rule.severity ? `active severity-${rule.severity}` : ''}"></span>`
        ).join('');

        return `
            <tr data-rule-id="${escapeHtml(rule.rule_id)}">
                <td>
                    <span class="rule-id-cell">${escapeHtml(rule.rule_id)}</span>
                    ${isBuiltIn ? '<span class="lock-icon" title="内置规则">🔒</span>' : ''}
                </td>
                <td>${escapeHtml(rule.name)}</td>
                <td>${rule.claim_type_a ? escapeHtml(CLAIM_TYPE_MAP[rule.claim_type_a] || rule.claim_type_a) : '-'}</td>
                <td>${rule.claim_type_b ? escapeHtml(CLAIM_TYPE_MAP[rule.claim_type_b] || rule.claim_type_b) : '-'}</td>
                <td class="pattern-cell" title="${escapeHtml(rule.pattern_a)}">${escapeHtml(rule.pattern_a)}</td>
                <td class="pattern-cell" title="${escapeHtml(rule.pattern_b)}">${escapeHtml(rule.pattern_b)}</td>
                <td>${escapeHtml(rule.contradiction_type)}</td>
                <td class="severity-cell">
                    <div class="severity-indicator" title="严重程度 ${rule.severity}/5">
                        ${severityDots}
                    </div>
                </td>
                <td>
                    <span class="status-badge ${rule.enabled ? 'enabled' : 'disabled'}">
                        ${rule.enabled ? '启用' : '禁用'}
                    </span>
                </td>
                <td>
                    <div class="action-buttons">
                        ${!isBuiltIn ? `
                            <button class="action-btn edit" onclick="editRule('${escapeHtml(rule.rule_id)}')">编辑</button>
                            <button class="action-btn ${rule.enabled ? 'toggle' : 'toggle'}"
                                    onclick="toggleRule('${escapeHtml(rule.rule_id)}', ${!rule.enabled})">
                                ${rule.enabled ? '禁用' : '启用'}
                            </button>
                            <button class="action-btn delete" onclick="deleteRule('${escapeHtml(rule.rule_id)}')"
                                    title="${isBuiltIn ? '内置规则不可删除' : '删除规则'}">
                                删除
                            </button>
                        ` : `
                            <button class="action-btn edit" onclick="editRule('${escapeHtml(rule.rule_id)}')">查看</button>
                            <button class="action-btn toggle" onclick="toggleRule('${escapeHtml(rule.rule_id)}', ${!rule.enabled})"
                                    ${!rule.enabled ? '' : 'disabled title="内置规则不可禁用"'}">
                                ${rule.enabled ? '禁用' : '启用'}
                            </button>
                            <button class="action-btn delete" disabled title="内置规则不可删除">删除</button>
                        `}
                    </div>
                </td>
            </tr>
        `;
    }).join('');
}

/**
 * Open add rule modal
 */
function openAddModal() {
    modalTitle.textContent = '添加规则';
    editRuleId.value = '';
    ruleForm.reset();
    document.getElementById('rule-enabled').checked = true;
    ruleModal.classList.remove('hidden');
}

/**
 * Edit rule
 */
function editRule(ruleId) {
    const rule = allRules.find(r => r.rule_id === ruleId);
    if (!rule) return;

    modalTitle.textContent = '编辑规则';
    editRuleId.value = rule.rule_id;
    document.getElementById('rule-name').value = rule.name;
    document.getElementById('rule-type-a').value = rule.claim_type_a || '';
    document.getElementById('rule-type-b').value = rule.claim_type_b || '';
    document.getElementById('rule-pattern-a').value = rule.pattern_a;
    document.getElementById('rule-pattern-b').value = rule.pattern_b;
    document.getElementById('rule-contradiction-type').value = rule.contradiction_type;
    document.getElementById('rule-severity').value = rule.severity;
    document.getElementById('rule-description').value = rule.description || '';
    document.getElementById('rule-enabled').checked = rule.enabled;

    // Disable editing for built-in rules
    const isBuiltIn = BUILT_IN_RULES.includes(rule.rule_id);
    if (isBuiltIn) {
        document.getElementById('rule-name').readOnly = true;
        document.getElementById('rule-type-a').disabled = true;
        document.getElementById('rule-type-b').disabled = true;
        document.getElementById('rule-pattern-a').readOnly = true;
        document.getElementById('rule-pattern-b').readOnly = true;
        document.getElementById('rule-contradiction-type').readOnly = true;
        document.getElementById('rule-severity').readOnly = true;
    } else {
        document.getElementById('rule-name').readOnly = false;
        document.getElementById('rule-type-a').disabled = false;
        document.getElementById('rule-type-b').disabled = false;
        document.getElementById('rule-pattern-a').readOnly = false;
        document.getElementById('rule-pattern-b').readOnly = false;
        document.getElementById('rule-contradiction-type').readOnly = false;
        document.getElementById('rule-severity').readOnly = false;
    }

    ruleModal.classList.remove('hidden');
}

/**
 * Close modal
 */
function closeModal() {
    ruleModal.classList.add('hidden');
    ruleForm.reset();
}

/**
 * Save rule (create or update)
 */
async function saveRule() {
    const form = ruleForm;
    if (!form.checkValidity()) {
        form.reportValidity();
        return;
    }

    const ruleId = editRuleId.value;
    const isUpdate = !!ruleId;

    const ruleData = {
        name: document.getElementById('rule-name').value,
        pattern_a: document.getElementById('rule-pattern-a').value,
        pattern_b: document.getElementById('rule-pattern-b').value,
        claim_type_a: document.getElementById('rule-type-a').value || null,
        claim_type_b: document.getElementById('rule-type-b').value || null,
        contradiction_type: document.getElementById('rule-contradiction-type').value || 'semantic',
        severity: parseInt(document.getElementById('rule-severity').value) || 3,
        description: document.getElementById('rule-description').value || '',
        enabled: document.getElementById('rule-enabled').checked
    };

    try {
        let response;
        if (isUpdate) {
            response = await fetch(`${API_BASE}/contradiction-rules/${ruleId}`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(ruleData)
            });
        } else {
            response = await fetch(`${API_BASE}/contradiction-rules`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(ruleData)
            });
        }

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `HTTP ${response.status}: ${response.statusText}`);
        }

        // Record history
        const action = isUpdate ? 'update' : 'create';
        addHistoryEntry(action, ruleData.name, ruleId || 'NEW');

        closeModal();
        await loadRules();
    } catch (error) {
        showError(`保存规则失败: ${error.message}`);
        console.error('Failed to save rule:', error);
    }
}

/**
 * Toggle rule enabled/disabled
 */
async function toggleRule(ruleId, newEnabled) {
    const rule = allRules.find(r => r.rule_id === ruleId);
    if (!rule) return;

    // Prevent disabling built-in rules
    if (BUILT_IN_RULES.includes(ruleId) && !newEnabled) {
        showError('内置规则不能被禁用');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/contradiction-rules/${ruleId}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                ...rule,
                enabled: newEnabled
            })
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `HTTP ${response.status}: ${response.statusText}`);
        }

        addHistoryEntry(newEnabled ? 'enable' : 'disable', rule.name, ruleId);
        await loadRules();
    } catch (error) {
        showError(`更新规则状态失败: ${error.message}`);
        console.error('Failed to toggle rule:', error);
    }
}

/**
 * Delete rule
 */
async function deleteRule(ruleId) {
    const rule = allRules.find(r => r.rule_id === ruleId);
    if (!rule) return;

    if (BUILT_IN_RULES.includes(ruleId)) {
        showError('内置规则不能被删除');
        return;
    }

    if (!confirm(`确定要删除规则 "${rule.name}" 吗？此操作不可撤销。`)) {
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/contradiction-rules/${ruleId}`, {
            method: 'DELETE'
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `HTTP ${response.status}: ${response.statusText}`);
        }

        addHistoryEntry('delete', rule.name, ruleId);
        await loadRules();
    } catch (error) {
        showError(`删除规则失败: ${error.message}`);
        console.error('Failed to delete rule:', error);
    }
}

/**
 * Export rules as YAML
 */
function exportRules() {
    const enabledOnly = filterEnabled.checked;
    const rules = enabledOnly ? allRules.filter(r => r.enabled) : allRules;

    if (rules.length === 0) {
        showError('没有可导出的规则');
        return;
    }

    let yaml = '# 矛盾检测规则配置文件\n';
    yaml += '# 病历张力检测器 - 规则定义\n\n';
    yaml += 'rules:\n';

    rules.forEach(rule => {
        yaml += '  - rule_id: "' + rule.rule_id + '"\n';
        yaml += '    name: "' + rule.name + '"\n';
        yaml += '    pattern_a: "' + rule.pattern_a + '"\n';
        yaml += '    pattern_b: "' + rule.pattern_b + '"\n';
        yaml += '    claim_type_a: ' + (rule.claim_type_a ? `"${rule.claim_type_a}"` : 'null') + '\n';
        yaml += '    claim_type_b: ' + (rule.claim_type_b ? `"${rule.claim_type_b}"` : 'null') + '\n';
        yaml += '    contradiction_type: "' + rule.contradiction_type + '"\n';
        yaml += '    severity: ' + rule.severity + '\n';
        yaml += '    description: "' + (rule.description || '') + '"\n';
        yaml += '    enabled: ' + rule.enabled + '\n';
        yaml += '\n';
    });

    // Download YAML file
    const blob = new Blob([yaml], { type: 'text/yaml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'contradiction_rules_export.yaml';
    a.click();
    URL.revokeObjectURL(url);
}

/**
 * Open import modal
 */
function openImportModal() {
    importText.value = '';
    importModal.classList.remove('hidden');
}

/**
 * Close import modal
 */
function closeImportModal() {
    importModal.classList.add('hidden');
}

/**
 * Import rules from YAML
 */
async function importRules() {
    const yamlText = importText.value.trim();

    if (!yamlText) {
        showError('请输入要导入的YAML内容');
        return;
    }

    try {
        // Parse YAML (simple parser for basic structure)
        const rules = parseSimpleYaml(yamlText);

        if (!rules || rules.length === 0) {
            throw new Error('未能解析出有效的规则');
        }

        let imported = 0;
        let failed = 0;

        for (const ruleData of rules) {
            try {
                const response = await fetch(`${API_BASE}/contradiction-rules`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        rule_id: ruleData.rule_id,
                        name: ruleData.name,
                        pattern_a: ruleData.pattern_a,
                        pattern_b: ruleData.pattern_b,
                        claim_type_a: ruleData.claim_type_a || null,
                        claim_type_b: ruleData.claim_type_b || null,
                        contradiction_type: ruleData.contradiction_type || 'semantic',
                        severity: ruleData.severity || 3,
                        description: ruleData.description || '',
                        enabled: ruleData.enabled !== false
                    })
                });

                if (response.ok) {
                    imported++;
                    addHistoryEntry('create', ruleData.name, ruleData.rule_id);
                } else {
                    failed++;
                }
            } catch {
                failed++;
            }
        }

        closeImportModal();
        await loadRules();

        if (failed > 0) {
            showError(`导入完成：成功 ${imported} 条，失败 ${failed} 条（可能已存在）`);
        }
    } catch (error) {
        showError(`导入失败: ${error.message}`);
        console.error('Failed to import rules:', error);
    }
}

/**
 * Simple YAML parser for rule import
 */
function parseSimpleYaml(text) {
    const rules = [];
    const lines = text.split('\n');
    let currentRule = null;
    let inRulesSection = false;

    for (const line of lines) {
        const trimmed = line.trim();

        if (trimmed === 'rules:') {
            inRulesSection = true;
            continue;
        }

        if (!inRulesSection) continue;

        if (trimmed.startsWith('- rule_id:')) {
            if (currentRule) {
                rules.push(currentRule);
            }
            currentRule = {
                rule_id: trimmed.replace('- rule_id:', '').trim().replace(/"/g, '')
            };
        } else if (currentRule && trimmed.includes(':')) {
            const colonIndex = trimmed.indexOf(':');
            const key = trimmed.substring(0, colonIndex).trim();
            let value = trimmed.substring(colonIndex + 1).trim().replace(/"/g, '');

            // Handle null values
            if (value === 'null' || value === '') {
                value = null;
            }

            currentRule[key] = value;
        }
    }

    if (currentRule) {
        rules.push(currentRule);
    }

    return rules;
}

/**
 * Test rules against two claims
 */
async function testRules() {
    const claimA = testClaimA.value.trim();
    const claimB = testClaimB.value.trim();

    if (!claimA && !claimB) {
        showError('请至少输入一条主张');
        return;
    }

    showTestLoading();
    hideError();

    try {
        // Use the current rules to test locally
        // For a real implementation, we'd call an API endpoint that performs the test
        const matches = [];

        for (const rule of allRules) {
            if (!rule.enabled) continue;

            // Check type constraints
            const typeA = testTypeA.value;
            const typeB = testTypeB.value;

            if (rule.claim_type_a && typeA && rule.claim_type_a !== typeA) continue;
            if (rule.claim_type_b && typeB && rule.claim_type_b !== typeB) continue;

            // Check pattern matching
            const patternA = new RegExp(rule.pattern_a, 'i');
            const patternB = new RegExp(rule.pattern_b, 'i');

            const matchA_B = patternA.test(claimA) && patternB.test(claimB);
            const matchB_A = patternA.test(claimB) && patternB.test(claimA);

            if (matchA_B || matchB_A) {
                matches.push({
                    rule: rule,
                    matchedA: matchA_B ? claimA : claimB,
                    matchedB: matchA_B ? claimB : claimA,
                    patternMatched: matchA_B ?
                        `${rule.pattern_a} ↔ ${rule.pattern_b}` :
                        `${rule.pattern_b} ↔ ${rule.pattern_a}`
                });
            }
        }

        renderTestResults(matches);
    } catch (error) {
        showError(`测试失败: ${error.message}`);
        console.error('Failed to test rules:', error);
    } finally {
        hideTestLoading();
    }
}

/**
 * Render test results
 */
function renderTestResults(matches) {
    testResults.classList.remove('hidden');

    if (matches.length === 0) {
        testResultsList.innerHTML = `
            <div class="no-matches">
                <div class="icon">🔍</div>
                <p>没有规则匹配这两条主张</p>
            </div>
        `;
        return;
    }

    testResultsList.innerHTML = matches.map(match => `
        <div class="test-match-card">
            <div class="match-header">
                <span class="match-rule-name">${escapeHtml(match.rule.name)}</span>
                <span class="severity-badge severity-${match.rule.severity}">
                    严重程度 ${match.rule.severity}/5
                </span>
            </div>
            <div class="match-details">
                <div class="match-pattern">
                    <div class="match-pattern-label">Pattern 匹配</div>
                    <div class="match-pattern-text">${escapeHtml(match.patternMatched)}</div>
                </div>
                <div class="match-pattern">
                    <div class="match-pattern-label">矛盾类型</div>
                    <div class="match-pattern-text">${escapeHtml(match.rule.contradiction_type)}</div>
                </div>
            </div>
            <div class="match-explanation">
                <strong>解释:</strong> ${escapeHtml(match.rule.description || '无')}
            </div>
        </div>
    `).join('');
}

/**
 * Clear test section
 */
function clearTest() {
    testClaimA.value = '';
    testClaimB.value = '';
    testTypeA.value = '';
    testTypeB.value = '';
    testResults.classList.add('hidden');
    testResultsList.innerHTML = '';
}

/**
 * Show/hide test loading
 */
function showTestLoading() {
    testLoading.classList.remove('hidden');
    btnTestRules.disabled = true;
}

function hideTestLoading() {
    testLoading.classList.add('hidden');
    btnTestRules.disabled = false;
}

/**
 * History Management
 */
function addHistoryEntry(action, ruleName, ruleId) {
    const history = getHistory();

    const entry = {
        id: Date.now(),
        action: action,
        ruleName: ruleName,
        ruleId: ruleId,
        timestamp: new Date().toISOString()
    };

    history.unshift(entry);

    // Keep only last MAX_HISTORY entries
    while (history.length > MAX_HISTORY) {
        history.pop();
    }

    localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    renderHistory();
}

function getHistory() {
    try {
        const data = localStorage.getItem(HISTORY_KEY);
        return data ? JSON.parse(data) : [];
    } catch {
        return [];
    }
}

function loadHistory() {
    renderHistory();
}

function renderHistory() {
    const history = getHistory();

    if (history.length === 0) {
        ruleHistoryList.innerHTML = '<p class="no-history">暂无变更记录</p>';
        return;
    }

    ruleHistoryList.innerHTML = history.slice(0, 20).map(entry => {
        const actionLabels = {
            'create': '创建',
            'update': '更新',
            'delete': '删除',
            'enable': '启用',
            'disable': '禁用'
        };

        return `
            <div class="history-entry">
                <div class="entry-action">
                    <span class="action-badge ${entry.action}">${actionLabels[entry.action] || entry.action}</span>
                    <span class="entry-rule-name">${escapeHtml(entry.ruleName)}</span>
                    <span class="entry-rule-id">(${escapeHtml(entry.ruleId)})</span>
                </div>
                <span class="entry-time">${formatRelativeTime(entry.timestamp)}</span>
            </div>
        `;
    }).join('');
}

/**
 * Utility functions
 */
function showLoading() {
    loadingRules.classList.remove('hidden');
    rulesTable.classList.add('hidden');
    noRules.classList.add('hidden');
}

function hideLoading() {
    loadingRules.classList.add('hidden');
}

function showError(message) {
    errorMessage.textContent = message;
    errorSection.classList.remove('hidden');
}

function hideError() {
    errorSection.classList.add('hidden');
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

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