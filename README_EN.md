# Medical Record Tension Detector

Automatically extract factual claims from electronic medical records (EMR) using LLM, detect logical contradiction pairs across record types (surgical records ↔ nursing records ↔ progress notes), and output a "Tension Score" report to assist hospital quality control departments in identifying key review subjects.

## Features

- **Claim Extraction**: Automatically extract structured factual claims from EMR text using LLM
- **Contradiction Detection**: Dual detection mechanism combining rule-based and LLM methods to identify logical contradictions across record types
- **Tension Scoring**: Calculate patient record tension score based on severity and quantity
- **CLI Tool**: Support batch scanning of multiple patient records with summary reports
- **Web Interface**: Single patient analysis and result visualization
- **Rule Management**: Configurable contradiction detection rules with YAML customization
- **Data Export**: Support JSON/CSV/HTML multiple report formats
- **Performance Optimization**: Async concurrent extraction, batch size control, memory monitoring

## Performance Features

### Async Concurrent Extraction

Claim extraction supports async concurrent mode (`--async-mode`), using `asyncio` + `httpx` for true async IO:

```bash
# Using async mode (requires real API key)
python -m src.cli analyze -i data/sample.json --async-mode

# Async batch analysis
python -m src.cli batch -i data/generated --async-mode --max-workers 10
```

**Advantages**:
- Higher concurrent throughput (subject to API rate limits)
- Lower memory footprint (event-driven instead of thread pools)
- Better network IO utilization

### Batch Size Control

The `--batch-size` parameter controls how many medical records are included in each LLM call, saving Token usage:

```bash
# 5 records per batch (reduces API calls, saves Tokens)
python -m src.cli analyze -i data/sample.json --batch-size 5

# Batch analysis with 10 records per batch
python -m src.cli batch -i data/generated --batch-size 10
```

**Notes**:
- Too large batches may exceed LLM context window limits
- Recommended value: 1-10 records per batch
- Default value: 1 (single record processing)

### Memory Monitoring

Built-in memory monitoring to prevent OOM during large batch processing:

- Configurable memory threshold (default 500MB)
- Warning logs when threshold is exceeded
- Uses `tracemalloc` for precise memory tracking

### Performance Benchmark Reference

| Mode | 10 Records | 50 Records | 100 Records |
|------|------------|------------|-------------|
| Sync (5 workers) | ~5s | ~25s | ~50s |
| Async (10 concurrency) | ~3s | ~15s | ~30s |

*Actual performance depends on API response speed and network conditions*

## Technical Architecture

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

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Generate Test Data

```bash
python -m src.cli generate --n-patients 5 --output-dir data/generated
```

### CLI Single Patient Analysis

```bash
python -m src.cli analyze --input data/sample_contradiction.json --patient-id P001
```

### CLI Batch Analysis

```bash
python -m src.cli batch --input-dir data/generated --output batch_report.json
```

### Web Service

```bash
uvicorn src.api:app --reload --port 8000
```

Visit http://localhost:8000 to view the web interface.

## Project Structure

```
medical-record-tension-detector/
├── src/
│   ├── __init__.py
│   ├── models.py          # Pydantic data models
│   ├── simulator.py       # Simulated medical record data generator
│   ├── extractor.py       # LLM claim extraction
│   ├── contradiction_engine.py  # Contradiction detection engine
│   ├── pipeline.py        # Complete analysis pipeline
│   ├── cli.py             # Command line tool
│   ├── api.py             # FastAPI backend
│   └── config.py          # Configuration management
├── web/
│   ├── index.html         # Main web interface
│   ├── record_builder.html # Medical record builder tool
│   ├── rules_editor.html   # Rules editor
│   ├── styles.css         # Styles
│   ├── rules_editor.css   # Rules editor styles
│   ├── app.js             # Frontend logic
│   └── rules_editor.js    # Rules editor logic
├── config/
│   ├── contradiction_rules.yaml  # Contradiction detection rules
│   └── tension_thresholds.yaml   # Tension threshold configuration
├── data/
│   ├── sample_normal.json       # Normal medical record samples
│   └── sample_contradiction.json # Medical records with contradictions
├── tests/                # Unit tests
├── requirements.txt
└── README.md
```

## Configuration

Create a `.env` file (refer to `.env.example`):

```
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1  # Supports proxy
LLM_MODEL=gpt-4
LLM_TEMPERATURE=0.0
```

## CLI Command Reference

### analyze - Single Patient Analysis

```bash
python -m src.cli analyze --input <medical_record_JSON_file> [--patient-id <patient_id>] [options]
```

**Main Options:**

| Option | Description |
|--------|-------------|
| `-i, --input` | Input medical record JSON file path (required) |
| `--patient-id` | Patient ID (optional) |
| `-o, --output` | Output report file path (JSON format) |
| `-m, --model` | LLM model name (default: gpt-4o-mini) |
| `--rules` | Custom contradiction detection rules YAML file |
| `-f, --format` | Output format: json or text (default: text) |
| `-v, --verbose` | Show detailed logs |
| `--save-extracted <file>` | Save extracted claims to specified file |
| `--no-llm-detection` | Disable LLM contradiction detection, use rules only |
| `--max-workers` | Concurrent claim extraction count (default: 5) |
| `--batch-size` | Number of medical records per LLM call (default: 1) |
| `--async-mode` | Use async mode for claim extraction |

**Examples:**

```bash
# Basic usage
python -m src.cli analyze --input data/sample_contradiction.json --patient-id P001

# Output JSON format and save claims
python -m src.cli analyze -i data/sample_contradiction.json -o report.json --save-extracted claims.json -f json

# Use rules only (no LLM calls)
python -m src.cli analyze --input data/sample_contradiction.json --no-llm-detection

# Custom rules and model
python -m src.cli analyze -i data/sample_contradiction.json --rules config/my_rules.yaml -m gpt-4
```

### batch - Batch Analysis

```bash
python -m src.cli batch --input-dir <directory> [options]
```

**Main Options:**

| Option | Description |
|--------|-------------|
| `-i, --input-dir` | Input directory (containing patient JSON files) or CSV file |
| `-o, --output` | Output summary report (default: batch_summary.json) |
| `-m, --model` | LLM model name (default: gpt-4o-mini) |
| `--rules` | Custom contradiction detection rules YAML file |
| `-f, --format` | Output format: json or text (default: json) |
| `-v, --verbose` | Show detailed logs |
| `--no-llm-detection` | Disable LLM contradiction detection |
| `--dry-run` | Scan only without calling LLM (test data flow) |
| `--max-workers` | Concurrent count (default: 5) |
| `--batch-size` | Number of medical records per LLM call (default: 1) |
| `--async-mode` | Use async mode for claim extraction |

**Examples:**

```bash
# Basic usage
python -m src.cli batch --input-dir data/generated

# Test mode (no LLM calls)
python -m src.cli batch -i data/generated --dry-run

# Output text format
python -m src.cli batch -i data/generated -f text
```

### generate - Generate Simulated Data

```bash
python -m src.cli generate [options]
```

**Main Options:**

| Option | Description |
|--------|-------------|
| `-o, --output-dir` | Output directory (default: data/generated) |
| `-n, --n-patients` | Number of patients to generate (default: 5) |
| `-r, --contradiction-rate` | Contradiction record ratio 0.0-1.0 (default: 0.3) |
| `--preview` | Generate only 1 sample and print (don't save) |
| `--days` | Time span of medical records per patient (default: 5) |

**Examples:**

```bash
# Generate 5 patients' data
python -m src.cli generate -n 5

# Generate 10 patients with 50% contradiction rate
python -m src.cli generate -n 10 -r 0.5

# Preview sample (don't save)
python -m src.cli generate --preview
```

## Web Usage Guide

### Start Web Service

```bash
uvicorn src.api:app --reload --port 8000
```

### Access Addresses

- Main web interface: http://localhost:8000
- Web interface (record_builder): http://localhost:8000/record_builder.html
- Rules editor: http://localhost:8000/rules_editor.html
- API documentation (Swagger UI): http://localhost:8000/docs
- API documentation (ReDoc): http://localhost:8000/redoc

### Main Features

1. **Single Patient Analysis**: Enter patient ID and medical record text in the web interface to get tension report
2. **Contradiction Visualization**: Display contradiction severity with color coding
3. **History**: Last 10 analysis results saved in browser local storage
4. **Rules Editor**: Complete contradiction detection rule management interface

### Rules Editor

The rules editor provides visual rule management functionality:

**Feature List:**
- Rules table display (with filter by enabled status)
- Add new rules
- Edit existing rules (built-in rules are view-only, core content cannot be modified)
- Enable/disable rules (built-in rules cannot be disabled)
- Delete custom rules (built-in rules are protected)
- Rule testing: Input two claim texts to test which rules match in real-time
- Rules import/export (YAML format)
- Rules change history

**Usage Examples:**
1. Open http://localhost:8000/rules_editor.html
2. Click "Refresh Rules" to load all current rules
3. Use the "Rule Testing" area, input two claim texts, click "Test Rules" to view matching results
4. Click "Export YAML" to download current rule configuration
5. Click "Import YAML" for batch rule import

## API Documentation

### Basic Information

- **Base URL**: `http://localhost:8000`
- **Content-Type**: `application/json`

### Authentication

API uses API Key authentication, add to request header:

```
X-API-Key: your_api_key_here
```

(See `config/api_config.yaml` for configuration)

### Endpoint List

#### Health Check

```
GET /health
```

Returns service health status.

#### Single Patient Analysis

```
POST /analyze
```

**Request Body:**

```json
{
  "patient_id": "P001",
  "records": [
    {
      "record_id": "R001",
      "record_type": "OPERATIVE_NOTE",
      "author": "Dr. Zhang",
      "datetime": "2026-03-20T10:00:00",
      "content": "Laparoscopic cholecystectomy performed under general anesthesia, procedure went smoothly, no complications."
    }
  ]
}
```

**Response:**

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

#### Batch Analysis

```
POST /analyze/batch
```

**Request Body:**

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

#### Streaming Analysis (Server-Sent Events)

```
POST /analyze/stream
```

Returns analysis progress in real-time (claim extraction progress, contradictions found).

#### Patient Records Query

```
GET /patients/{patient_id}/records
```

Returns simulated medical record data for specified patient.

#### Contradiction Rules Management

```
GET    /contradiction-rules      # Get all rules
POST   /contradiction-rules      # Add new rule
PUT    /contradiction-rules/{id} # Update rule
DELETE /contradiction-rules/{id} # Delete rule
```

### Error Response

```json
{
  "detail": "Error description"
}
```

Common error codes:
- `400`: Invalid request parameters
- `404`: Resource not found
- `500`: Internal server error

## Configuration

### Environment Variables (.env)

Create a `.env` file (refer to `.env.example`):

```bash
# OpenAI API Configuration
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1  # Supports proxy

# LLM Model Configuration
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.0
```

### Rules Configuration (config/contradiction_rules.yaml)

```yaml
rules:
  - id: "no_complication_vs_fever"
    description: "No complication recorded vs fever"
    pattern_a: "无并发症"
    pattern_b: "发热.*38"
    type: "COMPLICATION_CONTRADICTION"
    severity: 4
    enabled: true
```

### Tension Thresholds (config/tension_thresholds.yaml)

```yaml
thresholds:
  low: 3.0
  medium: 6.0
  high: 9.0
  critical: 12.0
```

## Troubleshooting

### Log Level

Use `--log-level` or `-L` option to control log verbosity:

```bash
# Show detailed information (including debug info)
python -m src.cli analyze -i data/sample.json -L DEBUG

# Show warnings and errors only
python -m src.cli analyze -i data/sample.json -L WARNING
```

Available levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`

### Common Issues

#### 1. OPENAI_API_KEY Not Set

**Symptoms**: Program uses simulated LLM client, outputs warning message

**Solution**:
```bash
# Set environment variable
export OPENAI_API_KEY=your_api_key_here

# Or create .env file
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

#### 2. Medical Record File Load Failed

**Symptoms**: `Error: Failed to load medical record file`

**Solution**:
- Check if file path is correct
- Confirm JSON format is valid
- Use `--verbose` to see detailed error messages

#### 3. LLM API Call Failed

**Symptoms**: `LLM API call failed`

**Possible Causes**:
- API key is invalid or expired
- Network connection issues
- API quota exhausted

**Solution**:
- Check network connection
- Confirm API key is valid
- Use `--no-llm-detection` to use rules detection only

#### 4. No Contradiction Detection Results

**Symptoms**: No contradiction pairs found

**Possible Causes**:
- Records genuinely have no contradictions
- Claim extraction failed (when using simulated client)
- Time window mismatch

**Solution**:
- Use `--verbose` to see claim extraction details
- Check if medical record content contains detectable contradiction types

#### 5. Batch Analysis Timeout

**Symptoms**: `Operation timeout`

**Solution**:
- Reduce batch size
- Increase timeout (via configuration)
- Use `--dry-run` to test data flow

### Debug Mode

Enable debug mode to view full stack trace:

```bash
python -m src.cli analyze -i data/sample.json -L DEBUG
```

### Exit Codes

| Exit Code | Meaning |
|-----------|---------|
| 0 | Success |
| 1 | Error |
| 124 | Timeout |
| 130 | Interrupted by Ctrl+C |

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
