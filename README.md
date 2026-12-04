# IBM WebSphere Liberty Log Analyzer with Ollama

![IBM WAS ND Log Analyzer Cover](./assets/liberty_log_analyzer_banner.jpg)

Local, privacy-preserving log normalization, SHA-256 hash deduplication, and automated diagnostic reporting for **IBM WebSphere Liberty** (`messages.log` / `trace.log`) powered by **Python 3** and **Ollama** (`qwen2.5-coder:0.5b`). Designed for middleware engineers, DevOps/SRE teams, and edge/local AI workflows.

## Repository Structure

```text
.
├── README.md
├── IBM_WebSphere_Liberty_Log_Analysis_and_Diagnosis_with_Python_and_Ollama.md
├── liberty_log_analyzer.py
├── LICENSE
├── NOTICE
├── .gitignore
└── assets/
    └── liberty_log_analyzer_banner.jpg
```

## Prerequisites and Quick Start

1. **Python 3** (`3.9+` recommended) and `pip`.
2. **Ollama** installed and running locally, with the `qwen2.5-coder:0.5b` model pulled:

```bash
ollama pull qwen2.5-coder:0.5b
pip install ollama
```

***WARNING: in this Lab, ollama Is invoked in http so beware it is not a secure protocol***

3. Read the complete technical guide in [IBM WebSphere Liberty Log Analysis and Diagnosis with Python and Ollama](./IBM_WebSphere_Liberty_Log_Analysis_and_Diagnosis_with_Python_and_Ollama.md) and run the analyzer:

```bash
python3 liberty_log_analyzer.py /path/to/messages.log \
  --model qwen2.5-coder:0.5b \
  --threads 4 \
  --output liberty_diagnosis_report.md
```

## License and Disclaimer

* Licensed under the **MIT License** — see [LICENSE](./LICENSE).
* Attribution and third-party notices — see [NOTICE](./NOTICE).
* IBM, WebSphere, and all third-party product names or trademarks are the property of their respective owners and do not imply endorsement or affiliation.
