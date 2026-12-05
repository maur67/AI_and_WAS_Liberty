# IBM WebSphere Liberty Log Analysis and Diagnosis with Python and Ollama

![IBM WAS ND Log Analyzer Cover](./assets/liberty_log_analyzer_banner.jpg)

This guide provides a complete **Python 3** solution for normalizing, hash-deduplicating, and automatically diagnosing **IBM WebSphere Liberty** log files (`messages.log` / `trace.log`) using **Ollama** with the `qwen2.5-coder:0.5b` model.

## Table of Contents

- [1. Environment and Model Setup](#1-environment-and-model-setup)
- [2. Normalization Logic, Deduplication, and Inference Parameters](#2-normalization-logic-deduplication-and-inference-parameters)
- [3. Python Script (`liberty_log_analyzer.py`)](#3-python-script-liberty_log_analyzerpy)
- [4. Execution and Operational Notes](#4-execution-and-operational-notes)
- [5. Example of liberty diagnosis report](#5-example-of-liberty-diagnosis-report)

## 1. Environment and Model Setup

Ensure the Ollama service is running, pull the compact `qwen2.5-coder:0.5b` model, and install the official `ollama` Python library:

```bash
ollama pull qwen2.5-coder:0.5b
pip install ollama
```

> [!NOTE]
> Make sure the local Ollama daemon is active and reachable before running `liberty_log_analyzer.py`.


> [!WARNING]
> in this Lab, ollama Is invoked in http so beware it is not a secure protocol

## 2. Normalization Logic, Deduplication, and Inference Parameters

* **Pre-hash normalization:** WebSphere Liberty logs contain timestamps (`[12/1/26, 19:41:00:123 CET]`), hexadecimal thread IDs (`0000002a`), process/correlation IDs, UUIDs, and memory addresses. Replacing them with placeholders (`<TS>`, `<TID>`, `<ID>`, `<UUID>`, `<HEX>`, `<N>`) *before* computing the SHA-256 hash prevents the same exception repeated across different threads or timestamps from being treated as a distinct error.
* **Ollama parameter optimization (speed and anti-hallucination):**
  * `temperature: 0.0`: maximizes determinism, minimizing creative generation not grounded in the log data.
  * `top_p: 0.9` and `repeat_penalty: 1.1`: keep the output focused on the most probable tokens while preventing repetitive loops common in compact models.
  * `num_ctx: 4096` and `num_predict: 1024`: balance context window size and maximum response length to reduce inference latency.
  * `num_thread`: allows tuning CPU thread usage to match the runtime environment.

> [!IMPORTANT]
> Normalizing dynamic fields (`<TS>`, `<TID>`, `<ID>`, `<UUID>`, `<HEX>`, `<N>`) prior to hashing ensures deterministic grouping of recurring stack traces and `CWWK*` messages.

## 3. Python Script (`liberty_log_analyzer.py`)

```python
#!/usr/bin/env python3
"""
IBM WebSphere Liberty log analyzer with hash-based deduplication
and automated diagnosis via Ollama (qwen2.5-coder:0.5b model).
"""

import argparse
import hashlib
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import ollama


# Typical patterns in IBM WebSphere Liberty logs (e.g., messages.log)
TIMESTAMP_RE = re.compile(
    r"\[?\b\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}:\d{2}(?::\d{1,3})?(?:\s*[A-Z]{2,5})?\]?"
)
ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
THREAD_ID_RE = re.compile(r"\b[0-9a-fA-F]{8}\b")
PID_TID_RE = re.compile(r"\b(?:pid|tid|thread|id)[=:\s_-]*\d+\b", re.IGNORECASE)
HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
NUMBERS_RE = re.compile(r"\b\d+\b")

# Lines indicating event start or ERROR/SEVERE/Exception/CWWK* severity
EVENT_START_RE = re.compile(
    r"(\b(?:ERROR|SEVERE|FATAL|Exception)\b|\bCWWK[A-Z0-9]{4}[EW]\b|\bat\s+[\w.$_]+\([\w.$_]+\.java:\d+\))"
)


def normalize_message(text: str) -> str:
    """
    Strips timestamps, process/thread IDs, memory addresses, and variable numbers
    to isolate the core signature of the error or exception.
    """
    normalized = TIMESTAMP_RE.sub("<TS>", text)
    normalized = ISO_TIMESTAMP_RE.sub("<TS>", normalized)
    normalized = UUID_RE.sub("<UUID>", normalized)
    normalized = HEX_ADDR_RE.sub("<HEX>", normalized)
    normalized = PID_TID_RE.sub("<ID>", normalized)
    normalized = THREAD_ID_RE.sub("<TID>", normalized)
    normalized = NUMBERS_RE.sub("<N>", normalized)
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    return "\n".join(lines)


def compute_hash(normalized_text: str) -> str:
    """Computes a 16-character truncated SHA-256 hash of the normalized signature."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]


def extract_unique_errors(log_path: Path, max_stack_lines: int = 25) -> List[Dict]:
    """
    Extracts errors, CWWK* messages with E/W severity, and exceptions/stack traces,
    grouping them by the hash of their normalized text.
    """
    grouped: "OrderedDict[str, Dict]" = OrderedDict()
    current_block: List[str] = []

    def flush_block(block: List[str]) -> None:
        if not block:
            return
        raw_block = "\n".join(block[:max_stack_lines])
        if not EVENT_START_RE.search(raw_block):
            return
        norm_block = normalize_message(raw_block)
        err_hash = compute_hash(norm_block)
        if err_hash not in grouped:
            grouped[err_hash] = {
                "hash": err_hash,
                "count": 1,
                "sample": raw_block,
                "normalized": norm_block,
            }
        else:
            grouped[err_hash]["count"] += 1

    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.rstrip("\r\n")
            is_new_record = bool(
                re.match(r"^\[?\d{1,2}/\d{1,2}/\d{2,4},", stripped)
                or re.match(r"^\d{4}-\d{2}-\d{2}[T ]", stripped)
            )
            if is_new_record:
                flush_block(current_block)
                current_block = [stripped] if EVENT_START_RE.search(stripped) else []
            else:
                if current_block:
                    current_block.append(stripped)
                elif EVENT_START_RE.search(stripped):
                    current_block = [stripped]

    flush_block(current_block)
    return list(grouped.values())


def build_prompt(unique_errors: List[Dict], max_items: int = 15) -> str:
    """Builds a structured, constrained prompt to minimize hallucinations."""
    selected = unique_errors[:max_items]
    formatted_items = []
    for idx, item in enumerate(selected, start=1):
        formatted_items.append(
            f"--- EVENT #{idx} | HASH: {item['hash']} | OCCURRENCES: {item['count']} ---\n"
            f"{item['normalized']}"
        )

    events_payload = "\n\n".join(formatted_items)

    return (
        "You are an IBM WebSphere Liberty specialist. Analyze ONLY the normalized log events "
        "provided below (timestamps, PIDs, thread IDs, and addresses have already been stripped).\n"
        "Strict rules:\n"
        "1. Do not invent classes, parameters, or configurations unsupported by IBM WebSphere Liberty.\n"
        "2. If a detail cannot be inferred from the log snippet, explicitly state 'Verification required'.\n"
        "3. Respond in English with a concise, professional summary report.\n\n"
        "Produce two sections:\n"
        "A) **Exceptions and Errors to Diagnose**: for each event (include HASH and occurrences), "
        "summarize the exception/code type (e.g., CWWK*) and probable root cause.\n"
        "B) **Resolution Actions**: for each event, list concrete operational steps "
        "(e.g., check `server.xml`, keystore/TLS, data source, resource adapter, permissions, or trace).\n\n"
        f"EXTRACTED EVENTS:\n{events_payload}"
    )


def analyze_with_ollama(
    prompt: str,
    model: str = "qwen2.5-coder:0.5b",
    num_thread: int = 4,
) -> str:
    """Invokes Ollama with parameters tuned for accuracy, speed, and anti-hallucination."""
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a strict technical assistant specializing in IBM WebSphere Liberty. "
                    "Provide only relevant, concise technical diagnoses and remediation steps."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": 0.0,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
            "num_predict": 1024,
            "num_thread": num_thread,
        },
    )
    return response["message"]["content"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="IBM WebSphere Liberty log diagnosis with hash deduplication and Ollama."
    )
    parser.add_argument("logfile", type=Path, help="Path to the log file (e.g., messages.log)")
    parser.add_argument(
        "--model", default="qwen2.5-coder:0.5b", help="Ollama model to use"
    )
    parser.add_argument(
        "--max-events", type=int, default=15, help="Maximum number of unique events to send to the model"
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="Number of CPU threads for Ollama (num_thread)"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional file path to save the report"
    )
    args = parser.parse_args()

    if not args.logfile.is_file():
        print(f"Error: log file not found: {args.logfile}", file=sys.stderr)
        return 1

    unique_errors = extract_unique_errors(args.logfile)
    if not unique_errors:
        print("No errors or exceptions detected in the log file.")
        return 0

    prompt = build_prompt(unique_errors, max_items=args.max_events)

    try:
        report = analyze_with_ollama(
            prompt=prompt,
            model=args.model,
            num_thread=args.threads,
        )
    except Exception as exc:
        print(f"Error invoking Ollama: {exc}", file=sys.stderr)
        return 2

    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(f"Report saved to: {args.output}")
    else:
        print(report)

    return 0


if __name__ == "__main__":
    raise sys.exit(main())
```

## 4. Execution and Operational Notes

```bash
python3 liberty_log_analyzer.py /opt/ol/wlp/usr/servers/defaultServer/logs/messages.log \
  --model qwen2.5-coder:0.5b \
  --threads 4 \
  --output liberty_diagnosis_report.md
```

## 5. Example of liberty diagnosis report


<hr>
**Exception and Errors to Diagnose**

### **Event #1**
| HASH: 8fa0f6244132f435 | OCCURRENCES: 1 |
| --- |
| <TS> <TID> WMQ.commonservices.trace                                     I Reconnection failed for ActivationSpec 'jakarta.jms.Queue:queue://QM_TEST/DEV.QUEUE.<N>@QM_TEST <-<N>>'. Exception details: '
Message : com.ibm.mq.jakarta.connector.DetailedResourceAdapterInternalException: MQJCA1011: Failed to allocate a JMS connection., error code: MQJCA1011 An internal error caused an attempt to allocate a connection to fail. See the linked exception for details of the failure.
Class : class com.ibm.mq.jakarta.connector.DetailedResourceAdapterInternalException
Stack : com.ibm.mq.jakarta.connector.services.JCAExceptionBuilder.buildException(JCAExceptionBuilder.java:<N>)
: com.ibm.mq.jakarta.connector.services.JCAExceptionBuilder.buildException(JCAExceptionBuilder.java:<N>)
: com.ibm.mq.jakarta.connector.inbound.ConnectionHandler.allocateConnection(ConnectionHandler.java:<N>)
: com.ibm.mq.jakarta.connector.inbound.MessageEndpointDeployment.acquireConnection(MessageEndpointDeployment.java:<N>)
: com.ibm.mq.jakarta.connector.inbound.ConnectionHelperThread.run(ConnectionHelperThread.java:<N>)
: com.ibm.msg.client.commonservices.workqueue.WorkQueueItem.runTask(WorkQueueItem.java:<N>)
: com.ibm.msg.client.commonservices.workqueue.SimpleWorkQueueItem.runItem(SimpleWorkQueueItem.java:<N>)
: com.ibm.msg.client.commonservices.workqueue.WorkQueueManager.runWorkQueueItem(WorkQueueManager.java:<N>)
: com.ibm.msg.client.commonservices.j2se.workqueue.WorkQueueManagerImplementation$ThreadPoolWorker.run(WorkQueueManagerImplementation.java:<N>)
Caused by [<N>] --> Message : com.ibm.msg.client.jakarta.jms.DetailedIllegalStateException: JMSWMQ0018: Failed to connect to queue manager 'QM_TEST' with connection mode 'Client' and host name 'ibm-mq-svc(<N>)'.
Check the queue manager is started and if running in client mode, check there is a listener running. Please see the linked exception for more information.

### **Resolution Actions**

1. **Verify Connection Mode**: Ensure that the queue manager is configured to use client mode.
2. **Check Listener Status**: If the queue manager is not running in client mode, ensure that there is a listener running on it.
3. **Review Queue Manager Logs**: Check the logs for any errors or warnings related to the connection attempt.

**Additional Considerations**

- **Resource Adapter Configuration**: Ensure that the resource adapter is correctly configured to use client mode.
- **Queue Manager Configuration**: Verify that the queue manager is configured to allow connections from the client.
- **Client-Side Logs**: Check the logs for any errors or warnings related to the connection attempt.

By following these steps, you can diagnose and resolve the issue with the JMS connection in IBM WebSphere Liberty.
<hr>

> [!NOTE]
> **Output verification:** the script exits with code `0` and generates a structured report containing the unique 16-character hashes and occurrence counts.
> **Best practices with `qwen2.5-coder:0.5b`:** given the compact size of the model (`0.5B` parameters), always cross-check IBM message codes (`CWWK*`) and suggested `server.xml` changes against official **IBM Documentation** before applying modifications in production environments.

> [!WARNING]
> Always verify suggested `server.xml`, TLS/keystore, datasource, or resource adapter changes against official IBM documentation before applying them in production environments.
