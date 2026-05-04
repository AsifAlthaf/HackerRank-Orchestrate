import os
import sys
import csv
import time
from dotenv import load_dotenv
from pathlib import Path
from collections import Counter

# Force UTF-8 output on Windows (fixes box-drawing characters in PowerShell)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Load environment variables
load_dotenv()

from retriever import Retriever
from agent import Agent

BANNER = """
╔══════════════════════════════════════════════════════════╗
║       HackerRank Orchestrate — Support Triage Agent      ║
║   Hybrid BM25 + Semantic Retrieval + LLM Orchestration   ║
╚══════════════════════════════════════════════════════════╝
"""

def main():
    print(BANNER)
    start_time = time.time()

    print("[1/3] Loading corpus and building hybrid retriever (BM25 + semantic)...")
    retriever = Retriever(data_dir=Path(__file__).parent.parent / "data")
    print("[2/3] Initializing LLM Agent...")
    agent = Agent()
    model_name = os.environ.get("OPENAI_MODEL_NAME", "gpt-4o-mini")
    base_url   = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    print(f"      Model : {model_name}")
    print(f"      API   : {base_url}")

    input_csv  = Path(__file__).parent.parent / "support_tickets" / "support_tickets.csv"
    output_csv = Path(__file__).parent.parent / "support_tickets" / "output.csv"

    if not input_csv.exists():
        print(f"\n[ERROR] Input file not found: {input_csv}")
        return

    # ── Load previously successful results (resume / cache) ──────────────────
    existing_results = {}
    if output_csv.exists():
        try:
            with open(output_csv, "r", encoding="utf-8") as out_in:
                for row in csv.DictReader(out_in):
                    issue         = row.get("issue", "")
                    justification = row.get("justification", "")
                    if issue and "Error processing ticket" not in justification:
                        existing_results[issue] = row
        except Exception as e:
            print(f"[WARN] Could not read existing output.csv: {e}")

    # ── Process tickets ───────────────────────────────────────────────────────
    results   = []
    skipped   = 0
    processed = 0
    errors    = 0

    with open(input_csv, "r", encoding="utf-8") as infile:
        reader     = list(csv.DictReader(infile))
        total_rows = len(reader)
        headers    = {k.lower().strip(): k for k in reader[0].keys() if k} if total_rows > 0 else {}

    print(f"[3/3] Processing {total_rows} tickets from {input_csv.name}...")
    print("-" * 60)

    for idx, row in enumerate(reader):
        issue   = row.get(headers.get("issue",   "issue"),   "")
        subject = row.get(headers.get("subject", "subject"), "")
        company = row.get(headers.get("company", "company"), "None")
        label   = (subject or issue)[:45].strip()
        prefix  = f"  [{idx+1:>2}/{total_rows}]"

        # ── Cache hit ─────────────────────────────────────────────────────────
        if issue in existing_results:
            results.append(existing_results[issue])
            skipped += 1
            print(f"{prefix} ✓ (cached)  {label}")
            continue

        # ── Live inference ────────────────────────────────────────────────────
        query   = f"{subject} {issue}".strip()
        context = retriever.retrieve(query, company, top_k=5)
        pred    = agent.process_ticket(issue, subject, company, context)

        is_error = "Error processing ticket" in (pred.justification or "")
        if is_error:
            errors += 1
            print(f"{prefix} ✗ (error)   {label}")
        else:
            processed += 1
            print(f"{prefix} ✓ {pred.status:<11} {label}")

        results.append({
            "issue":         issue,
            "subject":       subject,
            "company":       company,
            "status":        pred.status,
            "product_area":  pred.product_area,
            "response":      pred.response,
            "justification": pred.justification,
            "request_type":  pred.request_type,
        })

        time.sleep(5)   # respect Groq free-tier TPM limit

    # ── Write output ──────────────────────────────────────────────────────────
    print("-" * 60)
    print(f"Writing {len(results)} rows → {output_csv} ...")
    with open(output_csv, "w", encoding="utf-8", newline="") as outfile:
        fieldnames = ["issue", "subject", "company", "status",
                      "product_area", "response", "justification", "request_type"]
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            writer.writerow(res)

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    status_counts  = Counter(r["status"]       for r in results)
    type_counts    = Counter(r["request_type"] for r in results)

    print()
    print("┌─────────────────────────── SUMMARY ──────────────────────────┐")
    print(f"│  Total tickets   : {total_rows:<3}  │  Cached : {skipped:<3}  │  Processed : {processed:<3}  │  Errors : {errors:<3}  │")
    print(f"│  Elapsed         : {elapsed:.1f}s")
    print("│")
    print("│  Status breakdown:")
    for k, v in status_counts.most_common():
        print(f"│    {k:<12} : {v}")
    print("│")
    print("│  Request type breakdown:")
    for k, v in type_counts.most_common():
        print(f"│    {k:<18} : {v}")
    print("└──────────────────────────────────────────────────────────────┘")
    print()
    print(f"✅  Done!  Output written to: {output_csv}")
    print()

if __name__ == "__main__":
    main()
