# Full-cohort evaluation and step rewrite records

Each of the three students ran with seeds 888, 889 and 890. Under `evaluations/<model>/<seed>/`, the four gzip JSONL files contain the Clean, word, sentence and step outputs on the same 1,209 GSM8K-Platinum questions. The step comparison reused the Clean evaluation from the word and sentence run. Each model and seed therefore has one Clean file.

An evaluation row contains the problem, gold solution, raw output (`trace`), answer-forced output (`trace_af`), both correctness flags and generation length and finish reason. Join conditions by problem and gold solution. Sum `is_af_correct` to recover the published correct count. The original evaluation JSONL bytes are preserved inside gzip.

For example, run this from the repository root to recover the Clean and Step counts for Qwen3-1.7B-Base, seed 888.

```python
import gzip
import json
from pathlib import Path

root = Path("experiments/maxloss_step/evidence/full_2026-11-24/records")
for arm in ("clean", "step"):
    with gzip.open(root / f"evaluations/qwen1p7b/888/{arm}.jsonl.gz", "rt", encoding="utf-8") as rows:
        print(arm, sum(json.loads(line)["is_af_correct"] for line in rows))
```

Under `step_rewrites/`, shards 000 through 052 follow the original GSM8K training order. The first 52 contain 100 rows each and the last contains 31. Each row stores its training index, problem, gold solution, original trace, final trace and step decision. The decision records the compact base, gradient-selected passage, proposals, checks and losses reached by that example. A fallback can occur before proposals exist. The export keeps the recorded row timing and the PBS job number with its array index, where present. It omits the scheduler hostname suffix.

The final training Arrow dataset is shuffled. Match the problem, gold solution and original trace to find the corresponding training row. The archive checks every final trace this way. [Step training data](../../../../../data/gsm8k/maxloss_step/) · [Step selection totals](../rewrite_summary.json) · [Step AF by seed](../) · [Word and sentence AF](../../../../maxloss_sentence/evidence/full_2026-11-22/af.csv)

The [manifest](manifest.json) lists row counts and SHA-256 hashes for both the gzip files and their decompressed JSONL. It also records the Git objects for the reference tables and training datasets. Evaluation entries include the number of correct answer-forced outputs.
