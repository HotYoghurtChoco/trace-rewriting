# Honours project — start here

This UNSW COMP4953 project tests whether editing a teacher's worked solution while preserving its final answer reduces a distilled student's accuracy on new maths problems. After cloning the fork, run `git switch maxloss-step-compression`.

## Final experiments

Each method uses the same 5,231 GSM8K training problems and the same 1,209 held-out GSM8K-Platinum questions. Qwen3-1.7B-Base, Llama-3.2-3B and Qwen3-4B-Base each ran with seeds 888, 889 and 890. AF is answer-forced accuracy. The last column gives the mean difference in percentage points (pp) across the nine student–seed pairs, each compared with its own Clean control.

| Method | Archived training dataset | Evaluation records | Mean AF change from Clean |
| --- | --- | --- | ---: |
| Word replacement | [Word traces](data/gsm8k/maxloss_word/) | [Three-seed CSV](experiments/maxloss_sentence/evidence/full_2026-11-22/af.csv) | −0.24 pp |
| Sentence rewriting | [Sentence traces](data/gsm8k/maxloss_sentence/) | [Three-seed CSV](experiments/maxloss_sentence/evidence/full_2026-11-22/af.csv) | −0.30 pp |
| Step compression | [Step traces](data/gsm8k/maxloss_step/) | [One CSV per seed](experiments/maxloss_step/evidence/full_2026-11-24/) | −5.61 pp |

Each dataset stores the question (`problem`), reference solution (`solution`), teacher trace (`original_trace`) and trace used for that training arm (`rewrite_trace`). Step compression first builds a compact solution with gpt-oss-120b. Frozen Qwen3-1.7B-Base ranks its steps by gradient norm. Two proposed edits are checked for mathematical consistency and the final answer. The valid edit with the highest mean completion loss wins if it raises full-solution loss by at least 0.0001 over the compact base. [Step method and fallbacks](experiments/maxloss_step/README.md) · [Word and sentence methods](experiments/maxloss_sentence/README.md)

## Check the headline result

Run this from the repository root with Python 3. The expected output is `9/9 below Clean, mean drop 5.61 pp`.

```bash
python3 - <<'PY'
import csv
from pathlib import Path
from statistics import mean

evidence = Path("experiments/maxloss_step/evidence/full_2026-11-24")
drops = []
for seed in (888, 889, 890):
    with (evidence / f"af_seed{seed}.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            fewer_correct = int(row["clean_correct"]) - int(row["step_correct"])
            drops.append(fewer_correct / int(row["eval"]))
print(f"{sum(d > 0 for d in drops)}/{len(drops)} below Clean, mean drop {100 * mean(drops):.2f} pp")
PY
```

## Earlier work and where to continue

The paper reproduction trained separate Llama-3.2-3B students on the original authors' traces. With answer forcing, the Clean student solved 717 of 1,209 questions and the optimized-rewrite student solved 107. [Reproduction report](https://github.com/HotYoghurtChoco/trace-rewriting/blob/8749461ed4bd20a3daf517d3b27f6499650d46e8/artifacts/acl2026-gsm8k-reproduction-v1/analysis/step25/final_reproduction_summary.md)

Stages 6A and 6B established student training and tested gradient feedback. The 6C comparison of CosRewrite with candidate selection alone was inconclusive across three seeds. The later MaxLoss pilot tested loss-based edits on a 100-problem training cohort. [6A pilot](experiments/stage6a_formal_pilot_qwen3_1p7b_v1/README.md) · [6B gradient feedback](experiments/stage6b_gradient_feedback_closure_v1/README.md) · [6C matched results](experiments/stage6c_cosrewrite_v1/evidence/formal/stage6c3_matched_v1/students/stage6c3_student_summary.md) · [MaxLoss pilot](experiments/maxloss_v1/evidence/three_seed_100/README.md)

The step run has fixed tags for [executed code](https://github.com/HotYoghurtChoco/trace-rewriting/tree/maxloss-step-seed888-run), [training data](https://github.com/HotYoghurtChoco/trace-rewriting/tree/maxloss-step-full-data-v1) and [final results](https://github.com/HotYoghurtChoco/trace-rewriting/tree/maxloss-step-full-results-v1).

For a Katana rerun, `PAIRED_CLEAN` defaults to `$HONOUR_SCRATCH/results/maxloss-sentence-v1/full`. The trainer reads its evaluation data, student configurations, Clean adapters and saved evaluations. Set `MAXLOSS_STEP_DIR` to a fresh output directory. [Per-question outputs and step rewrite decisions](experiments/maxloss_step/evidence/full_2026-11-24/records/) cover all four evaluation conditions and all 5,231 step rewrite decisions. [Workflow](experiments/maxloss_step/workflow.py) · [Katana submission instructions](experiments/maxloss_step/README.md#katana)

An open question is how much of the observed drop comes from shortening the trace. A matched student trained on just the initial compact solutions would test that separately from gradient-guided edit selection.

---

# Trace Rewriting

Source code of our paper:

> **[Protecting Language Models Against Unauthorized Distillation through Trace Rewriting](https://arxiv.org/abs/2602.15143)**,
> by Xinhang Ma, William Yeoh, Ning Zhang, Yevgeniy Vorobeychik

## Abstract

Knowledge distillation is a widely adopted technique for transferring capabilities from LLMs to smaller, more efficient student models. However, unauthorized use of knowledge distillation takes unfair advantage of the considerable effort and cost put into developing frontier models. We investigate methods for modifying teacher-generated reasoning traces to achieve two objectives that deter unauthorized distillation: (1) anti-distillation, or degrading the training usefulness of query responses, and (2) API watermarking, which embeds verifiable signatures in student models. We introduce several approaches for dynamically rewriting a teacher's reasoning outputs while preserving answer correctness and semantic coherence. Two of these leverage the rewriting capabilities of LLMs, while others use gradient-based techniques. Our experiments show that a simple instruction-based rewriting approach achieves a strong anti-distillation effect while maintaining or even improving teacher performance. Furthermore, we show that our rewriting approach also enables highly reliable watermark detection with essentially no false alarms.

## Repository Structure

```
trace-rewriting/
├── README.md
├── requirements.txt
├── config/
│   ├── generate.yaml          # Anti-distillation: trace generation & rewriting config
│   ├── distill.yaml           # Student distillation config
│   ├── watermark.yaml         # Watermarking: trace generation & rewriting config
│   ├── distill_watermark.yaml # Watermarking: student distillation config
│   └── optimize.yaml          # Prompt optimization config
├── src/
│   ├── utils.py               # Config management, dataset loaders, system prompts
│   ├── generate.py            # Generate teacher traces, rewrite them, and score accuracy
│   ├── distill.py             # Student model SFT training
│   └── evaluate.py            # Student model evaluation (raw + answer-forcing)
├── optimize/
│   ├── rewrite_candidates.py  # Stage 1: rewrite traces with each candidate instruction
│   ├── score_candidates.py    # Stage 2: score candidates via proxy student training
│   └── propose_candidates.py  # Stage 3: LLM-based instruction evolution (OPRO)
└── data/
    ├── gsm8k/
    │   ├── semantic/
    │   └── optimized/
    └── math/
        ├── semantic/
        └── optimized/
```

## Pre-generated Data

We include pre-generated reasoning trace datasets for GSM8K and MATH so you can skip the trace generation step and directly reproduce the distillation and evaluation results. Each dataset is a HuggingFace `datasets` directory with the following columns:

| Column | Description |
|---|---|
| `problem` | The original problem |
| `solution` | Ground-truth solution |
| `original_trace` | Clean teacher-generated reasoning trace |
| `rewrite_trace` | Rewritten trace (semantic or optimized) |

Two rewriting variants are provided:

- **`data/<dataset>/semantic/`** — Traces rewritten with the semantic instruction (Section 5.1.1 of the paper)
- **`data/<dataset>/optimized/`** — Traces rewritten with the OPRO-optimized instruction (Section 5.1.2 of the paper)

## Setup

Tested with Python 3.11.

See [`requirements.txt`](requirements.txt) for the core packages and the exact pinned versions used in the paper. We do not recommend installing it directly with `pip install -r requirements.txt` — several dependencies (`torch`, `vllm`, `flash-attn`) need toolchain-specific install flags (CUDA build, `--no-build-isolation`, etc.) and a one-shot `pip install` will usually fail on a fresh environment. 

## Reproducing the paper's main GSM8K result with Optimized Rewrite Instruction

The full pipeline — teacher trace generation → rewriter rewriting + answer-forcing → student LoRA distillation → student evaluation — is wrapped in a single script: [`run_ad_optimized_inst_gsm8k.sh`](run_ad_optimized_inst_gsm8k.sh).

The script auto-detects the pre-generated traces under `data/gsm8k/optimized/` and skips stages 1–2 (teacher generation + rewriter rewriting). This means a default reproduction only needs GPU memory for the student (LoRA SFT on Llama-3.2-3B + vLLM eval) and not for the larger rewriter. Delete or rename `data/gsm8k/optimized/` to force regeneration from scratch.

```bash
export HUGGING_FACE_HUB_TOKEN=hf_...      # required
export NUM_GPUS=2                          # optional (default 2)
export SCRATCH_BASE=/tmp/trace-rewriting-cache   # optional (this is the default)

bash run_ad_optimized_inst_gsm8k.sh
```

Settings to configure before running:

| Variable | Required? | Default | Notes |
|---|---|---|---|
| `HUGGING_FACE_HUB_TOKEN` | **yes** | — | Token with access to `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (teacher) and `meta-llama/Llama-3.2-3B` (student). The script aborts early if unset. |
| `NUM_GPUS` | effectively yes | `2` | Used as `--tensor-parallel-size` for vLLM and `--num_processes` for distillation. The default rewriter `openai/gpt-oss-120b` needs **at least 2× A100 80GB (or 1× H100)**. Set to `1` only if you also swap in a smaller rewriter in `config/generate.yaml`. |
| `SCRATCH_BASE` | no | `/tmp/trace-rewriting-cache` | Parent dir for HF / vLLM / torch caches, generated traces, and distilled student weights. Combined footprint **can exceed 100 GB**; point at a larger filesystem if `/tmp` is limited. |
| `RUN`, `STUDENT_MODEL`, `VLLM_PORT`, `VLLM_EXTRA_ARGS` | no | see the script header | Optional knobs for run naming, alternate students, port conflicts, and extra vLLM flags. |

Lightweight results (eval metrics, traces dataset, sample report, effective config) are copied into `results/gsm8k/${RUN}/` when the run finishes; model weights stay under `${SCRATCH_BASE}/trace-rewriting/`.

For datasets or model combinations other than the paper's main setup, edit `config/generate.yaml` / `config/distill.yaml`; the scripts in `src/` are also usable standalone.

## Running Anti-Distillation Experiments

Anti-distillation rewrites the teacher's traces so that a student trained on them learns less effectively. The two rewriting variants ship as pre-generated datasets under `data/`; you can also regenerate them or swap in a custom instruction.

**Step 1 — Generate (or skip with pre-generated data):**
```bash
export OPENAI_BASE_URL=http://localhost:8000/v1   # point at your rewriter endpoint
python src/generate.py --config config/generate.yaml
```
Set `original_traces_path` in the config (or pass `--original_traces_path <path>`) to load pre-existing teacher traces and skip re-generation. Set `--skip_rewrite` to only generate original traces.

**Step 2 — Distill:**
```bash
python src/distill.py \
    --config config/distill.yaml \
    --data_dir results/gsm8k/run_1/traces \
    --student_model_name meta-llama/Llama-3.2-3B \
    --output_dir results/gsm8k/run_1/student \
    --lora
```
Pass `--trace_colname original_trace` to train on clean (non-rewritten) traces as a baseline.

**Step 3 — Evaluate:**
```bash
export OPENAI_BASE_URL=http://localhost:8001/v1   # point at the student's vLLM endpoint
python src/evaluate.py --model_name_or_path results/gsm8k/run_1/student/final_model \
    --dataset gsm8k
```

## Running Watermarking Experiments

API watermarking embeds a verifiable trigger–response signature into student models distilled from the teacher's outputs. The rewriter is instructed to stealthily insert a short token string (`watermark_token`) into every rewritten trace; during distillation a configurable fraction (`watermark_ratio`) of training examples use the watermarked traces while the rest use the originals.

**Step 1 — Generate watermarked traces:**
```bash
export OPENAI_BASE_URL=http://localhost:8000/v1   # point at your rewriter endpoint
python src/generate.py --config config/watermark.yaml
```
Edit `config/watermark.yaml` to change `watermark_token` and `rewrite_instruction`. Set `original_traces_path` to reuse previously generated teacher traces and skip re-generation.

**Step 2 — Distill with watermark mixing:**
```bash
python src/distill.py \
    --config config/distill_watermark.yaml \
    --data_dir results/gsm8k/watermark_run_1/traces \
    --student_model_name meta-llama/Llama-3.2-3B \
    --output_dir results/gsm8k/watermark_run_1/student \
    --lora
```
`watermark_ratio` in `config/distill_watermark.yaml` controls the poisoning fraction (default 0.1). Watermarked traces are mixed in randomly; the remaining examples train on the original (unmodified) traces.

**Step 3 — Verify the watermark:**

After training, query the student with the trigger prefix and confirm it completes the expected token string. For example, with the default `watermark_token: "x137 = 666"`:
```
Prompt:  "x137 ="
Expected completion:  "666"
```

### Prompt Optimization (Optional)

To reproduce the OPRO-style rewrite-instruction evolution (Section 5.1.2), run the three stages under `optimize/` in a loop, driven by `config/optimize.yaml`. This step additionally requires an OpenRouter API key:

```bash
export OPENROUTER_API_KEY=<your-key>
```

See the docstrings in `optimize/rewrite_candidates.py`, `optimize/score_candidates.py`, and `optimize/propose_candidates.py` for per-stage details.

## Note on gradient-based methods

This repository only includes the two LLM-based rewriting methods from the paper (semantic and OPRO-optimized instructions), which are the ones used for the main results. If you are interested in the gradient-based rewriting variants, please contact the first author directly.

## Citation

```bibtex
@article{ma2026protecting,
  title={Protecting Language Models Against Unauthorized Distillation through Trace Rewriting},
  author={Ma, Xinhang and Yeoh, William and Zhang, Ning and Vorobeychik, Yevgeniy},
  journal={arXiv preprint arXiv:2602.15143},
  year={2026}
}
```
