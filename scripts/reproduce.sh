#!/usr/bin/env bash
# Regenerate every deterministic result into $OUT (default repro_out/) and compare it
# with the committed docs/. A rerun never overwrites docs/; copy deliberately.
#
#   scripts/reproduce.sh              tests, equipment benchmarks, clinical benchmarks on the
#                                     committed sample, retrieval eval and RAG end to end
#                                     (BM25 and both dense models; needs requirements-embed.txt)
#   NO_DENSE=1 scripts/reproduce.sh   the same without the dense retrievers (no torch needed)
#   FULL=1 scripts/reproduce.sh       also the clinical benchmarks on the full 1,120-patient store
#                                     (data/operations.db after scripts/init_clinical_db.py)
#   LLM=1 scripts/reproduce.sh        also the three 20-call `claude -p` samples (spends real
#                                     LLM usage; outputs vary run to run and are not compared)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-repro_out}
PY=${PYTHON:-python3}
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/docs/rag"
D="$OUT/docs"

$PY -m pytest tests -q | tee "$D/test_output.txt"

$PY scripts/run_qa_benchmark.py                     > "$D/qa_benchmark_output.txt"
$PY scripts/run_action_validation_benchmark.py      > "$D/action_validation_output.txt"
$PY scripts/run_value_harness.py                    > "$D/value_harness_output.txt"
$PY scripts/run_out_of_scope_benchmark.py           > "$D/out_of_scope_benchmark_output.txt"
$PY scripts/run_clinical_qa_benchmark.py --sample   > "$D/clinical_qa_benchmark_sample_output.txt"
$PY scripts/run_write_confirmation_benchmark.py --sample > "$D/write_confirmation_benchmark_sample_output.txt"

DENSE_FLAG=""
SUBSET=""
if [[ "${NO_DENSE:-0}" == 1 ]]; then DENSE_FLAG="--no-dense"; SUBSET="--subset"; fi
$PY scripts/run_retrieval_eval.py $DENSE_FLAG 2>/dev/null > "$D/rag/retrieval_eval_output.txt"
$PY scripts/run_rag_end_to_end.py $DENSE_FLAG 2>/dev/null > "$D/rag/rag_end_to_end_output.txt"

if [[ "${FULL:-0}" == 1 ]]; then
  $PY scripts/run_clinical_qa_benchmark.py        > "$D/clinical_qa_benchmark_output.txt"
  $PY scripts/run_write_confirmation_benchmark.py > "$D/write_confirmation_benchmark_output.txt"
fi

if [[ "${LLM:-0}" == 1 ]]; then
  $PY scripts/run_live_llm_sample.py                > "$D/live_llm_sample_output.txt"
  $PY scripts/run_rag_live_sample.py                > "$D/rag/rag_live_sample_output.txt"
  if [[ "${FULL:-0}" == 1 ]]; then
    $PY scripts/run_clinical_langgraph_live_sample.py > "$D/clinical_langgraph_live_sample_output.txt"
  fi
fi

$PY scripts/check_outputs.py "$OUT" $SUBSET
echo "done: outputs in $OUT/"
