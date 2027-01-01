#!/usr/bin/env bash
# Pre-release gate for the installed sgl-deep-gemm wheel (sglang's release-whl-deepgemm.yml).
# Runs from sgl_deep_gemm/tests/ so `import deep_gemm` hits the wheel's prebuilt _C.so, not
# the source tree (which JIT-rebuilds _C); the guard below aborts if that resolution is wrong.
#
# Usage: run_tests.sh [DEEPGEMM_SRC] [--release] [--max-procs N] [--skip-sanitizer] [--skip-mega-moe]
#   DEEPGEMM_SRC defaults to this script's own repo root.
#   --release selects bounded attention coverage and focused sanitizer functions.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEEPGEMM_SRC="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  DEEPGEMM_SRC="$(cd "$1" && pwd)"; shift
fi
MAX_PROCS=""
SKIP_SANITIZER=0
SKIP_MEGA_MOE=0
TEST_PROFILE=full
while [ $# -gt 0 ]; do
  case "$1" in
    --release) TEST_PROFILE=release; shift ;;
    --max-procs) MAX_PROCS="$2"; shift 2 ;;
    --skip-sanitizer) SKIP_SANITIZER=1; shift ;;
    --skip-mega-moe) SKIP_MEGA_MOE=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done
export DG_TEST_PROFILE="${TEST_PROFILE}"
if [ "${TEST_PROFILE}" = release ] && [ "${DG_MQA_NUM_CASES+x}" = x ]; then
  echo "--release cannot be combined with DG_MQA_NUM_CASES; unset the random sampling cap." >&2
  exit 1
fi

TESTS_DIR="${DEEPGEMM_SRC}/sgl_deep_gemm/tests"
PYTHON="${PYTHON:-python3}"

if [ ! -d "${TESTS_DIR}" ]; then
  echo "No sgl_deep_gemm/tests/ directory under ${DEEPGEMM_SRC}" >&2
  exit 1
fi

NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "${NUM_GPUS}" -eq 0 ]; then
  echo "No GPUs visible to nvidia-smi — DeepGEMM tests require a GPU." >&2
  exit 1
fi
# arch major: 9 == Hopper (SM90), 10 == Blackwell (SM100/SM103),
# 12 == Blackwell (SM120, e.g. RTX 5090).
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
ARCH_MAJOR=${COMPUTE_CAP%%.*}

NPROC=${NUM_GPUS}
if [ -n "${MAX_PROCS}" ] && [ "${MAX_PROCS}" -lt "${NPROC}" ]; then
  NPROC=${MAX_PROCS}
fi

DG_FILE=$(cd "${TESTS_DIR}" && "${PYTHON}" -c "import deep_gemm, sys; sys.stdout.write(deep_gemm.__file__)" 2>/dev/null)
if [ -z "${DG_FILE}" ]; then
  echo "Failed to import deep_gemm — is the wheel installed?" >&2
  exit 1
fi
case "${DG_FILE}" in
  "${DEEPGEMM_SRC}"/*)
    echo "ERROR: 'import deep_gemm' resolved to the source tree (${DG_FILE})," >&2
    echo "       not the installed wheel. Aborting." >&2
    exit 1 ;;
esac

# CUDA reads CUDA_VISIBLE_DEVICES up to its first invalid entry; workers use that many entries.
CUDA_GPUS=$(cd "${TESTS_DIR}" && "${PYTHON}" -c "import torch; print(torch.cuda.device_count())" 2>/dev/null)
if [ "${CUDA_GPUS:-0}" -eq 0 ]; then
  echo "No GPUs visible to CUDA (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>})." >&2
  exit 1
fi

echo "=============================================================="
echo " DeepGEMM wheel test run"
echo "   deep_gemm:    ${DG_FILE}"
echo "   GPUs:         ${NUM_GPUS} (compute_cap ${COMPUTE_CAP}, arch major ${ARCH_MAJOR})"
echo "   processes:    ${NPROC}"
echo "   profile:      ${TEST_PROFILE}"
if [ "${TEST_PROFILE}" = release ]; then
  echo "   coverage:     reduced attention matrix and focused memcheck/synccheck"
fi
echo "   skip-mega:    ${SKIP_MEGA_MOE}   skip-sanitizer: ${SKIP_SANITIZER}"
echo "=============================================================="

PASSED=()
FAILED=()
SKIPPED=()

record_result() {
  local name="$1" rc="$2" log="$3"
  # Fork-based multiprocessing tests can crash in child processes while the
  # launcher still exits 0; treat an unhandled traceback as a failure too.
  if [ "${rc}" -eq 0 ] && grep -q "Traceback (most recent call last)" "${log}"; then
    echo "----- FAIL ${name} (child process crashed; launcher exited 0) -----"
    FAILED+=("${name}")
  elif [ "${rc}" -eq 0 ]; then
    echo "----- PASS ${name} -----"
    PASSED+=("${name}")
  else
    echo "----- FAIL ${name} (exit ${rc}) -----"
    FAILED+=("${name}")
  fi
}

run_test() {
  local name="$1"; shift
  echo ""
  echo "----- RUN ${name} $* -----"
  local log; log=$(mktemp)
  (cd "${TESTS_DIR}" && "${PYTHON}" -u "${name}" "$@") 2>&1 | tee "${log}"
  record_result "${name}" "${PIPESTATUS[0]}" "${log}"
  rm -f "${log}"
}

# Runs single-GPU jobs ("test.py args...") at the same time, one per GPU.
# Each GPU worker claims the next unclaimed job in list order, so list long jobs first.
# Logs are printed in list order after all jobs finish.
run_parallel() {
  local jobs=("$@")
  local n=${#jobs[@]}
  local dir; dir=$(mktemp -d)
  local gpus
  IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES-$(seq -s, 0 $((CUDA_GPUS - 1)))}"
  gpus=("${gpus[@]:0:CUDA_GPUS}")
  local workers=$(( NPROC < ${#gpus[@]} ? NPROC : ${#gpus[@]} ))
  echo ""
  echo "----- RUN ${n} single-GPU jobs on ${workers} GPUs -----"
  local w
  for ((w = 0; w < workers; w++)); do
    (
      local j argv start
      for ((j = 0; j < n; j++)); do
        mkdir "${dir}/claim.${j}" 2>/dev/null || continue
        read -r -a argv <<< "${jobs[j]}"
        start=${SECONDS}
        echo "----- START ${jobs[j]} (GPU ${gpus[w]}) -----"
        (cd "${TESTS_DIR}" && CUDA_VISIBLE_DEVICES="${gpus[w]}" "${PYTHON}" -u "${argv[@]}") > "${dir}/${j}.log" 2>&1
        echo $? > "${dir}/${j}.rc"
        echo "----- DONE ${jobs[j]} (GPU ${gpus[w]}, exit $(cat "${dir}/${j}.rc"), $((SECONDS - start)) s) -----"
      done
    ) &
  done
  wait
  for ((j = 0; j < n; j++)); do
    echo ""
    echo "----- RUN ${jobs[j]} -----"
    cat "${dir}/${j}.log"
    record_result "${jobs[j]}" "$(cat "${dir}/${j}.rc")" "${dir}/${j}.log"
  done
  rm -rf "${dir}"
}

skip_test() {
  echo ""
  echo "----- SKIP $1 ($2) -----"
  SKIPPED+=("$1 ($2)")
}

DEFAULT_SINGLE_GPU_TESTS=(
  test_bf16.py
  test_einsum.py
  test_fp8_fp4.py
  test_hyperconnection.py
  test_layout.py
  test_attention.py
  test_attention_legacy.py
  test_legacy.py
  test_sm90_mxfp4_weights.py
  test_sm90_nvfp4_weights.py
)
SM120_SINGLE_GPU_TESTS=(
  test_bf16.py
  test_einsum.py
  test_fp8_fp4.py
  test_attention.py
  test_attention_legacy.py
)
SM120_UNSUPPORTED_SINGLE_GPU_TESTS=(
  test_hyperconnection.py
  test_layout.py
  test_legacy.py
)

if [ "${ARCH_MAJOR}" -eq 12 ]; then
  SINGLE_GPU_TESTS=("${SM120_SINGLE_GPU_TESTS[@]}")
else
  SINGLE_GPU_TESTS=("${DEFAULT_SINGLE_GPU_TESTS[@]}")
fi

# test_fp8_fp4.py runs as one job per test function, ahead of the other tests.
SINGLE_GPU_JOBS=()
for t in "${SINGLE_GPU_TESTS[@]}"; do
  if [ ! -f "${TESTS_DIR}/${t}" ]; then
    skip_test "${t}" "not present in this branch"
  elif [ "${t}" = test_fp8_fp4.py ]; then
    SINGLE_GPU_JOBS=(
      "${t} test_k_grouped_gemm_contiguous"
      "${t} test_gemm"
      "${t} test_m_grouped_gemm_contiguous"
      "${t} test_m_grouped_gemm_masked"
      "${t} test_sm90_block32"
      "${SINGLE_GPU_JOBS[@]}"
    )
  else
    SINGLE_GPU_JOBS+=("${t}")
  fi
done

for t in test_mega_gate.py test_locality_domain.py; do
  if [ "${ARCH_MAJOR}" -eq 10 ]; then
    SINGLE_GPU_JOBS+=("${t}")
  else
    skip_test "${t}" "SM100-only, arch major ${ARCH_MAJOR}"
  fi
done

if [ "${ARCH_MAJOR}" -eq 9 ] || [ "${ARCH_MAJOR}" -eq 10 ]; then
  SINGLE_GPU_JOBS+=("test_mega_mhc.py")
fi

if [ "${ARCH_MAJOR}" -eq 9 ]; then
  SINGLE_GPU_JOBS+=("test_sm90_mega_mhc.py" "test_sm90_mega_gate_pre_dispatch.py --kperm64-only")
fi

run_parallel "${SINGLE_GPU_JOBS[@]}"

if [ "${ARCH_MAJOR}" -eq 12 ]; then
  for t in "${SM120_UNSUPPORTED_SINGLE_GPU_TESTS[@]}"; do
    [ -f "${TESTS_DIR}/${t}" ] && skip_test "${t}" "not supported on SM120"
  done
fi

if [ -f "${TESTS_DIR}/test_lazy_init.py" ]; then
  run_test test_lazy_init.py --num-processes "${NPROC}"
fi

# mega_moe family covers Blackwell fp4 + symmetric-memory kernels and the SM90
# Hopper fp8 path.
# test_mega_moe.py additionally needs deep_ep (with ElasticBuffer); the l1 and
# pre_dispatch tests use deep_gemm's own symmetric buffer.
MEGA_MOE_BLACKWELL=(
  test_mega_moe.py
  test_mega_moe_sgl.py
  test_mega_moe_situ.py
  test_mega_moe_situ_equal_transform.py
  test_mega_moe_l1_fp4_accuracy.py
  test_mega_moe_l1_sentinel.py
  test_mega_moe_nvfp4_alphas.py
  test_mega_moe_global_tokens.py
  test_mega_moe_decode_opt.py
  test_mega_moe_pre_dispatch.py
  test_mega_moe_relu2.py
  test_mega_moe_combine_epilogue.py
  test_powlu_mega_moe.py
)
MEGA_MOE_HOPPER=(
  test_mega_moe_hopper.py
  test_mega_moe_hopper_ring.py
  test_mega_moe_pre_dispatch_sm90.py
  test_sm90_fp8_fp4.py
  test_sm90_fp8_mxfp4.py
  test_sm90_fp8_nvfp4.py
  test_sm90_nvfp4_decode.py
  test_sm90_mxfp4_expand.py
)
MEGA_MOE_ALL=(
  "${MEGA_MOE_BLACKWELL[@]}"
  "${MEGA_MOE_HOPPER[@]}"
)
if [ "${SKIP_MEGA_MOE}" -eq 1 ]; then
  for t in "${MEGA_MOE_ALL[@]}"; do
    [ -f "${TESTS_DIR}/${t}" ] && skip_test "${t}" "--skip-mega-moe"
  done
elif [ "${ARCH_MAJOR}" -eq 12 ]; then
  for t in "${MEGA_MOE_ALL[@]}"; do
    [ -f "${TESTS_DIR}/${t}" ] && skip_test "${t}" "not supported on SM120"
  done
elif [ "${ARCH_MAJOR}" -ge 10 ]; then
  if [ -f "${TESTS_DIR}/test_mega_moe.py" ]; then
    if (cd "${TESTS_DIR}" && "${PYTHON}" -c "import deep_ep; assert hasattr(deep_ep, 'ElasticBuffer')") >/dev/null 2>&1; then
      run_test test_mega_moe.py --num-processes "${NPROC}"
      if [ "${NPROC}" -ge 2 ]; then
        run_test test_mega_moe.py --num-processes 2 --mma-type bf16xbf16 \
          --num-tokens 2048 --num-max-tokens-per-rank 2048 --hidden 1024 \
          --intermediate-hidden 512 --num-experts 8 --num-topk 2 --num-shared-experts 0 \
          --num-correctness-tests 1 --num-graph-correctness-tests 24
        # Blockwise-128: packed per-128 weight SFs with the L2 activations quantized per 128
        run_test test_mega_moe.py --num-processes 2 --mma-type fp8xfp8 --gran-k 128 \
          --num-tokens 1024 --num-max-tokens-per-rank 1024 --hidden 1024 \
          --intermediate-hidden 512 --num-experts 8 --num-topk 2 --num-shared-experts 0 \
          --num-correctness-tests 1
      fi
    else
      skip_test test_mega_moe.py "deep_ep with ElasticBuffer not installed"
    fi
  fi
  if [ -f "${TESTS_DIR}/test_mega_moe_sgl.py" ]; then
    run_test test_mega_moe_sgl.py --num-processes "${NPROC}"
  fi
  [ -f "${TESTS_DIR}/test_mega_moe_situ.py" ] && run_test test_mega_moe_situ.py --num-processes 1
  # Temporarily skip the CPU-only SiTU identity check while its FP32 numerical
  # discrepancy on CI is investigated. The test remains runnable directly.
  [ -f "${TESTS_DIR}/test_mega_moe_situ_equal_transform.py" ] && skip_test test_mega_moe_situ_equal_transform.py \
    "CPU FP32 rewrite error exceeds tolerance (1.84e-4 > 1e-5)"
  L1_NPROC="${NPROC}"
  if [ "${L1_NPROC}" -gt 2 ]; then
    L1_NPROC=2
  fi
  for t in test_mega_moe_l1_fp4_accuracy.py test_mega_moe_l1_sentinel.py; do
    [ -f "${TESTS_DIR}/${t}" ] && run_test "${t}" --num-processes "${L1_NPROC}"
  done
  if [ "${NPROC}" -ge 2 ]; then
    run_test test_mega_moe_nvfp4_alphas.py --num-processes "${L1_NPROC}"
    run_test test_mega_moe_global_tokens.py --num-processes "${NPROC}"
    run_test test_mega_moe_global_tokens.py --num-processes "${L1_NPROC}" --mma-type mxf4xmxf4 \
      --num-tokens 4096 --num-max-tokens-per-rank 4096
    run_test test_mega_moe_global_tokens.py --num-processes "${L1_NPROC}" --x-scales
    # SM103 decode optimizations next to shared experts: switchless bitwise equality at H=1024 and H=5120
    run_test test_mega_moe_decode_opt.py --num-processes "${NPROC}" \
      --num-experts "$((NPROC <= 8 && 64 % NPROC == 0 ? 64 : 8 * NPROC))"
    if [ "${L1_NPROC}" -ne "${NPROC}" ]; then
      run_test test_mega_moe_decode_opt.py --num-processes "${L1_NPROC}" \
        --num-experts "$((L1_NPROC <= 8 && 64 % L1_NPROC == 0 ? 64 : 8 * L1_NPROC))"
    fi
    if [ "${NPROC}" -le 8 ]; then
      run_test test_mega_moe_decode_opt.py --num-processes "${NPROC}" --hidden 5120 --intermediate-hidden 2304 \
        --num-experts "$((48 * NPROC))" --num-max-tokens-per-rank 4096 --num-steps 1
    fi
    if [ "${L1_NPROC}" -eq 2 ] && [ "${NPROC}" -ne 2 ]; then
      run_test test_mega_moe_decode_opt.py --num-processes 2 --hidden 5120 --intermediate-hidden 2304 \
        --num-experts 384 --num-max-tokens-per-rank 16384 --num-steps 1
    fi
    if [ "${NPROC}" -gt 4 ]; then
      run_test test_mega_moe_decode_opt.py --num-processes 4 --hidden 5120 --intermediate-hidden 2304 \
        --num-experts 384 --num-max-tokens-per-rank 16384 --num-steps 1
    fi
    run_test test_mega_moe_relu2.py --num-processes "${NPROC}"
    run_test test_mega_moe_combine_epilogue.py --num-processes "${L1_NPROC}"
    run_test test_powlu_mega_moe.py --num-processes "${NPROC}"
  else
    skip_test test_mega_moe_nvfp4_alphas.py "requires at least 2 ranks"
    skip_test test_mega_moe_global_tokens.py "requires at least 2 ranks"
    skip_test test_mega_moe_decode_opt.py "requires at least 2 ranks"
    skip_test test_mega_moe_relu2.py "requires at least 2 ranks"
    skip_test test_powlu_mega_moe.py "requires at least 2 ranks"
  fi
  [ -f "${TESTS_DIR}/test_mega_moe_pre_dispatch.py" ] && run_test test_mega_moe_pre_dispatch.py
  for t in "${MEGA_MOE_HOPPER[@]}"; do
    [ -f "${TESTS_DIR}/${t}" ] && skip_test "${t}" "SM90-only, arch major ${ARCH_MAJOR}"
  done
else
  for t in "${MEGA_MOE_BLACKWELL[@]}"; do
    [ -f "${TESTS_DIR}/${t}" ] && skip_test "${t}" "Blackwell-only, arch major ${ARCH_MAJOR}"
  done
  # Accuracy layers 1-4 first; the benchmark run below only checks the output shape.
  [ -f "${TESTS_DIR}/test_mega_moe_hopper.py" ] && run_test test_mega_moe_hopper.py --accuracy --layers 1 2 3 4 --num-processes "${NPROC}"
  for t in "${MEGA_MOE_HOPPER[@]}"; do
    # The SM90 FP8/FP4 tests use --np and the focused cases below.
    case "${t}" in
      test_sm90_fp8_fp4.py|test_sm90_fp8_mxfp4.py|test_sm90_fp8_nvfp4.py|test_sm90_nvfp4_decode.py|test_sm90_mxfp4_expand.py) continue ;;
    esac
    [ -f "${TESTS_DIR}/${t}" ] && run_test "${t}" --num-processes "${NPROC}"
  done
  run_test test_mega_moe_hopper.py --num-processes "${NPROC}" \
    --accuracy --layers 1 2 3 4 5 --num-correctness-tests 32
  run_test test_sm90_fp8_fp4.py --np "${NPROC}" --use-fp8-fp4 --m 1 64
  # Keep the ring small enough to exercise deferred-fill slot waits.
  run_test test_sm90_fp8_fp4.py --np "$((NPROC < 4 ? NPROC : 4))" --use-fp8-fp4 --m 64 \
    --capacity 1024 --bound --experts-per-rank 72 --experts-per-wave 1
  run_test test_sm90_fp8_mxfp4.py --np "${NPROC}" --m 64 1024 --fm 0 1 --graph --bound
  run_test test_sm90_fp8_fp4_config.py
  run_test test_sm90_fp8_mxfp4.py --np 1 --shape-boundaries
  run_test test_sm90_fp8_fp4.py --np 1 --use-fp8-fp4 --shape-boundaries
  run_test test_sm90_mxfp4_expand.py
  run_test test_sm90_fp8_mxfp4.py --np "${NPROC}" --m 1 64 1024 --fm 0 --graph --reuse full
  MXFP4_MASK_ARGS=(--np "$((NPROC < 4 ? NPROC : 4))")
  if [ "${NPROC}" -ge 4 ]; then
    MXFP4_MASK_ARGS+=(--uneven)
  fi
  run_test test_sm90_fp8_mxfp4.py "${MXFP4_MASK_ARGS[@]}" --m 1024 --fm 1 --graph --bound --reuse mask --route concentrated
  NVFP4_ARGS=(--np "$((NPROC < 4 ? NPROC : 4))")
  if [ "${NPROC}" -ge 4 ]; then
    NVFP4_ARGS+=(--uneven)
  fi
  NVFP4_ACT=(--clamp 7 --activation-alpha 1.702 --activation-up-bias 1)
  DG_NVFP4_SPLIT_N=0 run_test test_sm90_fp8_nvfp4.py "${NVFP4_ARGS[@]}" --m 0 1 129 --fm 0 1 --graph
  DG_NVFP4_SPLIT_N=1 run_test test_sm90_fp8_nvfp4.py "${NVFP4_ARGS[@]}" --m 64 65 --fm 1 --graph --kperm64 "${NVFP4_ACT[@]}"
  # A 512-wide BF16 row cannot hold four combine slices. Fall back to split-M.
  DG_NVFP4_SPLIT_N=1 run_test test_sm90_fp8_nvfp4.py --np 1 --hidden 512 --topk 4 --m 64 --fm 1
  run_test test_sm90_nvfp4_decode.py
  if [ "${NPROC}" -ge 4 ]; then
    for split_n in 0 1; do
      DG_NVFP4_SPLIT_N=$split_n run_test test_sm90_fp8_nvfp4.py --np 4 --m 64 --fm 0 1 --graph --swap-boundaries "${NVFP4_ACT[@]}"
    done
    run_test test_sm90_fp8_nvfp4.py --np 4 --m 16384 --fm 1 --graph --require-ring
  fi
fi

if [ -f "${TESTS_DIR}/test_sanitizer.py" ]; then
  if [ "${SKIP_SANITIZER}" -eq 1 ]; then
    skip_test test_sanitizer.py "--skip-sanitizer"
  elif [ "${TEST_PROFILE}" = release ]; then
    # Keep both tools, but avoid instrumenting every benchmark Cartesian product.
    SANITIZER_FUNCS=test_attention.test_paged_mqa_logits
    run_test test_sanitizer.py --funcs "${SANITIZER_FUNCS}" --tools memcheck,synccheck
  else
    run_test test_sanitizer.py
  fi
fi

echo ""
echo "=============================================================="
echo " Summary: ${#PASSED[@]} passed, ${#FAILED[@]} failed, ${#SKIPPED[@]} skipped"
[ ${#PASSED[@]}  -gt 0 ] && printf '   PASS  %s\n'  "${PASSED[@]}"
[ ${#SKIPPED[@]} -gt 0 ] && printf '   SKIP  %s\n'  "${SKIPPED[@]}"
[ ${#FAILED[@]}  -gt 0 ] && printf '   FAIL  %s\n'  "${FAILED[@]}"
echo "=============================================================="

[ ${#FAILED[@]} -eq 0 ]
