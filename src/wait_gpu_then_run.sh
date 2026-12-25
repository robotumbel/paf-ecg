#!/usr/bin/env bash
# Waits until the GPU has been idle for three checks in a row (15 minutes),
# then runs the external attention test. Idle means no other compute process and
# utilisation under 15%. Gives up after 7 days.
cd "$(dirname "$0")"
SMI="/mnt/c/Windows/System32/nvidia-smi.exe"
[ -x "$SMI" ] || SMI=nvidia-smi
idle=0
for i in $(seq 1 2016); do
    util=$($SMI --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -dc '0-9')
    apps=$($SMI --query-compute-apps=pid --format=csv,noheader | grep -c .)
    if [ "${util:-100}" -lt 15 ] && [ "$apps" -eq 0 ]; then idle=$((idle + 1)); else idle=0; fi
    echo "$(date '+%F %T') util=${util}% apps=${apps} idle_checks=${idle}" >> wait_gpu.log
    if [ "$idle" -ge 3 ]; then
        echo "$(date '+%F %T') GPU free, starting" >> wait_gpu.log
        TF_CPP_MIN_LOG_LEVEL=2 ./run_gpu.sh eval_attention_external.py >> results_attention_external.log 2>&1
        status=$?
        echo "$(date '+%F %T') finished with status $status" >> wait_gpu.log
        exit $status
    fi
    sleep 300
done
echo "$(date '+%F %T') gave up waiting" >> wait_gpu.log
exit 1
