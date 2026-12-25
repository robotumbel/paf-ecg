# run_attention_external.ps1
#
# External test of attention pooling against the mean posterior, on the GPU.
# Finished seeds are kept and skipped, so the run can be interrupted and started
# again. It refuses to start while another program is using the GPU.
#
# Usage, from this directory:
#     .\run_attention_external.ps1            # run or resume
#     .\run_attention_external.ps1 -Force     # start even if the GPU is in use
#
# Log: results_attention_external.log

param([switch]$Force)

$gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits) -split ","
$util = [int]$gpu[0]
$mem = [int]$gpu[1]
Write-Host "GPU: $util% busy, $mem MiB used"
if (($util -gt 30 -or $mem -gt 1500) -and -not $Force) {
    Write-Host "GPU is in use, not started. Run again when it is free, or use -Force." -ForegroundColor Yellow
    exit 1
}

# One line, and bash writes the log itself: see the notes in run_attention.ps1.
$inner = "cd '/mnt/d/Code-PhD/ECG/Haidar/create dataPTBXL' && TF_CPP_MIN_LOG_LEVEL=2 ./run_gpu.sh eval_attention_external.py 2>&1 | tee -a results_attention_external.log"
& wsl.exe -e bash -lc $inner
exit $LASTEXITCODE
