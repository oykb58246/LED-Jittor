param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("python", "pytest")]
    [string]$Tool,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ToolArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = "/home/led/venvs/led-jittor/bin/python"
$Executable = if ($Tool -eq "pytest") {
    "/home/led/venvs/led-jittor/bin/pytest"
} else {
    $Python
}

$WslArgs = @(
    "--distribution", "Ubuntu-22.04",
    "--user", "led",
    "--cd", $ProjectRoot,
    "--exec"
)

if ($env:LED_USE_CUDA -eq "1") {
    $GpuHome = "/home/led/.jittor_gpu"
    $Nvcc = "/home/led/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux/bin/nvcc"
    & wsl.exe @WslArgs /usr/bin/env "JITTOR_HOME=$GpuHome" "nvcc_path=$Nvcc" "use_cutlass=0" "JT_SYNC=1" $Executable @ToolArgs
} else {
    & wsl.exe @WslArgs /usr/bin/env "JITTOR_HOME=/home/led" "nvcc_path=" $Executable @ToolArgs
}
exit $LASTEXITCODE
