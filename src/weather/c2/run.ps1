param(
    [Parameter(Mandatory=$true)][string]$EnvironmentDir,
    [ValidateSet('setup','check','run','plots')][string]$Action='check',
    [string]$Out='c2_verified'
)
$ErrorActionPreference = 'Stop'
$dir = [IO.Path]::GetFullPath($EnvironmentDir)
$python = Join-Path $dir 'venv\Scripts\python.exe'
$uv = Join-Path $dir 'venv\Scripts\uv.exe'
function Invoke-C2Process([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Program" }
}
$config = @{
    PYTHONUTF8='1'; PYTHONDONTWRITEBYTECODE='1'
    TMP="$dir\tmp"; TEMP="$dir\tmp"; TMPDIR="$dir\tmp"
    UV_CACHE_DIR="$dir\uv"; PIP_CACHE_DIR="$dir\pip"
    MPLCONFIGDIR="$dir\mpl"; NUMBA_CACHE_DIR="$dir\numba"
    PYTENSOR_FLAGS="base_compiledir=$dir\pytensor,cxx="
    OPENBLAS_NUM_THREADS='1'; OMP_NUM_THREADS='1'; MKL_NUM_THREADS='1'
}
$old = @{}
Push-Location (Join-Path $PSScriptRoot '..\..\..')
try {
    foreach ($key in $config.Keys) {
        $old[$key] = [Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key, $config[$key], 'Process')
    }
    if ($Action -eq 'setup') {
        [void][IO.Directory]::CreateDirectory($env:TMP)
        if (!(Test-Path -LiteralPath $python)) {
            Invoke-C2Process 'python' @('-m','venv','--without-pip',"$dir\venv")
        }
        if (!(Test-Path -LiteralPath $uv)) {
            Invoke-C2Process 'python' @('-m','pip','--python',$python,'install','--disable-pip-version-check','uv==0.14.0')
        }
        Invoke-C2Process $uv @('pip','install','--python',$python,'--only-binary',':all:','-r',"$PSScriptRoot\requirements.txt")
        Invoke-C2Process $uv @('pip','check','--python',$python)
    } elseif ($Action -eq 'check') {
        Invoke-C2Process $python @('-m','unittest','src.weather.c2.test_c2','src.weather.c2.test_reviewed','src.weather.c2.test_stability','src.weather.c2.test_readiness','src.weather.c2.test_stratified','src.weather.c2.test_transition_risk','src.weather.test_history')
        Invoke-C2Process $python @('tools/check.py')
        Invoke-C2Process $python @('tools/test_seed.py')
    } else {
        $params = @('-u','-m','src.weather.c2','--out',$Out)
        if ($Action -eq 'plots') { $params += '--plots-only' }
        Invoke-C2Process $python $params
    }
} finally {
    foreach ($key in $old.Keys) {
        [Environment]::SetEnvironmentVariable($key, $old[$key], 'Process')
    }
    Pop-Location
}
