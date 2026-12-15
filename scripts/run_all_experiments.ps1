[CmdletBinding()]
param(
    [ValidateSet('Environment', 'DatasetVerification', 'ExtractEmbeddings', 'Pilot', 'CrossValidation', 'Refit', 'Evaluate', 'IntegratedGradients', 'GroupedSHAP', 'Visualize', 'Comparison', 'Report', 'All')]
    [string]$Stage = 'Environment',
    [ValidateSet('davis', 'kiba', 'all')]
    [string]$Dataset = 'davis',
    [ValidateSet('graphdta-gat', 'gatv2')]
    [string]$Model = 'graphdta-gat',
    [string]$RunId = ('run-' + (Get-Date -Format 'yyyyMMdd-HHmmss')),
    [Nullable[int]]$SampleIndex,
    [int]$IgSteps = 128,
    [int]$ShapMaxEvals = 128
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$outputRoot = Join-Path $repo "outputs\experiments\$RunId"
$logRoot = Join-Path $outputRoot 'logs'
$configPath = Join-Path $repo 'configs\experiment_full.json'
$pilotConfigPath = Join-Path $repo 'configs\experiment_pilot.json'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project virtual environment Python not found: $python"
}
if ($RunId -notmatch '^[A-Za-z0-9._-]+$') { throw 'RunId may contain only letters, digits, dot, underscore, and dash.' }
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$transcriptPath = Join-Path $logRoot "$Stage-transcript.txt"
Start-Transcript -Path $transcriptPath -Append | Out-Null

function Invoke-Python {
    param([Parameter(Mandatory)][string[]]$Arguments)
    Write-Host ("[{0}] python {1}" -f (Get-Date -Format o), ($Arguments -join ' '))
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    & $python @Arguments
    $code = $LASTEXITCODE
    $timer.Stop()
    [pscustomobject]@{ timestamp = (Get-Date -Format o); command = ($Arguments -join ' '); exit_code = $code; duration_seconds = $timer.Elapsed.TotalSeconds } |
        ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $logRoot 'commands.jsonl') -Encoding utf8
    if ($code -ne 0) { throw "Python command failed with exit code $code" }
}

function Assert-DatasetAuthorization {
    param([Parameter(Mandatory)][string]$Name)
    $repositoryJson = & gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url
    $ghExitCode = $LASTEXITCODE
    if ($ghExitCode -ne 0) { throw 'GitHub CLI could not verify repository visibility; no benchmark files were accessed.' }
    try { $repositoryInfo = ($repositoryJson -join "`n") | ConvertFrom-Json }
    catch { throw 'GitHub CLI returned invalid repository visibility data; no benchmark files were accessed.' }
    if ($repositoryInfo.nameWithOwner -ne 'HassanG04/xai-gat-dta' -or -not $repositoryInfo.isPrivate) {
        throw 'HassanG04/xai-gat-dta is not verified private; no benchmark files were accessed.'
    }
    $configuration = Get-Content -LiteralPath (Join-Path $repo 'configs\benchmarks.json') -Raw | ConvertFrom-Json
    $entry = $configuration.datasets.$Name
    if ($null -eq $entry -or $entry.research_use_status -ne 'verified' -or [string]::IsNullOrWhiteSpace($entry.use_evidence)) {
        throw "$Name authorization is unresolved. No benchmark files were accessed. Complete the documented rights review before continuing."
    }
}

function Get-Datasets {
    if ($Dataset -eq 'all') { return @('davis', 'kiba') }
    return @($Dataset)
}

function Get-Models {
    return @('graphdta-gat', 'gatv2')
}

function Get-RunDirectory {
    param([string]$Name, [string]$Architecture)
    return Join-Path (Join-Path $outputRoot $Name) $Architecture
}

function Assert-FrozenFullConfig {
    $snapshotDirectory = Join-Path $outputRoot 'configuration'
    $snapshot = Join-Path $snapshotDirectory 'experiment_full.json'
    New-Item -ItemType Directory -Path $snapshotDirectory -Force | Out-Null
    if (Test-Path -LiteralPath $snapshot) {
        $currentHash = (Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash
        $frozenHash = (Get-FileHash -LiteralPath $snapshot -Algorithm SHA256).Hash
        if ($currentHash -ne $frozenHash) { throw "Full configuration changed after this run began: $snapshot" }
    } else {
        Copy-Item -LiteralPath $configPath -Destination $snapshot
    }
}

function Invoke-EnvironmentVerification {
    $code = "import sys, torch, torch_geometric, rdkit, scipy, transformers, captum, shap; print('Python:', sys.version.split()[0]); print('Torch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('CUDA free/total bytes:', torch.cuda.mem_get_info() if torch.cuda.is_available() else 'none'); print('PyG:', torch_geometric.__version__); print('RDKit:', rdkit.__version__); print('SciPy:', scipy.__version__); print('Transformers:', transformers.__version__); print('Captum:', captum.__version__); print('SHAP:', shap.__version__); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert torch.__version__ == '2.11.0+cu128'; assert torch.version.cuda == '12.8'; assert torch.cuda.is_available()"
    Invoke-Python @('-c', $code)
    Invoke-Python @('-m', 'pip', 'check')
    $checkpointMetadata = Join-Path $repo 'models\esm2_t12_35M\xai_gat_dta_model_metadata.json'
    if (-not (Test-Path -LiteralPath $checkpointMetadata -PathType Leaf)) {
        throw "Pinned local ESM-2 metadata not found: $checkpointMetadata"
    }
    $volumeName = (Split-Path -Qualifier $repo).TrimEnd(':')
    $volumeRoot = '{0}:\' -f $volumeName
    $driveInfo = [System.IO.DriveInfo]::new($volumeRoot)
    Write-Host ("Free disk bytes on {0}: {1}" -f $volumeName, $driveInfo.AvailableFreeSpace)
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
        if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi resource query failed.' }
    }
    Write-Host 'Environment and local ESM-2 metadata checks passed. No ESM weights were loaded by this stage.'
}

function Invoke-DatasetVerification {
    param([string]$Name)
    Assert-DatasetAuthorization $Name
    Write-Host "Bootstrapping exact pinned DeepDTA/GraphDTA files before auditing $Name."
    Invoke-Python @('scripts/bootstrap_data.py', '--dataset', $Name)
    Write-Host "Verifying source pins, SHA-256, Setting 1 folds, and preprocessing for $Name."
    Invoke-Python @('scripts/audit_splits.py', '--dataset', $Name)
    Invoke-Python @('scripts/preprocess_data.py', '--dataset', $Name)
    Invoke-Python @('scripts/run_eda.py', '--dataset', $Name)
    Invoke-Python @('scripts/verify_processed_benchmark.py', '--dataset', $Name, '--repo', $repo)
    $processed = Join-Path $repo "data\processed\v1\$Name"
    foreach ($file in @('drugs.csv', 'targets.csv', 'development.csv', 'test.csv', 'affinity_raw.npy')) {
        if (-not (Test-Path -LiteralPath (Join-Path $processed $file) -PathType Leaf)) {
            throw "Verified preprocessing output is missing: $processed\$file"
        }
    }
}

function Invoke-EmbeddingExtraction {
    param([string]$Name)
    Assert-DatasetAuthorization $Name
    Invoke-Python @('scripts/extract_esm_embeddings.py', $Name, '--repo', $repo,
        '--cache', (Join-Path $repo 'artifacts\esm_cache'))
}

function Invoke-Pilot {
    param([string]$Name, [string]$Architecture)
    Assert-DatasetAuthorization $Name
    $target = Join-Path (Get-RunDirectory $Name $Architecture) 'pilot\fold_0'
    if (Test-Path -LiteralPath $target) {
        $complete = (Test-Path (Join-Path $target 'best.pt')) -and
            (Test-Path (Join-Path $target 'validation_metrics.json')) -and
            (Test-Path (Join-Path $target 'history.json'))
        if ($complete) { Write-Host "Reusing completed pilot dataset=$Name model=$Architecture"; return }
        throw "Pilot output exists but is incomplete; preserving it: $target"
    }
    New-Item -ItemType Directory -Path (Split-Path $target -Parent) -Force | Out-Null
    Write-Host "Pilot dataset=$Name model=$Architecture fold=0 epochs=3"
    Invoke-Python @('scripts/train.py', $Name, '--fold', '0', '--model', $Architecture,
        '--config', $pilotConfigPath, '--output', $target)
}

function Invoke-CrossValidation {
    param([string]$Name, [string]$Architecture)
    Assert-DatasetAuthorization $Name
    Assert-FrozenFullConfig
    $cvRoot = Join-Path (Get-RunDirectory $Name $Architecture) 'cv'
    New-Item -ItemType Directory -Path $cvRoot -Force | Out-Null
    for ($fold = 0; $fold -lt 5; $fold++) {
        $foldRoot = Join-Path $cvRoot "fold_$fold"
        $complete = (Test-Path (Join-Path $foldRoot 'best.pt')) -and
            (Test-Path (Join-Path $foldRoot 'validation_metrics.json')) -and
            (Test-Path (Join-Path $foldRoot 'history.json'))
        if ($complete) {
            Write-Host "Skipping completed dataset=$Name model=$Architecture fold=$fold"
            continue
        }
        if (Test-Path -LiteralPath $foldRoot) {
            throw "Fold output exists but is incomplete; preserving it and refusing to overwrite: $foldRoot. Use a new RunId after inspecting the interruption."
        }
        Write-Host "Training dataset=$Name model=$Architecture fold=$fold"
        $timer = [System.Diagnostics.Stopwatch]::StartNew()
        Invoke-Python @('scripts/train.py', $Name, '--fold', "$fold", '--model', $Architecture,
            '--config', $configPath, '--output', $foldRoot)
        $timer.Stop()
        @{ dataset = $Name; model = $Architecture; fold = $fold; duration_seconds = $timer.Elapsed.TotalSeconds } |
            ConvertTo-Json | Set-Content -LiteralPath (Join-Path $foldRoot 'timing.json') -Encoding utf8
    }
    $summary = Join-Path $cvRoot 'cross_validation.json'
    if (Test-Path -LiteralPath $summary) {
        $prior = Get-Content -LiteralPath $summary -Raw | ConvertFrom-Json
        if (@($prior.validation_folds).Count -ne 5) { throw "Existing CV summary is incomplete; preserving it: $summary" }
    } else {
        Invoke-Python @('scripts/aggregate_cv.py', '--cv-root', $cvRoot)
    }
}

function Invoke-Refit {
    param([string]$Name, [string]$Architecture)
    Assert-DatasetAuthorization $Name
    Assert-FrozenFullConfig
    $architectureRoot = Get-RunDirectory $Name $Architecture
    $target = Join-Path $architectureRoot 'refit'
    if (Test-Path -LiteralPath (Join-Path $target 'final.pt')) { throw "Final checkpoint already exists; refusing overwrite: $target" }
    Invoke-Python @('scripts/refit.py', $Name, '--model', $Architecture,
        '--cv-root', (Join-Path $architectureRoot 'cv'), '--config', $configPath, '--output', $target)
}

function Invoke-TestEvaluation {
    param([string]$Name, [string]$Architecture)
    Assert-DatasetAuthorization $Name
    $architectureRoot = Get-RunDirectory $Name $Architecture
    $predictionFile = Join-Path $architectureRoot 'test_predictions.csv'
    if (Test-Path -LiteralPath $predictionFile) { throw "Test evaluation already exists; refusing overwrite: $predictionFile" }
    Invoke-Python @('scripts/evaluate.py', $Name, '--checkpoint', (Join-Path $architectureRoot 'refit\final.pt'),
        '--model', $Architecture, '--output', $predictionFile)
}

function Resolve-SampleIndex {
    if ($null -ne $SampleIndex) { return [string]$SampleIndex }
    $code = "import json; from pathlib import Path; p=Path('data/processed/v1')/'$($script:currentDataset)'/'test.csv'; import csv; f=p.open(encoding='utf-8',newline=''); print(min(int(r['sample_index']) for r in csv.DictReader(f)))"
    $index = & $python -c $code
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace(($index -join ''))) { throw 'Unable to select deterministic test explanation sample.' }
    return ($index -join '').Trim()
}

function Invoke-Explanation {
    param([string]$Name, [string]$Kind)
    Assert-DatasetAuthorization $Name
    $architectureRoot = Get-RunDirectory $Name 'gatv2'
    $sample = Resolve-SampleIndex
    $target = Join-Path $architectureRoot ("explanations\{0}\sample_{1}" -f $Kind, $sample)
    if (Test-Path -LiteralPath $target) { throw "Explanation output exists; refusing overwrite: $target" }
    $arguments = @('scripts/explain.py', $Name, '--sample-index', $sample,
        '--checkpoint', (Join-Path $architectureRoot 'refit\final.pt'), '--output-dir', $target,
        '--ig-steps', "$IgSteps")
    if ($Kind -eq 'shap' -or $Kind -eq 'visualization') {
        $arguments += @('--shap', '--shap-max-evals', "$ShapMaxEvals")
    }
    Invoke-Python $arguments
}

try {
    switch ($Stage) {
        'Environment' { Invoke-EnvironmentVerification }
        'DatasetVerification' { foreach ($name in Get-Datasets) { Invoke-DatasetVerification $name } }
        'ExtractEmbeddings' { foreach ($name in Get-Datasets) { Invoke-EmbeddingExtraction $name } }
        'Pilot' { foreach ($name in Get-Datasets) { Invoke-Pilot $name $Model } }
        'CrossValidation' { foreach ($name in Get-Datasets) { Invoke-CrossValidation $name $Model } }
        'Refit' { foreach ($name in Get-Datasets) { Invoke-Refit $name $Model } }
        'Evaluate' { foreach ($name in Get-Datasets) { Invoke-TestEvaluation $name $Model } }
        'IntegratedGradients' { foreach ($name in Get-Datasets) { $script:currentDataset = $name; Invoke-Explanation $name 'ig' } }
        'GroupedSHAP' { foreach ($name in Get-Datasets) { $script:currentDataset = $name; Invoke-Explanation $name 'shap' } }
        'Visualize' { foreach ($name in Get-Datasets) { $script:currentDataset = $name; Invoke-Explanation $name 'visualization' } }
        'Comparison' {
            Invoke-Python @('scripts/compare_models.py', '--root', $outputRoot,
                '--output-dir', (Join-Path $outputRoot 'comparison'), '--datasets', (Get-Datasets),
                '--models', (Get-Models))
        }
        'Report' {
            Invoke-Python @('scripts/generate_experimental_report.py', '--root', $outputRoot,
                '--output', (Join-Path $repo 'reports\FINAL_EXPERIMENTAL_REPORT.md'))
        }
        'All' {
            Invoke-EnvironmentVerification
            foreach ($name in Get-Datasets) { Assert-DatasetAuthorization $name }
            foreach ($name in Get-Datasets) { Invoke-DatasetVerification $name; Invoke-EmbeddingExtraction $name }
            foreach ($name in Get-Datasets) { foreach ($architecture in Get-Models) { Invoke-Pilot $name $architecture } }
            Write-Host 'Development-only pilots are complete. Review their validation outputs, wall times, and GPU memory, then freeze configs/experiment_full.json before continuing.'
            $approval = Read-Host 'Type CONTINUE to begin five-fold validation and subsequent test evaluation'
            if ($approval -cne 'CONTINUE') { throw 'Pipeline stopped after pilots; completed pilot outputs were preserved.' }
            Assert-FrozenFullConfig
            foreach ($name in Get-Datasets) { foreach ($architecture in Get-Models) { Invoke-CrossValidation $name $architecture } }
            foreach ($name in Get-Datasets) {
                foreach ($architecture in Get-Models) { Invoke-Refit $name $architecture; Invoke-TestEvaluation $name $architecture }
                $script:currentDataset = $name
                Invoke-Explanation $name 'ig'
                Invoke-Explanation $name 'shap'
            }
            Invoke-Python @('scripts/compare_models.py', '--root', $outputRoot,
                '--output-dir', (Join-Path $outputRoot 'comparison'), '--datasets', (Get-Datasets),
                '--models', (Get-Models))
            Invoke-Python @('scripts/generate_experimental_report.py', '--root', $outputRoot,
                '--output', (Join-Path $repo 'reports\FINAL_EXPERIMENTAL_REPORT.md'))
        }
    }
}
finally {
    Stop-Transcript | Out-Null
}
