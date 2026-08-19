# 神经网络—ICCD—ACMD 项目复现实验命令
# 默认只定义函数，不会自动运行训练或评估。
# 使用前：Set-Location "D:\signal analysis"

$RepoRoot = "D:\signal analysis"
$Python = Join-Path $RepoRoot ".venv_ifnet\Scripts\python.exe"
$env:PYTHONPATH = "stage2_iccd/src;ifnet_stage1/src"

function Test-ProjectSmoke {
    Set-Location $RepoRoot
    & $Python -m ifnet_stage1.smoke_test
    & $Python -m stage2_iccd.smoke_test
    & $Python -m stage2_iccd.smoke_acmd_unrolled
}

function Test-FrozenHashes {
    Set-Location $RepoRoot
    $cfg = Get-Content -Raw "stage2_iccd\configs\frozen_blind_v2.json" | ConvertFrom-Json
    $checks = @(
        @{ Name = "adaptive_entry"; Path = $cfg.adaptive_entry.implementation; Expected = $cfg.adaptive_entry.sha256 },
        @{ Name = "active_v3"; Path = $cfg.active_count.deployment_checkpoint; Expected = $cfg.active_count.deployment_sha256 },
        @{ Name = "active_v4"; Path = $cfg.active_count.middle_specialist_checkpoint; Expected = $cfg.active_count.middle_specialist_sha256 },
        @{ Name = "signed_iq_v2"; Path = $cfg.signed_iq.deployment_checkpoint; Expected = $cfg.signed_iq.deployment_sha256 }
    )
    foreach ($item in $checks) {
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $item.Path).Hash
        [pscustomobject]@{
            Name = $item.Name
            Path = $item.Path
            Match = ($actual -eq $item.Expected)
            Expected = $item.Expected
            Actual = $actual
        }
    }
}

function Invoke-RealData1Validation {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.real_signal_validation `
        --config stage2_iccd/configs/real_signal_validation.json `
        --output-dir stage2_iccd/runs/real_signal_validation_v2_1to6
}

function Invoke-RealData2KnownKRegression {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.eval_adaptive_set2 `
        --config stage2_iccd/configs/real_signal_set2_validation.json `
        --active-checkpoint stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt `
        --middle-active-checkpoint stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt `
        --output-dir stage2_iccd/runs/adaptive_set2_v6_gated_known
}

function Invoke-RadarSignedIQV2 {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.eval_signed_iq_set2 `
        --input "实测数据2/雷达信号数据/Experiment/7.txt" `
        --checkpoint stage2_iccd/runs/signed_iq_radar_v2_identity/latest.pt `
        --output-dir stage2_iccd/runs/signed_iq_radar_v2_identity/real_radar
}

function Invoke-ActiveCountSyntheticBlind {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.eval_active_count `
        --checkpoint stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt `
        --middle-checkpoint stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt `
        --middle-min-primary-confidence 0.25 `
        --evaluation-seed 20260817 `
        --output-dir stage2_iccd/runs/blind_20260817/active_gated_v2
}

function Invoke-RadarSyntheticBlindV2 {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.eval_signed_iq_synthetic `
        --checkpoint stage2_iccd/runs/signed_iq_radar_v2_identity/latest.pt `
        --output-dir stage2_iccd/runs/blind_20260817/signed_v2 `
        --evaluation-seed 20260817
}

function Test-AcmdSafetySelector {
    Set-Location $RepoRoot
    & $Python -m stage2_iccd.eval_acmd_selector `
        --selector stage2_iccd/runs/acmd_selector_safety_mixed_v1/selector.pt `
        --csv `
          stage2_iccd/runs/acmd_candidate_safety_normal_v1/candidates.csv `
          stage2_iccd/runs/acmd_candidate_safety_hard_v1/candidates.csv `
          stage2_iccd/runs/acmd_candidate_safety_stress_v1/candidates.csv `
        --target safety `
        --thresholds 0.95 0.8 0.5 `
        --out-json stage2_iccd/runs/acmd_selector_safety_mixed_v1/handover_eval.json
}

function Show-HandoverWarnings {
    Write-Host "1. blind_20260817 是固定种子的合成盲测，不是实测数据3。" -ForegroundColor Yellow
    Write-Host "2. ACMD 只能作为受门控候选，不得改成无条件串联。" -ForegroundColor Yellow
    Write-Host "3. 当前工作树含大量未提交成果，不要执行 reset --hard 或 checkout -- .。" -ForegroundColor Red
    Write-Host "4. 第三组真实盲测必须使用 frozen_blind_v2.json，首轮不得调参。" -ForegroundColor Yellow
}
