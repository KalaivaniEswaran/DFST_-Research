# Build All Figures for DFST-Leuk Research
# [ignoring loop detection]

# 1. Ensure output directory exists
mkdir -Force outputs/figures

# 2. Run all figure scripts in order
$figure_scripts = Get-ChildItem src/figures/fig_*.py | Sort-Object Name

foreach ($script in $figure_scripts) {
    Write-Host "--- Generating $($script.Name) ---" -ForegroundColor Cyan
    python -m src.figures.$($script.BaseName)
}

# 3. List and Assert
Write-Host "`n--- Verification ---" -ForegroundColor Green
$pngs = Get-ChildItem outputs/figures/*.png
$pdfs = Get-ChildItem outputs/figures/*.pdf

Write-Host "Total PNGs: $($pngs.Count)"
Write-Host "Total PDFs: $($pdfs.Count)"

if ($pngs.Count -eq 20 -and $pdfs.Count -eq 20) {
    Write-Host "SUCCESS: Exactly 20 figure pairs generated." -ForegroundColor Green
} else {
    Write-Host "FAILURE: Expected 20 figure pairs, found $($pngs.Count) PNGs and $($pdfs.Count) PDFs." -ForegroundColor Red
    exit 1
}
