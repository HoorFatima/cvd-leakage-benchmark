# Builds the manuscript and supplementary figures (Windows PowerShell).
# Usage, after ccpe_experiments.py:  .\make_figures.ps1 -Run ccpe_run -Out_ figures
param([string]$Run = 'ccpe_run', [string]$Out_ = 'figures')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$in = (Resolve-Path $Run).Path
$out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out_)
New-Item -ItemType Directory -Force $out | Out-Null

# all drawing is done in points (1/72 in) on an 1151 dpi canvas
function New-Canvas($wpt, $hpt) {
  $bmp = New-Object Drawing.Bitmap ([int]($wpt * 1151 / 72)), ([int]($hpt * 1151 / 72)), ([Drawing.Imaging.PixelFormat]::Format24bppRgb)
  $bmp.SetResolution(1151, 1151)
  $g = [Drawing.Graphics]::FromImage($bmp)
  $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAlias'
  $g.Clear([Drawing.Color]::White)
  $g.PageUnit = 'Point'
  [pscustomobject]@{ b = $bmp; g = $g }
}
function Save-Canvas($c, $n) {
  $c.g.Dispose()
  $codec = [Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/tiff'
  $ep = New-Object Drawing.Imaging.EncoderParameters 1
  $ep.Param[0] = New-Object Drawing.Imaging.EncoderParameter ([Drawing.Imaging.Encoder]::Compression), ([long][Drawing.Imaging.EncoderValue]::CompressionLZW)
  $c.b.Save("$out\Fatima_Figure$n.tiff", $codec, $ep)
  $c.b.Save("$out\Fatima_Figure$n.png", [Drawing.Imaging.ImageFormat]::Png)
  $c.b.Dispose()
}
function Font($s, [switch]$bold) { New-Object Drawing.Font 'Arial', ([single]$s), $(if ($bold) { [Drawing.FontStyle]::Bold } else { [Drawing.FontStyle]::Regular }), ([Drawing.GraphicsUnit]::Point) }
function Text($g, $t, $x, $y, $s = 8, $h = 'Center', [switch]$bold) {
  $f = if ($bold) { Font $s -bold } else { Font $s }
  $sf = New-Object Drawing.StringFormat; $sf.Alignment = $h; $sf.LineAlignment = 'Center'
  $g.DrawString($t, $f, [Drawing.Brushes]::Black, (New-Object Drawing.PointF ([single]$x), ([single]$y)), $sf)
}
function VText($g, $t, $x, $y) {
  $st = $g.Save(); $g.TranslateTransform([single]$x, [single]$y); $g.RotateTransform(-90); Text $g $t 0 0 8; $g.Restore($st)
}
function Col($hex) { [Drawing.ColorTranslator]::FromHtml($hex) }
function Pen($hex, $w = 0.8) { New-Object Drawing.Pen (Col $hex), ([single]$w) }
function Line($g, $p, $x1, $y1, $x2, $y2) { $g.DrawLine($p, [single]$x1, [single]$y1, [single]$x2, [single]$y2) }

# ---------------- Figure 1: workflow ----------------
$c = New-Canvas 468 300; $g = $c.g
function Box($g, $x, $y, $w, $h, $title, $body, $fill) {
  $br = New-Object Drawing.SolidBrush (Col $fill)
  $g.FillRectangle($br, [single]$x, [single]$y, [single]$w, [single]$h)
  $g.DrawRectangle((Pen '#333333' 0.8), [single]$x, [single]$y, [single]$w, [single]$h)
  Text $g $title ($x + $w / 2) ($y + 11) 8.5 -bold
  $i = 0; foreach ($line in $body) { Text $g $line ($x + $w / 2) ($y + 25 + 10.5 * $i) 7.5; $i++ }
}
function Arrow($g, $x1, $y1, $x2, $y2) {
  $p = Pen '#333333' 1.0
  $p.CustomEndCap = New-Object Drawing.Drawing2D.AdjustableArrowCap 4, 4
  Line $g $p $x1 $y1 $x2 $y2
}
Box $g 4 6 140 76 'Seven datasets' @('Kaggle Cardio, BRFSS 2015,', 'BRFSS 2020, Framingham,', 'UCI Cleveland, Hungarian,', 'VA Long Beach') '#E8F0FA'
Box $g 164 6 140 76 'Outer cross-validation' @('Stratified 5-fold', '(repeated twice if', 'n <= 5,000)') '#E8F0FA'
Box $g 324 6 140 76 'Training fold only' @('Column removal, imputation,', 'scaling, one-hot encoding,', 'random-search tuning,', 'threshold selection') '#FDF0DC'
Arrow $g 144 44 164 44
Arrow $g 304 44 324 44
Box $g 324 108 140 76 'Models' @('LR, decision tree, random', 'forest, MLP, XGBoost,', 'CatBoost, CNN, ensemble,', 'clinical LR baseline') '#E9F5E9'
Arrow $g 394 82 394 108
Box $g 164 108 140 76 'Held-out test fold' @('ROC-AUC, PR-AUC,', 'balanced accuracy,', 'calibration, decision curves,', 'SHAP stability, subgroups') '#E9F5E9'
Arrow $g 324 146 304 146
Box $g 4 108 140 76 'Statistical comparison' @('Friedman and Nemenyi,', 'Nadeau-Bengio corrected', 't-test with Holm adjustment') '#E9F5E9'
Arrow $g 164 146 144 146
Box $g 4 214 225 80 'Leakage experiments' @('Clean protocol versus: preprocessing on all data,', 'tuning on test folds, oversampling before splitting,', 'and all three; equal search budget; 10 seeds') '#F8E4E4'
Box $g 239 214 225 80 'Computing experiments' @('Parallel cross-validation (1-16 processes):', 'time, speed-up, efficiency, memory;', 'CPU versus GPU training;', 'cross-site validation and sensitivity analyses') '#EFE8F7'
Arrow $g 74 184 74 214
Arrow $g 394 184 394 214
Save-Canvas $c 1

# ---------------- line / bar helpers ----------------
function Legend($g, $items, $x, $y) {
  $i = 0
  foreach ($it in $items) {
    $yy = $y + 11 * $i
    $p = Pen $it.c 1.6; if ($it.dash) { $p.DashStyle = 'Dash' }
    Line $g $p $x $yy ($x + 16) $yy
    Text $g $it.n ($x + 20) $yy 7.5 'Near'
    $i++
  }
}
function Marker($g, $shape, $hex, $x, $y) {
  $b = New-Object Drawing.SolidBrush (Col $hex)
  if ($shape -eq 'o') { $g.FillEllipse($b, [single]($x - 2.6), [single]($y - 2.6), [single]5.2, [single]5.2) }
  elseif ($shape -eq 's') { $g.FillRectangle($b, [single]($x - 2.4), [single]($y - 2.4), [single]4.8, [single]4.8) }
  else {
    $pts = [Drawing.PointF[]]@((New-Object Drawing.PointF ([single]$x), ([single]($y - 3.2))), (New-Object Drawing.PointF ([single]($x + 3)), ([single]($y + 2.4))), (New-Object Drawing.PointF ([single]($x - 3)), ([single]($y + 2.4))))
    $g.FillPolygon($b, $pts)
  }
}
$models = @(
  @{ n = 'Random Forest'; c = '#0072B2'; m = 'o' },
  @{ n = 'XGBoost'; c = '#D55E00'; m = 's' },
  @{ n = 'CatBoost'; c = '#009E73'; m = 't' })
$par = Import-Csv "$in\parallel_summary.csv"
function Row($model, $w, $t) { $par | Where-Object { $_.model -eq $model -and [int]$_.workers -eq $w -and [int]$_.threads_per_worker -eq $t } }

function Axes($g, $x0, $y0, $w, $h, $ymax, $ystep, $xlabels, $xs, $xtitle, $ytitle, $title) {
  $k = 0
  while ($k * $ystep -le $ymax + 1e-9) {
    $v = $k * $ystep; $y = $y0 + $h - $h * $v / $ymax
    Line $g (Pen '#DDDDDD' 0.5) $x0 $y ($x0 + $w) $y
    Text $g ([string]$v) ($x0 - 3) $y 7.5 'Far'
    $k++
  }
  Line $g (Pen '#000000' 0.8) $x0 $y0 $x0 ($y0 + $h)
  Line $g (Pen '#000000' 0.8) $x0 ($y0 + $h) ($x0 + $w) ($y0 + $h)
  for ($i = 0; $i -lt $xs.Count; $i++) {
    Line $g (Pen '#000000' 0.8) $xs[$i] ($y0 + $h) $xs[$i] ($y0 + $h + 3)
    Text $g $xlabels[$i] $xs[$i] ($y0 + $h + 9) 7.5
  }
  Text $g $xtitle ($x0 + $w / 2) ($y0 + $h + 22) 8
  VText $g $ytitle ($x0 - 28) ($y0 + $h / 2)
  Text $g $title ($x0 + $w / 2) ($y0 - 10) 8.5 -bold
}
function Series($g, $pts, $hex, $shape) {
  $p = Pen $hex 1.4
  for ($i = 1; $i -lt $pts.Count; $i++) { Line $g $p $pts[$i - 1][0] $pts[$i - 1][1] $pts[$i][0] $pts[$i][1] }
  foreach ($q in $pts) { Marker $g $shape $hex $q[0] $q[1] }
}

# ---------------- Figure 6: speed-up ----------------
$c = New-Canvas 468 228; $g = $c.g
$ws = 1, 2, 4, 8, 16
$y0 = 24; $h = 160; $ymax = 16
$xa = 40; $w = 180
$xsA = @(0..4 | ForEach-Object { $xa + 10 + $_ * ($w - 20) / 4 })
Axes $g $xa $y0 $w $h $ymax 4 @('1', '2', '4', '8', '16') $xsA 'Worker processes (1 thread each)' 'Speed-up over sequential' '(a) Process-level parallelism'
$ideal = Pen '#777777' 1.0; $ideal.DashStyle = 'Dash'
for ($i = 1; $i -lt 5; $i++) { Line $g $ideal $xsA[$i - 1] ($y0 + $h - $h * $ws[$i - 1] / $ymax) $xsA[$i] ($y0 + $h - $h * $ws[$i] / $ymax) }
foreach ($m in $models) {
  $pts = @(); for ($i = 0; $i -lt 5; $i++) { $r = Row $m.n $ws[$i] 1; $pts += , @($xsA[$i], ($y0 + $h - $h * [double]$r.speedup_vs_sequential / $ymax)) }
  Series $g $pts $m.c $m.m
}
Legend $g @(@{ n = 'Ideal'; c = '#777777'; dash = $true }, $models[0], $models[1], $models[2]) ($xa + 8) ($y0 + 10)
$xb = 276
$xsB = @(0..4 | ForEach-Object { $xb + 14 + $_ * ($w - 28) / 4 })
Axes $g $xb $y0 $w $h $ymax 4 @('1x16', '2x8', '4x4', '8x2', '16x1') $xsB 'Processes x threads (16 cores)' 'Speed-up over sequential' '(b) Splitting 16 cores'
foreach ($m in $models) {
  $pts = @(); $i = 0
  foreach ($pair in @(@(1, 16), @(2, 8), @(4, 4), @(8, 2), @(16, 1))) { $r = Row $m.n $pair[0] $pair[1]; $pts += , @($xsB[$i], ($y0 + $h - $h * [double]$r.speedup_vs_sequential / $ymax)); $i++ }
  Series $g $pts $m.c $m.m
}
Save-Canvas $c 6

# ---------------- Figure 7: memory and CPU/GPU ----------------
$c = New-Canvas 468 228; $g = $c.g
Axes $g $xa $y0 $w $h 3.5 0.5 @('1', '2', '4', '8', '16') $xsA 'Worker processes (1 thread each)' 'Peak memory (GB)' '(a) Peak memory'
foreach ($m in $models) {
  $pts = @(); for ($i = 0; $i -lt 5; $i++) { $r = Row $m.n $ws[$i] 1; $pts += , @($xsA[$i], ($y0 + $h - $h * ([double]$r.peak_ram_mb_mean / 1024) / 3.5)) }
  Series $g $pts $m.c $m.m
}
Legend $g $models ($xa + 8) ($y0 + 10)
$gpu = Import-Csv "$in\cpu_gpu_summary.csv"
# log axis from 0.1 to 100 s
function LY($v) { $y0 + $h - $h * ([math]::Log10($v) + 1) / 3 }
foreach ($v in 0.1, 1, 10, 100) {
  $y = LY $v; Line $g (Pen '#DDDDDD' 0.5) $xb $y ($xb + $w) $y
  Text $g ([string]$v) ($xb - 3) $y 7.5 'Far'
}
Line $g (Pen '#000000' 0.8) $xb $y0 $xb ($y0 + $h)
Line $g (Pen '#000000' 0.8) $xb ($y0 + $h) ($xb + $w) ($y0 + $h)
$i = 0
foreach ($mn in 'XGBoost', 'CatBoost', 'CNN') {
  $cx = $xb + 34 + 56 * $i
  $k = 0
  foreach ($dev in 'CPU', 'GPU') {
    $r = $gpu | Where-Object { $_.model -eq $mn -and $_.device -eq $dev }
    $v = [double]$r.fit_mean_s; $top = LY $v; $bx = $cx - 18 + 19 * $k
    $br = New-Object Drawing.SolidBrush (Col $(if ($dev -eq 'CPU') { '#888888' } else { '#0072B2' }))
    $g.FillRectangle($br, [single]$bx, [single]$top, [single]17, [single]($y0 + $h - $top))
    Text $g $(if ($v -lt 1) { '{0:N2}' -f $v } else { '{0:N1}' -f $v }) ($bx + 8.5) ($top - 6) 7
    $k++
  }
  Text $g $mn $cx ($y0 + $h + 9) 7.5
  $i++
}
Text $g 'Model' ($xb + $w / 2) ($y0 + $h + 22) 8
VText $g 'Fit time (s, log scale)' ($xb - 28) ($y0 + $h / 2)
Text $g '(b) CPU versus GPU' ($xb + $w / 2) ($y0 - 10) 8.5 -bold
$g.FillRectangle((New-Object Drawing.SolidBrush (Col '#888888')), [single]($xb + 10), [single]($y0 + 6), [single]8, [single]8); Text $g 'CPU' ($xb + 21) ($y0 + 10) 7.5 'Near'
$g.FillRectangle((New-Object Drawing.SolidBrush (Col '#0072B2')), [single]($xb + 10), [single]($y0 + 18), [single]8, [single]8); Text $g 'GPU' ($xb + 21) ($y0 + 22) 7.5 'Near'
Save-Canvas $c 7

# figures 2-5 come from the Run:ai run (critical difference, calibration/DCA, SHAP x2)
foreach ($i in 1..4) { Copy-Item "$in\figures_600dpi\Fatima_Figure$i.tiff" "$out\Fatima_Figure$($i+1).tiff" }
foreach ($i in 2..5) {
  $img = [Drawing.Image]::FromFile("$out\Fatima_Figure$i.tiff")
  $img.Save("$out\Fatima_Figure$i.png", [Drawing.Imaging.ImageFormat]::Png); $img.Dispose()
}
Get-ChildItem $out | ForEach-Object { "{0}  {1:N0} KB" -f $_.Name, ($_.Length / 1KB) }
