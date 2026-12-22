# Draws Figures 1 to 6 of the manuscript (1151 dpi TIFF and PNG) from the saved results. Keep next to clinical_metrics.ps1.
# Usage: make_paper_figures.ps1 -Run ccpe_run -Dest figures
# Figures 1, 2, 3, 5 and 6 need only the result tables; Figure 4 needs the saved predictions of a full run.
param([string]$Run = 'ccpe_run', [string]$Dest = 'figures')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Run = (Resolve-Path $Run).Path
New-Item -ItemType Directory -Force $Dest | Out-Null
$out = (Resolve-Path $Dest).Path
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

function Marker($g, $shape, $hex, $x, $y) {
  $b = New-Object Drawing.SolidBrush (Col $hex)
  if ($shape -eq 'o') { $g.FillEllipse($b, [single]($x - 2.6), [single]($y - 2.6), [single]5.2, [single]5.2) }
  elseif ($shape -eq 's') { $g.FillRectangle($b, [single]($x - 2.4), [single]($y - 2.4), [single]4.8, [single]4.8) }
  else {
    $pts = [Drawing.PointF[]]@((New-Object Drawing.PointF ([single]$x), ([single]($y - 3.2))), (New-Object Drawing.PointF ([single]($x + 3)), ([single]($y + 2.4))), (New-Object Drawing.PointF ([single]($x - 3)), ([single]($y + 2.4))))
    $g.FillPolygon($b, $pts)
  }
}
$cm = [IO.File]::ReadAllText("$here\clinical_metrics.ps1")
$i = $cm.IndexOf('Add-Type -AssemblyName System.IO'); $j = $cm.IndexOf('$names =')
Invoke-Expression $cm.Substring($i, $j - $i)
# ---------------- Figure 1: study design ----------------
$c = New-Canvas 468 392; $g = $c.g
function Box($x, $y, $w, $h, $title, $body, $fill) {
  $g.FillRectangle((New-Object Drawing.SolidBrush (Col $fill)), [single]$x, [single]$y, [single]$w, [single]$h)
  $g.DrawRectangle((Pen '#333333' 0.8), [single]$x, [single]$y, [single]$w, [single]$h)
  Text $g $title ($x + $w / 2) ($y + 12) 9 -bold
  $k = 0; foreach ($line in $body) { Text $g $line ($x + $w / 2) ($y + 28 + 11.5 * $k) 8; $k++ }
}
function Arrow($x1, $y1, $x2, $y2) { $p = Pen '#333333' 1.1; $p.CustomEndCap = New-Object Drawing.Drawing2D.AdjustableArrowCap 4, 4; Line $g $p $x1 $y1 $x2 $y2 }
function Fold($x, $y, $w, $h, $label) { $p = Pen '#1F4E79' 1.2; $p.DashPattern = [single[]](4, 3); $g.DrawRectangle($p, [single]$x, [single]$y, [single]$w, [single]$h); Text $g $label ($x + $w / 2) ($y + 10) 9 -bold }
Box 4 4 222 70 'Seven public datasets' @('Kaggle Cardio, BRFSS 2015 and 2020,', 'Framingham, UCI Cleveland,', 'Hungarian and VA Long Beach') '#E8F0FA'
Box 242 4 222 70 'Outer cross-validation' @('Stratified 5-fold (repeated twice', 'if n <= 5,000); one fold held out', 'for testing each time') '#E8F0FA'
Arrow 226 39 242 39
Fold 2 86 464 122 'OUTER TRAINING FOLD: all fitting and selection happen here'
Box 8 104 140 96 'Preprocessing' @('Column removal,', 'imputation, scaling and', 'one-hot encoding', 'learned on training', 'records only') '#FDF0DC'
Box 164 104 140 96 'Inner 3-fold CV' @('Preprocessing refitted', 'on each inner split;', 'random-search tuning', 'and decision-threshold', 'selection') '#FDF0DC'
Box 320 104 140 96 'Final models' @('LR, decision tree,', 'random forest, MLP,', 'XGBoost, CatBoost,', 'CNN, ensemble,', 'clinical LR baseline') '#FDF0DC'
Arrow 148 152 164 152
Arrow 304 152 320 152
Arrow 234 74 234 86
Arrow 234 208 234 224
Fold 2 224 464 80 'OUTER TEST FOLD: evaluation only'
Box 64 242 340 56 'Apply training-fold preprocessing, models and thresholds' @('Discrimination, calibration, decision curves,', 'subgroups, SHAP and statistical comparison') '#E9F5E9'
Box 4 316 222 68 'Leakage experiments' @('Protocol deliberately broken;', 'equal search budget; 10 seeds') '#F8E4E4'
Box 242 316 222 68 'Computing experiments' @('Parallel cross-validation,', 'CPU versus GPU training') '#EFE8F7'
Save-Canvas $c 1

# ---------------- Figure 2: critical difference ----------------
$avg = @(Import-Csv "$Run\results_v2\auc_average_ranks.csv" | ForEach-Object { $p = @($_.PSObject.Properties); [pscustomobject]@{ n = $p[0].Value; v = [double]$p[1].Value } } | Sort-Object v)
$cd = [double](Get-Content "$Run\results_v2\auc_friedman_nemenyi.json" -Raw | ConvertFrom-Json).nemenyi_CD_0_05
$k = $avg.Count
$c = New-Canvas 468 235; $g = $c.g
function X($r) { 120 + ($r - 1) * 228 / ($k - 1) }
Text $g 'Average rank (lower is better)' 234 10 10
$cdx = (X (1 + $cd)) - (X 1); Line $g (Pen '#000000' 1.6) 120 28 (120 + $cdx) 28
Line $g (Pen '#000000' 1.0) 120 24 120 32; Line $g (Pen '#000000' 1.0) (120 + $cdx) 24 (120 + $cdx) 32
Text $g ("CD = {0:N2}" -f $cd) (120 + $cdx / 2) 20 9
$ay = 56; Line $g (Pen '#000000' 1.0) (X 1) $ay (X $k) $ay
for ($t = 1; $t -le $k; $t++) { Line $g (Pen '#000000' 1.0) (X $t) $ay (X $t) ($ay - 5); Text $g "$t" (X $t) ($ay - 12) 9 }
$groups = @()
for ($i = 0; $i -lt $k; $i++) { $j = $i; while ($j + 1 -lt $k -and $avg[$j + 1].v - $avg[$i].v -le $cd) { $j++ }; if ($j -gt $i -and -not ($groups | Where-Object { $_[0] -le $i -and $j -le $_[1] })) { $groups += , @($i, $j) } }
$q = 0; foreach ($gr in $groups) { $yy = $ay + 9 + 8 * $q; Line $g (Pen '#000000' 3.0) ((X $avg[$gr[0]].v) - 3) $yy ((X $avg[$gr[1]].v) + 3) $yy; $q++ }
$half = [math]::Ceiling($k / 2); $top = $ay + 18 + 8 * $groups.Count
for ($r = 0; $r -lt $k; $r++) {
  $left = $r -lt $half; $row = if ($left) { $r } else { $k - 1 - $r }
  $yy = $top + 24 * $row; $xv = X $avg[$r].v; $xe = if ($left) { 112 } else { 356 }
  Line $g (Pen '#333333' 0.8) $xv $ay $xv $yy; Line $g (Pen '#333333' 0.8) $xv $yy $xe $yy
  $label = "{0} ({1:N2})" -f $avg[$r].n, $avg[$r].v
  if ($left) { Text $g $label ($xe - 3) $yy 9 'Far' } else { Text $g $label ($xe + 3) $yy 9 'Near' }
}
Save-Canvas $c 2

# ---------------- Figure 3: leak-free and leaky ROC-AUC ----------------
$sum = Import-Csv "$Run\leakage_matched_summary.csv"
$infold = @{}
if (Test-Path "$Run\leakage_infold_oversampling.csv") {
  foreach ($gr in (Import-Csv "$Run\leakage_infold_oversampling.csv" | Group-Object dataset, model)) {
    $infold["$($gr.Group[0].dataset)|$($gr.Group[0].model)"] = ($gr.Group | ForEach-Object { [double]$_.auc } | Measure-Object -Average).Average }
}
$sets = @(@('Kaggle Cardio', 'Kaggle Cardio'), @('BRFSS 2015', 'BRFSS 2015'), @('BRFSS 2020', 'BRFSS 2020'), @('Framingham', 'Framingham'), @('UCI Cleveland', 'Cleveland'), @('UCI Hungarian', 'Hungarian'), @('UCI VA Long Beach', 'VA Long Beach'))
$series = @(@('clean', 'Leak-free', '#0072B2', 'o'), @('leak_oversample_before_split', 'Oversampling before splitting', '#009E73', 's'), @('leak_all_combined', 'All three leakage sources', '#D55E00', 't'))
$c = New-Canvas 468 232; $g = $c.g
$px = @(84, 214, 344); $pw = 114; $lo = 0.6; $hi = 1.0
$titles = 'Logistic regression', 'Random forest', 'XGBoost'; $mods = 'Logistic Regression', 'Random Forest', 'XGBoost'
for ($k = 0; $k -lt 3; $k++) {
  $x0 = $px[$k]
  Text $g $titles[$k] ($x0 + $pw / 2) 10 9.5 -bold
  foreach ($v in 0.6, 0.7, 0.8, 0.9, 1.0) { $xx = $x0 + $pw * ($v - $lo) / ($hi - $lo); Line $g (Pen '#DDDDDD' 0.5) $xx 20 $xx 169; Text $g ("{0:0.0}" -f $v) $xx 177 8.5 }
  $g.DrawRectangle((Pen '#000000' 0.8), [single]$x0, [single]20, [single]$pw, [single]149)
  for ($i = 0; $i -lt $sets.Count; $i++) {
    $yy = 31 + 21 * $i
    $val = @{}
    foreach ($se in $series) { $val[$se[0]] = [double]($sum | Where-Object { $_.dataset -eq $sets[$i][0] -and $_.model -eq $mods[$k] -and $_.protocol -eq $se[0] }).auc_mean }
    $a = $x0 + $pw * ($val['clean'] - $lo) / ($hi - $lo); $b = $x0 + $pw * ($val['leak_all_combined'] - $lo) / ($hi - $lo)
    Line $g (Pen '#999999' 1.0) $a $yy $b $yy
    foreach ($se in $series) { Marker $g $se[3] $se[2] ($x0 + $pw * ($val[$se[0]] - $lo) / ($hi - $lo)) ($yy + $(if ($se[0] -eq 'leak_oversample_before_split') { -4 } else { 0 })) }
    if ($infold.Count) { $xx = $x0 + $pw * ($infold["$($sets[$i][0])|$($mods[$k])"] - $lo) / ($hi - $lo); Line $g (Pen '#000000' 1.2) $xx ($yy - 5) $xx ($yy + 5) }
  }
}
for ($i = 0; $i -lt $sets.Count; $i++) { Text $g $sets[$i][1] 80 (31 + 21 * $i) 8.5 'Far' }
Text $g 'ROC-AUC (mean over 10 seeds)' 271 191 9
$lx = 40
foreach ($se in $series) { Marker $g $se[3] $se[2] $lx 208; Text $g $se[1] ($lx + 7) 208 9 'Near'; $lx += $(if ($se[0] -eq 'clean') { 85 } else { 170 }) }
if ($infold.Count) { Line $g (Pen '#000000' 1.2) 40 217 40 227; Text $g 'Oversampling inside training folds only (control)' 47 222 9 'Near' }
Save-Canvas $c 3
# ---------------- Figure 4: calibration and decision curves (Framingham) ----------------
Add-Type -TypeDefinition @'
using System; using System.IO;
public static class Find {
  public static double[] ByAuc(string path, int[] y, double want) {
    var b = File.ReadAllBytes(path); int n = y.Length;
    for (int i = 0; i + 5 + (long)n * 8 <= b.Length; i++) {
      if (b[i] != (byte)'B' || BitConverter.ToInt32(b, i + 1) != n * 8) continue;
      var p = new double[n]; bool ok = true;
      for (int k = 0; k < n && ok; k++) { p[k] = BitConverter.ToDouble(b, i + 5 + k * 8); ok = p[k] >= 0 && p[k] <= 1; }
      if (!ok) continue;
      var key = (double[])p.Clone(); var ix = new int[n]; for (int t = 0; t < n; t++) ix[t] = t; Array.Sort(key, ix);
      double sum = 0; int pos = 0;
      for (int s = 0; s < n;) { int e = s; while (e < n && key[e] == key[s]) e++; double r = (s + 1 + e) / 2.0; for (int t = s; t < e; t++) if (y[ix[t]] == 1) { sum += r; pos++; } s = e; }
      if (Math.Abs((sum - pos * (pos + 1) / 2.0) / ((double)pos * (n - pos)) - want) < 1e-9) return p;
    }
    throw new Exception("predictions not found");
  }
}
'@
$z = [Clin]::Npz("$Run\results_v2\foldpred_Framingham.npz")
$folds = @($z.Keys | Where-Object { $_.StartsWith('idx|') } | ForEach-Object { $_.Split('|')[1] })
$n = 0; foreach ($f in $folds) { foreach ($v in $z["idx|$f"]) { if ($v + 1 -gt $n) { $n = [int]$v + 1 } } }
$y = [Clin]::Outcome("$Run\results_v2\ckpt_Framingham.pkl", $n)
function Oof($m) { $p = New-Object double[] $n; $cnt = New-Object int[] $n
  foreach ($f in $folds) { $te = $z["idx|$f"]; $pp = $z["p|$f|$m"]; for ($t = 0; $t -lt $te.Length; $t++) { $p[[int]$te[$t]] += $pp[$t]; $cnt[[int]$te[$t]]++ } }
  for ($t = 0; $t -lt $n; $t++) { $p[$t] /= $cnt[$t] }; , $p }
$ref = Import-Csv "$Run\results_v2\calibration_metrics.csv" | Where-Object dataset -eq 'Framingham'
$styles = [ordered]@{
  'Logistic Regression' = @{ c = '#0072B2'; dash = $null; m = 'o' }
  'XGBoost' = @{ c = '#D55E00'; dash = @(4, 2); m = 's' }
  'Hybrid Ensemble' = @{ c = '#009E73'; dash = @(1, 1.5); m = 't' }
  'Clinical LR' = @{ c = '#CC79A7'; dash = @(6, 2, 1, 2); m = 'o' }
  "D'Agostino 2008 (HDL imputed)" = @{ c = '#E69F00'; dash = @(9, 3); m = 's' }
  'Random Forest' = @{ c = '#000000'; dash = @(2, 3); m = 't' } }
$pred = @{}
foreach ($m in $styles.Keys) {
  if ($m -like "D'Ago*") { $want = [double]($ref | Where-Object model -eq $m).oof_auc; $pred[$m] = [Find]::ByAuc("$Run\results_v2\ckpt_Framingham.pkl", $y, $want) }
  else { $pred[$m] = Oof $m
    $want = ($ref | Where-Object model -eq $m).oof_auc
    if ($want -and [math]::Abs([Clin]::Auc($y, $pred[$m]) - [double]$want) -gt 1e-6) { throw "$m does not reproduce the saved AUC" } }
}
function StylePen($st, $w) { $p = Pen $st.c $w; if ($st.dash) { $p.DashPattern = [single[]]$st.dash }; $p }
$c = New-Canvas 468 352; $g = $c.g
$x0 = 36; $y0 = 22; $w = 186; $h = 200
function Frame($x0, $title, $xlab, $ylab, $xt, $yt, $xmin, $xmax, $ymin, $ymax) {
  foreach ($v in $yt) { $yy = $y0 + $h - $h * ($v - $ymin) / ($ymax - $ymin); Line $g (Pen '#DDDDDD' 0.5) $x0 $yy ($x0 + $w) $yy; Text $g ("{0:0.##}" -f $v) ($x0 - 3) $yy 8.5 'Far' }
  foreach ($v in $xt) { $xx = $x0 + $w * ($v - $xmin) / ($xmax - $xmin); Line $g (Pen '#000000' 0.8) $xx ($y0 + $h) $xx ($y0 + $h + 3); Text $g ("{0:0.##}" -f $v) $xx ($y0 + $h + 10) 8.5 }
  $g.DrawRectangle((Pen '#000000' 0.8), [single]$x0, [single]$y0, [single]$w, [single]$h)
  Text $g $title ($x0 + $w / 2) ($y0 - 11) 9.5 -bold; Text $g $xlab ($x0 + $w / 2) ($y0 + $h + 24) 9
  $st = $g.Save(); $g.TranslateTransform([single]($x0 - 27), [single]($y0 + $h / 2)); $g.RotateTransform(-90); Text $g $ylab 0 0 9; $g.Restore($st)
}
# (a) deciles of predicted risk
$bins = @{}; $hi = 0.0
foreach ($m in 'Logistic Regression', 'XGBoost', 'Hybrid Ensemble', 'Clinical LR', "D'Agostino 2008 (HDL imputed)") {
  $p = $pred[$m]; $srt = [double[]]$p.Clone(); [Array]::Sort($srt)
  $edges = 1..9 | ForEach-Object { $pos = $_ / 10.0 * ($n - 1); $l = [math]::Floor($pos); $srt[$l] + ($pos - $l) * ($srt[[math]::Min($l + 1, $n - 1)] - $srt[$l]) }
  $sp = New-Object double[] 10; $sy = New-Object double[] 10; $nn = New-Object int[] 10
  for ($t = 0; $t -lt $n; $t++) { $q = 0; while ($q -lt 9 -and $p[$t] -gt $edges[$q]) { $q++ }; $sp[$q] += $p[$t]; $sy[$q] += $y[$t]; $nn[$q]++ }
  $bins[$m] = @(0..9 | Where-Object { $nn[$_] } | ForEach-Object { , @(($sp[$_] / $nn[$_]), ($sy[$_] / $nn[$_])) })
  foreach ($pt in $bins[$m]) { $hi = [math]::Max($hi, [math]::Max($pt[0], $pt[1])) }
}
$lim = [math]::Ceiling($hi * 10) / 10
$ticks = @(0..([int]($lim * 10)) | ForEach-Object { $_ / 10 })
Frame $x0 '(a) Calibration' 'Mean predicted risk' 'Observed proportion' $ticks $ticks 0 $lim 0 $lim
$pp = Pen '#555555' 0.8; $pp.DashPattern = [single[]](3, 3); Line $g $pp $x0 ($y0 + $h) ($x0 + $w) $y0
foreach ($m in $bins.Keys) { $st = $styles[$m]; $pts = @($bins[$m] | ForEach-Object { , @(($x0 + $w * $_[0] / $lim), ($y0 + $h - $h * $_[1] / $lim)) })
  $pen = StylePen $st 1.3; for ($t = 1; $t -lt $pts.Count; $t++) { Line $g $pen $pts[$t - 1][0] $pts[$t - 1][1] $pts[$t][0] $pts[$t][1] }
  foreach ($q in $pts) { Marker $g $st.m $st.c $q[0] $q[1] } }
# (b) decision curves
$x1 = 272; $prev = ($y | Measure-Object -Average).Average; $top = [math]::Ceiling($prev * 1.1 * 20) / 20; $low = -0.025
Frame $x1 '(b) Decision curves' 'Threshold probability' 'Net benefit' @(0.05, 0.1, 0.15, 0.2, 0.25, 0.3) @(0, 0.05, 0.1, 0.15) 0 0.3 $low $top
$th = 0..59 | ForEach-Object { 0.01 + $_ * (0.3 - 0.01) / 59 }
function DX($t) { $x1 + $w * $t / 0.3 }
function DY($v) { $y0 + $h - $h * ([math]::Max($v, $low) - $low) / ($top - $low) }
$prevPt = $null; foreach ($t in $th) { $v = $prev - (1 - $prev) * $t / (1 - $t); if ($prevPt -and $v -ge $low) { Line $g (Pen '#999999' 1.3) $prevPt[0] $prevPt[1] (DX $t) (DY $v) }; $prevPt = @((DX $t), (DY $v)) }
Line $g (Pen '#000000' 0.9) $x1 (DY 0) ($x1 + $w) (DY 0)
foreach ($m in $styles.Keys) { $st = $styles[$m]; $p = $pred[$m]; $pen = StylePen $st 1.2; $pts = @()
  foreach ($t in $th) { $tp = 0; $fp = 0; for ($u = 0; $u -lt $n; $u++) { if ($p[$u] -ge $t) { if ($y[$u] -eq 1) { $tp++ } else { $fp++ } } }
    $pts += , @((DX $t), (DY (($tp - $fp * $t / (1 - $t)) / $n))) }
  $arr = [Drawing.PointF[]]($pts | ForEach-Object { New-Object Drawing.PointF ([single]$_[0]), ([single]$_[1]) }); $g.DrawLines($pen, $arr) }
$items = @($styles.Keys) + 'Treat all', 'Treat none', 'Ideal calibration'
for ($t = 0; $t -lt $items.Count; $t++) {
  $col = [math]::Floor($t / 5); $lx = 50 + 215 * $col; $ly = 266 + 19 * ($t % 5); $m = $items[$t]
  if ($styles.Contains($m)) { Line $g (StylePen $styles[$m] 2.0) $lx $ly ($lx + 34) $ly; if ($m -ne 'Random Forest') { Marker $g $styles[$m].m $styles[$m].c ($lx + 17) $ly } }
  elseif ($m -eq 'Treat all') { Line $g (Pen '#999999' 2.0) $lx $ly ($lx + 34) $ly }
  elseif ($m -eq 'Treat none') { Line $g (Pen '#000000' 1.2) $lx $ly ($lx + 34) $ly }
  else { $pp2 = Pen '#555555' 1.2; $pp2.DashPattern = [single[]](3, 3); Line $g $pp2 $lx $ly ($lx + 34) $ly }
  Text $g ($m.Replace(' 2008 (HDL imputed)', ' score (approximate)')) ($lx + 40) $ly 11 'Near'
}
Save-Canvas $c 4

# ---------------- Figures 5 and 6: SHAP ----------------
$lab = @{ ap_hi = 'Systolic blood pressure'; ap_lo = 'Diastolic blood pressure'; age_years = 'Age'; map = 'Mean arterial pressure'; cholesterol_1 = 'Cholesterol normal'; cholesterol_2 = 'Cholesterol above normal'; cholesterol_3 = 'Cholesterol well above normal'; bmi = 'Body mass index'; active_0 = 'Physically inactive'; active_1 = 'Physically active'; weight = 'Body weight'; height = 'Height'; metabolic_risk = 'Metabolic risk score'; lifestyle_score = 'Lifestyle score'; pulse_pressure = 'Pulse pressure'; bp_ratio = 'Blood pressure ratio'; gluc_1 = 'Glucose normal'; gluc_2 = 'Glucose above normal'; gluc_3 = 'Glucose well above normal'; smoke_0 = 'Non-smoker'; smoke_1 = 'Smoker'; alco_0 = 'No alcohol intake'; alco_1 = 'Alcohol intake'; 'gender_1' = 'Sex category 1'; 'gender_2' = 'Sex category 2'
  age = 'Age'; sysBP = 'Systolic blood pressure'; diaBP = 'Diastolic blood pressure'; cigsPerDay = 'Cigarettes per day'; 'male_0.0' = 'Female sex'; 'male_1.0' = 'Male sex'; totChol = 'Total cholesterol'; glucose = 'Glucose'; heartRate = 'Heart rate'; 'prevalentHyp_0.0' = 'No prevalent hypertension'; 'prevalentHyp_1.0' = 'Prevalent hypertension'; 'education_1.0' = 'Education level 1'; 'education_2.0' = 'Education level 2'; 'education_3.0' = 'Education level 3'; 'education_4.0' = 'Education level 4'; 'currentSmoker_0.0' = 'Not a current smoker'; 'currentSmoker_1.0' = 'Current smoker'; 'BPMeds_0.0' = 'No blood pressure medication'; 'diabetes_0.0' = 'No diabetes'; 'diabetes_1.0' = 'Diabetes' }
foreach ($pair in @(@(5, 'Kaggle_Cardio'), @(6, 'Framingham'))) {
  $top12 = @(Import-Csv "$Run\results_v2\shap_importance_$($pair[1]).csv" | Select-Object -First 12)
  $missing = $top12 | Where-Object { -not $lab.ContainsKey($_.feature) } | ForEach-Object { $_.feature }
  if ($missing) { throw "no label for: $($missing -join ', ')" }
  $mx = ($top12 | ForEach-Object { [double]$_.mean_abs_shap + [double]$_.sd_across_folds } | Measure-Object -Maximum).Maximum
  $step = if ($mx -gt 0.4) { 0.1 } else { 0.05 }; $xmax = [math]::Ceiling($mx / $step) * $step
  $c = New-Canvas 468 300; $g = $c.g; $x0 = 150; $w = 300
  for ($v = 0.0; $v -le $xmax + 1e-9; $v += $step) { $xx = $x0 + $w * $v / $xmax; Line $g (Pen '#DDDDDD' 0.5) $xx 8 $xx 260; Text $g ("{0:0.##}" -f $v) $xx 269 9 }
  for ($t = 0; $t -lt $top12.Count; $t++) {
    $yy = 10 + 21 * $t; $v = [double]$top12[$t].mean_abs_shap; $sd = [double]$top12[$t].sd_across_folds
    $g.FillRectangle((New-Object Drawing.SolidBrush (Col '#0072B2')), [single]$x0, [single]$yy, [single]($w * $v / $xmax), [single]14)
    $lo = $x0 + $w * [math]::Max($v - $sd, 0) / $xmax; $up = $x0 + $w * ($v + $sd) / $xmax; $cy = $yy + 7
    Line $g (Pen '#000000' 0.9) $lo $cy $up $cy; Line $g (Pen '#000000' 0.9) $lo ($cy - 4) $lo ($cy + 4); Line $g (Pen '#000000' 0.9) $up ($cy - 4) $up ($cy + 4)
    Text $g $lab[$top12[$t].feature] ($x0 - 5) $cy 9.5 'Far'
  }
  Line $g (Pen '#000000' 0.9) $x0 6 $x0 260; Line $g (Pen '#000000' 0.9) $x0 260 ($x0 + $w) 260
  Text $g 'Mean absolute SHAP value (log-odds units)' ($x0 + $w / 2) 286 10
  Save-Canvas $c $pair[0]
}
(Get-ChildItem $out -Filter *.tiff).Name
