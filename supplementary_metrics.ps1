# Precision-recall AUC, negative predictive value, classification thresholds and fold assignments
# from the saved predictions of a full run (no retraining). Keep next to clinical_metrics.ps1.
# Usage: supplementary_metrics.ps1 -Run <ccpe_run folder> -Out <output folder>
param([string]$Run, [string]$Out)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$code = Get-Content "$here\clinical_metrics.ps1" -Raw
$def = [regex]::Match($code, "(?s)-TypeDefinition @'\r?\n(.*?)\r?\n'@").Groups[1].Value
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -TypeDefinition $def -ReferencedAssemblies System.IO.Compression, System.IO.Compression.FileSystem
Add-Type -TypeDefinition @'
using System;
public static class Extra {
  // average precision (as in scikit-learn) and negative predictive value, with record weights
  static double[] Stats(int[] y, double[] p, double[] dec, int[] order, int[] w) {
    double pos=0; for(int i=0;i<y.Length;i++) pos+=w[i]*y[i];
    double tp=0, fp=0, prevR=0, ap=0;
    for(int i=0;i<order.Length;){ int j=i; while(j<order.Length && p[order[j]]==p[order[i]]){ int k=order[j]; tp+=w[k]*y[k]; fp+=w[k]*(1-y[k]); j++; }
      if(tp+fp>0){ double r=tp/pos; ap+=(r-prevR)*tp/(tp+fp); prevR=r; } i=j; }
    double tn=0, fn=0; for(int i=0;i<y.Length;i++){ if(y[i]==0) tn+=w[i]*(1-dec[i]); else fn+=w[i]*(1-dec[i]); }
    return new[]{ ap, tn+fn>0 ? tn/(tn+fn) : double.NaN };
  }
  // estimate, lower, upper for average precision and then for negative predictive value
  public static double[] Evaluate(int[] y, double[] p, double[] dec, int reps) {
    int n=y.Length; var key=new double[n]; var order=new int[n]; for(int i=0;i<n;i++){ key[i]=-p[i]; order[i]=i; } Array.Sort(key,order);
    var one=new int[n]; for(int i=0;i<n;i++) one[i]=1;
    var est=Stats(y,p,dec,order,one); var a=new double[reps]; var b=new double[reps];
    for(int r=0;r<reps;r++){ var g=new Random(1000+r); var w=new int[n]; for(int i=0;i<n;i++) w[g.Next(n)]++; var s=Stats(y,p,dec,order,w); a[r]=s[0]; b[r]=s[1]; }
    Array.Sort(a); Array.Sort(b); int lo=(int)(0.025*(reps-1)), hi=(int)Math.Ceiling(0.975*(reps-1));
    return new[]{ est[0], a[lo], a[hi], est[1], b[lo], b[hi] };
  }
}
'@
New-Item -ItemType Directory -Force "$Out\fold_assignments" | Out-Null
$rows = foreach ($ds in 'Kaggle Cardio', 'BRFSS 2015', 'BRFSS 2020', 'Framingham', 'UCI Cleveland', 'UCI Hungarian', 'UCI VA Long Beach', 'UCI Statlog') {
  $safe = $ds.Replace(' ', '_')
  $z = [Clin]::Npz("$Run\results_v2\foldpred_$safe.npz")
  $folds = @($z.Keys | Where-Object { $_.StartsWith('idx|') } | ForEach-Object { [int]$_.Split('|')[1] } | Sort-Object)
  $n = 0; foreach ($f in $folds) { foreach ($i in $z["idx|$f"]) { if ($i + 1 -gt $n) { $n = [int]$i + 1 } } }
  # record = row number (from 0) of the dataset as returned by the loader in benchmark_v2.py
  $lines = New-Object System.Collections.Generic.List[string]; $lines.Add('fold,record')
  foreach ($f in $folds) { foreach ($i in $z["idx|$f"]) { $lines.Add("$f,$([int]$i)") } }
  [IO.File]::WriteAllLines((Join-Path (Resolve-Path "$Out\fold_assignments") "test_folds_$safe.csv"), $lines)
  if ($ds -eq 'UCI Statlog') { continue }
  $y = [Clin]::Outcome("$Run\results_v2\ckpt_$safe.pkl", $n)
  $prev = ($y | Measure-Object -Sum).Sum / $n
  foreach ($m in 'Logistic Regression', 'CatBoost', 'XGBoost', 'Hybrid Ensemble') {
    $p = New-Object double[] $n; $dec = New-Object double[] $n; $c = New-Object int[] $n; $thr = @()
    foreach ($f in $folds) {
      $te = $z["idx|$f"]; $pp = $z["p|$f|$m"]; $t = $z["thr|$f|$m"][0]; $thr += $t
      for ($j = 0; $j -lt $te.Length; $j++) { $i = [int]$te[$j]; $p[$i] += $pp[$j]; if ($pp[$j] -ge $t) { $dec[$i] += 1 }; $c[$i]++ }
    }
    for ($i = 0; $i -lt $n; $i++) { $p[$i] /= $c[$i]; $dec[$i] /= $c[$i] }
    $v = [Extra]::Evaluate($y, $p, $dec, 1000)
    $s = $thr | Measure-Object -Average -Minimum -Maximum
    [pscustomobject]@{ dataset = $ds; model = $m; prevalence = [math]::Round($prev, 4)
      pr_auc = [math]::Round($v[0], 4); pr_auc_low = [math]::Round($v[1], 4); pr_auc_high = [math]::Round($v[2], 4)
      npv = [math]::Round($v[3], 4); npv_low = [math]::Round($v[4], 4); npv_high = [math]::Round($v[5], 4)
      threshold_mean = [math]::Round($s.Average, 4); threshold_min = [math]::Round($s.Minimum, 4); threshold_max = [math]::Round($s.Maximum, 4) }
  }
  Write-Host "done $ds"
}
$rows | Export-Csv "$Out\prauc_npv_thresholds.csv" -NoTypeInformation

# Framingham: every model, including the two risk-factor comparators, on the same records
Add-Type -TypeDefinition @'
using System; using System.IO;
public static class Saved {
  // D'Agostino probabilities are stored only in the checkpoint: locate them by their saved AUC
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
$n = 0; foreach ($f in $folds) { foreach ($i in $z["idx|$f"]) { if ($i + 1 -gt $n) { $n = [int]$i + 1 } } }
$y = [Clin]::Outcome("$Run\results_v2\ckpt_Framingham.pkl", $n)
$ref = Import-Csv "$Run\results_v2\calibration_metrics.csv" | Where-Object dataset -eq 'Framingham'
$fram = foreach ($r in $ref) {
  $m = $r.model
  if ($m -like "D'Ago*") { $p = [Saved]::ByAuc("$Run\results_v2\ckpt_Framingham.pkl", $y, [double]$r.oof_auc) }
  else {
    $p = New-Object double[] $n; $c = New-Object int[] $n
    foreach ($f in $folds) { $te = $z["idx|$f"]; $pp = $z["p|$f|$m"]; for ($j = 0; $j -lt $te.Length; $j++) { $p[[int]$te[$j]] += $pp[$j]; $c[[int]$te[$j]]++ } }
    for ($i = 0; $i -lt $n; $i++) { $p[$i] /= $c[$i] }
  }
  $auc = [Clin]::Auc($y, $p)
  if ([math]::Abs($auc - [double]$r.oof_auc) -gt 1e-6) { throw "$m does not reproduce the saved AUC" }
  $none = New-Object double[] $n
  $v = [Clin]::Evaluate($y, $p, $none, 1000); $a = [Extra]::Evaluate($y, $p, $none, 1000)
  [pscustomobject]@{ model = $m; auc = [math]::Round($auc, 4); pr_auc = [math]::Round($a[0], 4)
    brier = [math]::Round($v[0], 4); brier_low = [math]::Round($v[1], 4); brier_high = [math]::Round($v[2], 4)
    citl = [math]::Round($v[3], 4); citl_low = [math]::Round($v[4], 4); citl_high = [math]::Round($v[5], 4)
    slope = [math]::Round($v[6], 4); slope_low = [math]::Round($v[7], 4); slope_high = [math]::Round($v[8], 4) }
}
$fram | Export-Csv "$Out\framingham_all_models.csv" -NoTypeInformation
