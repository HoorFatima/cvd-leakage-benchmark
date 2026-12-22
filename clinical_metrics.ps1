# Clinical metrics with bootstrap 95% confidence intervals from the saved out-of-fold predictions.
# Usage: clinical_metrics.ps1 -Run <ccpe_run folder> -Out <output folder>     (no retraining)
param([string]$Run, [string]$Out)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
Add-Type -TypeDefinition @'
using System; using System.IO; using System.IO.Compression; using System.Collections.Generic; using System.Threading.Tasks;
public static class Clin {
  // reads every array of a numpy .npz file as doubles
  public static Dictionary<string,double[]> Npz(string path) {
    var d = new Dictionary<string,double[]>();
    // own zip reader: numpy entry names contain '|', which .NET's ZipFile rejects on Windows
    var f = File.ReadAllBytes(path); int end = f.Length - 22; while (BitConverter.ToUInt32(f,end) != 0x06054b50) end--;
    int count = BitConverter.ToUInt16(f,end+10); int at = (int)BitConverter.ToUInt32(f,end+16);
    for (int q=0;q<count;q++) {
      int method = BitConverter.ToUInt16(f,at+10), csize = (int)BitConverter.ToUInt32(f,at+20);
      int nl = BitConverter.ToUInt16(f,at+28), xl = BitConverter.ToUInt16(f,at+30), cl = BitConverter.ToUInt16(f,at+32), lo = (int)BitConverter.ToUInt32(f,at+42);
      string name = System.Text.Encoding.UTF8.GetString(f,at+46,nl); at += 46+nl+xl+cl;
      int start = lo + 30 + BitConverter.ToUInt16(f,lo+26) + BitConverter.ToUInt16(f,lo+28);
      var m = new MemoryStream(); var src = new MemoryStream(f,start,csize);
      if (method==8) using (var s = new DeflateStream(src, CompressionMode.Decompress)) s.CopyTo(m); else src.CopyTo(m);
      var b = m.ToArray();
      int hl = b[6]==1 ? BitConverter.ToUInt16(b,8) : (int)BitConverter.ToUInt32(b,8);
      int off = (b[6]==1 ? 10 : 12) + hl;
      string h = System.Text.Encoding.ASCII.GetString(b, off-hl, hl);
      int size = h.Contains("8'") ? 8 : 4; bool isInt = h.Contains("<i");
      var a = new double[(b.Length-off)/size];
      for (int i=0;i<a.Length;i++) a[i] = isInt ? (size==8 ? BitConverter.ToInt64(b,off+i*8) : BitConverter.ToInt32(b,off+i*4))
                                               : (size==8 ? BitConverter.ToDouble(b,off+i*8) : BitConverter.ToSingle(b,off+i*4));
      d[name.Substring(0, name.Length-4)] = a;
    }
    return d;
  }
  // finds the 0/1 outcome vector inside a checkpoint without executing the pickle
  public static int[] Outcome(string path, int n) {
    var b = File.ReadAllBytes(path);
    foreach (int size in new[]{8,4}) for (int i=0;i+5+(long)n*size<=b.Length;i++) {
      if (b[i]!=(byte)'B' || BitConverter.ToInt32(b,i+1)!=n*size) continue;
      var y = new int[n]; bool ok = true; int s = 0;
      for (int k=0;k<n && ok;k++) { long v = size==8 ? BitConverter.ToInt64(b,i+5+k*8) : BitConverter.ToInt32(b,i+5+k*4); ok = v==0||v==1; y[k]=(int)v; s+=y[k]; }
      if (ok && s>0 && s<n) return y;
    }
    throw new Exception("outcome not found in " + path);
  }
  public static double Auc(int[] y, double[] p) {
    int n=y.Length; var k=(double[])p.Clone(); var ix=new int[n]; for(int i=0;i<n;i++) ix[i]=i; Array.Sort(k,ix);
    double sum=0; int pos=0; for(int i=0;i<n;){ int j=i; while(j<n && k[j]==k[i]) j++; double r=(i+1+j)/2.0; for(int t=i;t<j;t++) if(y[ix[t]]==1){sum+=r;pos++;} i=j; }
    return (sum - pos*(pos+1)/2.0)/((double)pos*(n-pos));
  }
  static double Sig(double x){ return 1.0/(1.0+Math.Exp(-x)); }
  // returns brier, calibration-in-the-large, calibration slope, sensitivity, specificity, precision
  static double[] Stats(int[] y, double[] p, double[] lp, double[] dec, int[] ix) {
    int n=ix.Length; double br=0, tp=0, pos=0, fp=0;
    foreach(int i in ix){ br+=(p[i]-y[i])*(p[i]-y[i]); if(y[i]==1){pos++; tp+=dec[i];} else fp+=dec[i]; }
    double a=0; for(int it=0;it<50;it++){ double g=0,h=0; foreach(int i in ix){ double q=Sig(lp[i]+a); g+=y[i]-q; h+=q*(1-q);} double st=g/Math.Max(h,1e-12); st=Math.Max(-1,Math.Min(1,st)); a+=st; if(Math.Abs(st)<1e-7) break; }
    double b0=0,b1=1; for(int it=0;it<50;it++){ double g0=0,g1=0,h00=0,h01=0,h11=0; foreach(int i in ix){ double q=Sig(b0+b1*lp[i]), r=y[i]-q, w=q*(1-q); g0+=r; g1+=r*lp[i]; h00+=w; h01+=w*lp[i]; h11+=w*lp[i]*lp[i]; }
      double det=h00*h11-h01*h01; if(det<1e-12) break; double s0=(h11*g0-h01*g1)/det, s1=(h00*g1-h01*g0)/det; s0=Math.Max(-2,Math.Min(2,s0)); s1=Math.Max(-1,Math.Min(1,s1)); b0+=s0; b1+=s1; if(Math.Abs(s0)+Math.Abs(s1)<1e-7) break; }
    return new[]{ br/n, a, b1, tp/pos, 1-fp/(n-pos), (tp+fp)>0 ? tp/(tp+fp) : double.NaN };
  }
  // 18 numbers: estimate, lower, upper for each of the six statistics
  public static double[] Evaluate(int[] y, double[] p, double[] dec, int reps) {
    int n=y.Length; var lp=new double[n]; for(int i=0;i<n;i++){ double c=Math.Min(1-1e-6,Math.Max(1e-6,p[i])); lp[i]=Math.Log(c/(1-c)); }
    var all=new int[n]; for(int i=0;i<n;i++) all[i]=i;
    var est=Stats(y,p,lp,dec,all); var boot=new double[reps][];
    Parallel.For(0,reps,new ParallelOptions{MaxDegreeOfParallelism=4}, r => { var g=new Random(1000+r); var ix=new int[n]; for(int i=0;i<n;i++) ix[i]=g.Next(n); boot[r]=Stats(y,p,lp,dec,ix); });
    var o=new double[18];
    for(int k=0;k<6;k++){ var v=new double[reps]; for(int r=0;r<reps;r++) v[r]=boot[r][k]; Array.Sort(v); o[3*k]=est[k]; o[3*k+1]=v[(int)(0.025*(reps-1))]; o[3*k+2]=v[(int)Math.Ceiling(0.975*(reps-1))]; }
    return o;
  }
}
'@ -ReferencedAssemblies System.IO.Compression, System.IO.Compression.FileSystem

$names = 'brier', 'citl', 'slope', 'sensitivity', 'specificity', 'precision'
$models = 'Logistic Regression', 'CatBoost', 'XGBoost', 'Hybrid Ensemble'
function New-Row($base, $v) {
  for ($k = 0; $k -lt 6; $k++) { $base[$names[$k]] = [math]::Round($v[3*$k], 4); $base["$($names[$k])_low"] = [math]::Round($v[3*$k+1], 4); $base["$($names[$k])_high"] = [math]::Round($v[3*$k+2], 4) }
  [pscustomobject]$base
}
$ref = Import-Csv "$Run\results_v2\calibration_metrics.csv"
$rows = foreach ($ds in 'Kaggle Cardio', 'BRFSS 2015', 'BRFSS 2020', 'Framingham', 'UCI Cleveland', 'UCI Hungarian', 'UCI VA Long Beach') {
  $safe = $ds.Replace(' ', '_')
  $z = [Clin]::Npz("$Run\results_v2\foldpred_$safe.npz")
  $folds = @($z.Keys | Where-Object { $_.StartsWith('idx@') -or $_.StartsWith('idx|') } | ForEach-Object { $_.Split('|')[1] })
  $n = 0; foreach ($f in $folds) { foreach ($i in $z["idx|$f"]) { if ($i + 1 -gt $n) { $n = [int]$i + 1 } } }
  $y = [Clin]::Outcome("$Run\results_v2\ckpt_$safe.pkl", $n)
  foreach ($m in $models) {
    $p = New-Object double[] $n; $dec = New-Object double[] $n; $c = New-Object int[] $n
    foreach ($f in $folds) {
      $te = $z["idx|$f"]; $pp = $z["p|$f|$m"]; $thr = $z["thr|$f|$m"][0]
      for ($j = 0; $j -lt $te.Length; $j++) { $i = [int]$te[$j]; $p[$i] += $pp[$j]; if ($pp[$j] -ge $thr) { $dec[$i] += 1 }; $c[$i]++ }
    }
    for ($i = 0; $i -lt $n; $i++) { $p[$i] /= $c[$i]; $dec[$i] /= $c[$i] }
    $auc = [Clin]::Auc($y, $p)
    $want = [double]($ref | Where-Object { $_.dataset -eq $ds -and $_.model -eq $m }).oof_auc
    if ([math]::Abs($auc - $want) -gt 1e-6) { throw "$ds $m : AUC $auc does not reproduce $want" }
    $events = ($y | Measure-Object -Sum).Sum
    New-Row ([ordered]@{ dataset = $ds; model = $m; n = $n; events = $events; auc = [math]::Round($auc, 4) }) ([Clin]::Evaluate($y, $p, $dec, 1000))
  }
  Write-Host "done $ds"
}
$rows | Export-Csv "$Out\clinical_metrics_ci.csv" -NoTypeInformation

$ext = foreach ($file in Get-ChildItem "$Run\results_revision\external_predictions_*.csv") {
  $pair = $file.BaseName.Replace('external_predictions_', '')
  $pred = Import-Csv $file.FullName
  $summary = Import-Csv "$Run\results_revision\external_$pair.csv"
  $y = [int[]]($pred | ForEach-Object { $_.y })
  foreach ($m in $models) {
    $s = $summary | Where-Object model -eq $m
    $p = [double[]]($pred | ForEach-Object { $_.$m })
    $thr = [double]$s.source_threshold
    $dec = [double[]]($p | ForEach-Object { if ($_ -ge $thr) { 1.0 } else { 0.0 } })
    $v = [Clin]::Evaluate($y, $p, $dec, 2000)
    if ([math]::Abs($v[0] - [double]$s.brier) -gt 1e-6 -or [math]::Abs($v[9] - [double]$s.sensitivity) -gt 1e-6) { throw "$pair $m does not reproduce the saved values" }
    New-Row ([ordered]@{ train_on = $s.train_on; test_on = $s.test_on; model = $m; n = $y.Length; auc = [math]::Round([double]$s.auc, 4) }) $v
  }
}
$ext | Export-Csv "$Out\external_metrics_ci.csv" -NoTypeInformation

# Hybrid minus logistic regression: corrected resampled (Nadeau-Bengio) 95% confidence intervals
$t975 = @{ 4 = 2.776; 9 = 2.262; 14 = 2.145; 24 = 2.064; 49 = 2.010 }
$cv = Import-Csv "$Run\results_v2\cv_all_folds.csv"
$dif = foreach ($g in $cv | Group-Object dataset) {
  $h = @($g.Group | Where-Object model -eq 'Hybrid Ensemble' | Sort-Object { [int]$_.fold })
  $l = @($g.Group | Where-Object model -eq 'Logistic Regression' | Sort-Object { [int]$_.fold })
  $J = $h.Count; $d = 0..($J-1) | ForEach-Object { [double]$h[$_].roc_auc - [double]$l[$_].roc_auc }
  $mean = ($d | Measure-Object -Average).Average
  $var = ($d | ForEach-Object { ($_ - $mean) * ($_ - $mean) } | Measure-Object -Sum).Sum / ($J - 1)
  $se = [math]::Sqrt((1.0 / $J + [double]$h[0].n_test / [double]$h[0].n_train) * $var)
  if (-not $t975.ContainsKey($J - 1)) { throw "no t quantile for df $($J-1)" }
  [pscustomobject]@{ dataset = $g.Name; folds = $J; diff = [math]::Round($mean, 4); low = [math]::Round($mean - $t975[$J-1] * $se, 4); high = [math]::Round($mean + $t975[$J-1] * $se, 4); t = [math]::Round($mean / $se, 3) }
}
$dif | Export-Csv "$Out\hybrid_vs_lr_ci.csv" -NoTypeInformation
'ok: all pooled AUCs, external Brier scores and sensitivities reproduce the saved results'
