# Puts Illustrator's own Image Trace through the exam.
# For every exam picture: new document -> place the picture -> Image Trace with the given preset -> expand -> export SVG.
# Only documents created here are closed. Usage: ai_run.ps1 [-Filter text] [-Variants default,auto,c16,hifi,expert]
param([string]$Filter = "", [string[]]$Variants = @("default", "auto", "c16", "hifi", "expert"))
$root = "C:\Aariff\Vector_Tracer\exam"
$presetOf = @{ default = "[Default]"; auto = "[Auto-Color]"; c16 = "16 Colors"; hifi = "High Fidelity Photo"; expert = "16 Colors"; c6 = "6 Colors"
    lofi = "Low Fidelity Photo"; hifi_snap = "High Fidelity Photo"; hifi_tight = "High Fidelity Photo"; expert5 = "16 Colors"; expert5o = "16 Colors" }
# extra settings on top of the preset (what a careful user would try by hand)
$extraOf = @{ hifi_snap = "o.snapCurveToLines = true;"
    hifi_tight = "o.snapCurveToLines = true; o.pathFidelity = 80; o.cornerFidelity = 75;"
    expert5 = "o.noiseFidelity = 5;"
    expert5o = "o.noiseFidelity = 5; o.snapCurveToLines = true; o.tracingMethod = TracingMethodType.TRACINGMETHODOVERLAPPING;" }
$trueColours = @("expert", "expert5", "expert5o")
$ai = New-Object -ComObject Illustrator.Application
$fn = @'
function traceOne(inPath, outPath, presetName, w, h, nColors, extra) {
    var old = app.userInteractionLevel;
    app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    var doc = app.documents.add(DocumentColorSpace.RGB, w, h);
    var res = "";
    try {
        var p = doc.placedItems.add();
        p.file = new File(inPath);
        p.width = w; p.height = h;
        var ab = doc.artboards[0].artboardRect;          // left, top, right, bottom
        p.position = [ab[0], ab[1]];
        var t0 = new Date().getTime();
        var t = p.trace();
        var o = t.tracing.tracingOptions;
        o.loadFromPreset(presetName);
        if (nColors > 0) { o.tracingColors = nColors; }
        if (extra) { eval(extra); }
        app.redraw();
        t.tracing.expandTracing();
        var t1 = new Date().getTime();
        var opts = new ExportOptionsWebOptimizedSVG();
        opts.coordinatePrecision = 3;
        opts.cssProperties = SVGCSSPropertyLocation.PRESENTATIONATTRIBUTES;
        opts.svgMinify = false;
        opts.svgResponsive = false;
        opts.saveMultipleArtboards = false;
        doc.exportFile(new File(outPath), ExportType.WOSVG, opts);
        res = "OK " + (t1 - t0);
    } catch (e) { res = "ERR " + e; }
    doc.close(SaveOptions.DONOTSAVECHANGES);
    app.userInteractionLevel = old;
    return res;
}
'@
Add-Type -AssemblyName System.Drawing
$files = Get-ChildItem "$root\inputs" -File | Where-Object { $_.BaseName -like "*$Filter*" } | Sort-Object Name
foreach ($v in $Variants) {
    $out = "$root\out\ai_$v"
    New-Item -ItemType Directory -Force $out | Out-Null
    $tf = "$out\_times.json"
    $times = @{}
    if (Test-Path $tf) { (Get-Content $tf -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $times[$_.Name] = $_.Value } }
    $ok = 0; $bad = 0
    foreach ($f in $files) {
        $img = [Drawing.Image]::FromFile($f.FullName); $w = $img.Width; $h = $img.Height; $img.Dispose()
        $n = 0
        if ($trueColours -contains $v) {
            $case = $f.BaseName.Substring(0, $f.BaseName.LastIndexOf("_"))
            $n = @((Get-Content "$root\truth\$case.json" -Raw | ConvertFrom-Json).colors).Count
            if ($n -lt 2) { $n = 2 }
        }
        $inP = $f.FullName.Replace("\", "/")
        $outP = "$out\$($f.BaseName).svg".Replace("\", "/")
        $r = $ai.DoJavaScript($fn + "traceOne('$inP', '$outP', '$($presetOf[$v])', $w, $h, $n, '$($extraOf[$v])');")
        if ($r -like "OK*") { $times[$f.BaseName] = [math]::Round([double]($r.Substring(3)) / 1000, 3); $ok++ }
        else { $bad++; Write-Output "  ai_$v $($f.BaseName): $r" }
    }
    ($times | ConvertTo-Json -Compress) | Out-File -FilePath $tf -Encoding ascii
    $vals = @($times.Values | ForEach-Object { [double]$_ })
    $mean = if ($vals.Count) { ($vals | Measure-Object -Average).Average } else { 0 }
    Write-Output ("ai_{0}: {1} traced, {2} failed, mean trace time {3:n2} s" -f $v, $ok, $bad, $mean)
}
