# Illustrator's own Image Trace on ONE photo, every preset -> SVG files + times.
# Only documents created here are closed; other open documents are never touched.
# Usage: ai_photo.ps1 [-Photo path] [-Presets a,b,c]   (no -Presets = all presets Illustrator lists)
param([string]$Photo = "C:\Aariff\Vector_Tracer\samples\photos\hilux.png", [string[]]$Presets = @())
$out = "C:\Aariff\Vector_Tracer\dev\photo3\out"
New-Item -ItemType Directory -Force $out | Out-Null
$ai = New-Object -ComObject Illustrator.Application
$list = $ai.DoJavaScript("app.tracingPresetsList.join('|');")
Write-Output "presets: $list"
Write-Output ("open documents before: " + $ai.DoJavaScript("var s=[]; for (var i=0;i<app.documents.length;i++) s.push(app.documents[i].name); s.join(' | ');"))
if ($Presets.Count -eq 0) { $Presets = $list.Split("|") }
$fn = @'
function traceOne(inPath, outPath, presetName, w, h) {
    var old = app.userInteractionLevel;
    app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    var doc = app.documents.add(DocumentColorSpace.RGB, w, h);
    var res = "";
    try {
        var p = doc.placedItems.add();
        p.file = new File(inPath);
        p.width = w; p.height = h;
        var ab = doc.artboards[0].artboardRect;
        p.position = [ab[0], ab[1]];
        var t0 = new Date().getTime();
        var t = p.trace();
        var o = t.tracing.tracingOptions;
        o.loadFromPreset(presetName);
        app.redraw();
        var info = "mode=" + o.tracingMode + " colors=" + o.tracingColors + " grays=" + o.grayLevels + " thr=" + o.threshold +
                   " paths=" + o.pathFidelity + " corners=" + o.cornerFidelity + " noise=" + o.noiseFidelity +
                   " method=" + o.tracingMethod + " fills=" + o.fills + " strokes=" + o.strokes + " palette=" + o.palette +
                   " colorFid=" + o.colorFidelity + " snap=" + o.snapCurveToLines + " ignoreWhite=" + o.ignoreWhite;
        var np = t.tracing.pathCount, na = t.tracing.anchorCount, nc = t.tracing.usedColorCount;
        t.tracing.expandTracing();
        var t1 = new Date().getTime();
        var opts = new ExportOptionsWebOptimizedSVG();
        opts.coordinatePrecision = 3;
        opts.cssProperties = SVGCSSPropertyLocation.PRESENTATIONATTRIBUTES;
        opts.svgMinify = false;
        opts.svgResponsive = false;
        opts.saveMultipleArtboards = false;
        doc.exportFile(new File(outPath), ExportType.WOSVG, opts);
        res = "OK " + (t1 - t0) + " ms | paths " + np + " anchors " + na + " colours " + nc + " | " + info;
    } catch (e) { res = "ERR " + e; }
    doc.close(SaveOptions.DONOTSAVECHANGES);
    app.userInteractionLevel = old;
    return res;
}
'@
Add-Type -AssemblyName System.Drawing
$img = [Drawing.Image]::FromFile($Photo); $w = $img.Width; $h = $img.Height; $img.Dispose()
$base = [IO.Path]::GetFileNameWithoutExtension($Photo)
$inP = $Photo.Replace("\", "/")
$log = @()
foreach ($p in $Presets) {
    $tag = ($p -replace "[^A-Za-z0-9]+", "_").Trim("_").ToLower()
    $outP = "$out\ai_${base}_$tag.svg".Replace("\", "/")
    $r = $ai.DoJavaScript($fn + "traceOne('$inP', '$outP', '$p', $w, $h);")
    $line = "{0,-24} {1}" -f $p, $r
    Write-Output $line
    $log += $line
}
$log | Out-File -FilePath "$out\ai_${base}_log.txt" -Encoding utf8
Write-Output ("open documents after: " + $ai.DoJavaScript("var s=[]; for (var i=0;i<app.documents.length;i++) s.push(app.documents[i].name); s.join(' | ');"))
