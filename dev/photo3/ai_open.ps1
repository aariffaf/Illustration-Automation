# Does Illustrator show our SVG files the same way a browser does?
# Opens each given SVG as its OWN document, exports a PNG, closes that document only.
param([string[]]$Tags = @("ours_hilux_cartoon_classic", "ours_hilux_cartoon", "ours_hilux_ink"))
$out = "C:\Aariff\Vector_Tracer\dev\photo3\out"
$Tags = @($Tags | ForEach-Object { $_.Split(",") } | Where-Object { $_ })
$ai = New-Object -ComObject Illustrator.Application
$fn = @'
function openOne(inPath, outPath) {
    var names = [];
    for (var i = 0; i < app.documents.length; i++) names.push(app.documents[i].name);
    var f = new File(inPath);
    for (var j = 0; j < names.length; j++) { if (names[j] == f.name) return "SKIP a document with this name is already open"; }
    var old = app.userInteractionLevel;
    app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
    var res = "";
    var doc = null;
    try {
        doc = app.open(f);
        var o = new ExportOptionsPNG24();
        o.artBoardClipping = true; o.antiAliasing = true; o.transparency = false;
        o.horizontalScale = 160; o.verticalScale = 160;
        doc.exportFile(new File(outPath), ExportType.PNG24, o);
        res = "OK items " + doc.pageItems.length + " paths " + doc.pathItems.length + " size " + doc.width + "x" + doc.height;
    } catch (e) { res = "ERR " + e; }
    if (doc) { doc.close(SaveOptions.DONOTSAVECHANGES); }
    app.userInteractionLevel = old;
    return res;
}
'@
foreach ($t in $Tags) {
    $inP = "$out\$t.svg".Replace("\", "/")
    $outP = "$out\inai_$t.png".Replace("\", "/")
    $r = $ai.DoJavaScript($fn + "openOne('$inP', '$outP');")
    Write-Output ("{0,-30} {1}" -f $t, $r)
}
Write-Output ("open documents after: " + $ai.DoJavaScript("var s=[]; for (var i=0;i<app.documents.length;i++) s.push(app.documents[i].name); s.join(' | ');"))
