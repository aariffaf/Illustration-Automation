# Starts Illustrator (or connects to it) and asks which Image Trace presets and settings it has. Changes nothing.
$ai = New-Object -ComObject Illustrator.Application
$js = @'
(function () {
    var out = [];
    out.push("version " + app.version + " build " + app.buildNumber + "; open documents: " + app.documents.length);
    out.push("presets: " + app.tracingPresetsList.join(" | "));
    var doc = app.documents.add(DocumentColorSpace.RGB, 64, 64);
    try {
        var r = doc.pathItems.rectangle(48, 16, 32, 32);
        var ras = doc.rasterize(r);
        var t = ras.trace();
        var o = t.tracing.tracingOptions;
        var names = [];
        for (var k in o) { var v; try { v = o[k]; } catch (e) { v = "?"; } if (typeof v != "function") names.push(k + "=" + v); }
        out.push("options: " + names.join("; "));
        var e2 = [];
        try { var x = new ExportOptionsWebOptimizedSVG(); for (var k2 in x) { e2.push(k2); } } catch (e) { e2.push("ERR " + e); }
        out.push("svg export options: " + e2.join(", "));
    } catch (e) { out.push("ERR " + e); }
    doc.close(SaveOptions.DONOTSAVECHANGES);
    return out.join("\n");
})();
'@
$ai.DoJavaScript($js)
