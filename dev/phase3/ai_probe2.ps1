# Prints the settings behind some of Illustrator's Image Trace presets. Changes nothing (its own test document is closed unsaved).
$ai = New-Object -ComObject Illustrator.Application
$js = @'
(function () {
    var out = [];
    var names = ["High Fidelity Photo", "Low Fidelity Photo", "16 Colors", "6 Colors", "[Auto-Color]"];
    var keys = ["tracingMode", "tracingColorTypeValue", "tracingColors", "colorFidelity", "pathFidelity", "cornerFidelity", "noiseFidelity", "tracingMethod", "fills", "strokes", "snapCurveToLines", "ignoreWhite"];
    var doc = app.documents.add(DocumentColorSpace.RGB, 64, 64);
    try {
        var r = doc.pathItems.rectangle(48, 16, 32, 32);
        var ras = doc.rasterize(r);
        var t = ras.trace();
        var o = t.tracing.tracingOptions;
        for (var i = 0; i < names.length; i++) {
            o.loadFromPreset(names[i]);
            var row = [];
            for (var k = 0; k < keys.length; k++) { var v; try { v = o[keys[k]]; } catch (e) { v = "?"; } row.push(keys[k] + "=" + String(v).replace("TracingModeType.", "").replace("TracingColorType.", "").replace("TracingMethodType.", "")); }
            out.push(names[i] + ": " + row.join("; "));
        }
    } catch (e) { out.push("ERR " + e); }
    doc.close(SaveOptions.DONOTSAVECHANGES);
    return out.join("\n");
})();
'@
$ai.DoJavaScript($js)
