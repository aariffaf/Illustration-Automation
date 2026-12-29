import io
p = r"C:\Aariff\Vector_Tracer\dev\photo3\ai_open.ps1"
s = io.open(p, encoding="utf-8").read()
a = '''    var res = "";
    var doc = app.open(f);
    try {'''
b = '''    var res = "";
    var doc = null;
    try {
        doc = app.open(f);'''
assert s.count(a) == 1
s = s.replace(a, b)
a = '''    doc.close(SaveOptions.DONOTSAVECHANGES);
    app.userInteractionLevel = old;'''
b = '''    if (doc) { doc.close(SaveOptions.DONOTSAVECHANGES); }
    app.userInteractionLevel = old;'''
assert s.count(a) == 1
s = s.replace(a, b)
a = '''$ai = New-Object -ComObject Illustrator.Application
'''
b = '''$Tags = @($Tags | ForEach-Object { $_.Split(",") } | Where-Object { $_ })
$ai = New-Object -ComObject Illustrator.Application
'''
assert s.count(a) == 1
s = s.replace(a, b)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
