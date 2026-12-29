import io
p = r"C:\Aariff\Vector_Tracer\dev\photo3\ours.py"
s = io.open(p, encoding="utf-8").read()
a = '("cartoon", "cartoon", {}),'
assert s.count(a) == 1
s = s.replace(a, a + ' ("cartoon_classic", "cartoon", {"classic": True}),')
a = 'json.dump(rows, open(os.path.join(OUT, f"ours_{name}.json"), "w"), indent=1)'
assert s.count(a) == 1
s = s.replace(a, 'if not only:\n    ' + a)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
