import io
p = r"C:\Aariff\Vector_Tracer\dev\photo3\outline.py"
s = io.open(p, encoding="utf-8").read()
a = '''def outline(svg: str, out_w: int) -> str:
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).replace(",", " ").split()]
'''
b = '''def box(svg: str) -> list:
    m = re.search(r'viewBox="([^"]+)"', svg)
    if m:
        return [float(v) for v in m.group(1).replace(",", " ").split()]
    head = svg[svg.index("<svg"):svg.index(">", svg.index("<svg"))]
    w = float(re.search(r'\swidth="([0-9.]+)', head).group(1))
    h = float(re.search(r'\sheight="([0-9.]+)', head).group(1))
    return [0.0, 0.0, w, h]


def outline(svg: str, out_w: int) -> str:
    vb = box(svg)
'''
assert s.count(a) == 1
s = s.replace(a, b)
a = '''    m = re.search(r'viewBox="([^"]+)"', svg)
    vb = [float(v) for v in m.group(1).replace(",", " ").split()]
    asp = vb[3] / vb[2]
'''
b = '''    vb = box(svg)
    asp = vb[3] / vb[2]
'''
assert s.count(a) == 1
s = s.replace(a, b)
a = '''    c = cv2.resize(c, (int(TH * c.shape[1] / c.shape[0]), TH), interpolation=cv2.INTER_AREA)
'''
b = '''    TW = int(round(TH * (win[2] - win[0]) * 1188 / ((win[3] - win[1]) * 832)))
    c = cv2.resize(c, (TW, TH), interpolation=cv2.INTER_AREA)
'''
assert s.count(a) == 1
s = s.replace(a, b)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
