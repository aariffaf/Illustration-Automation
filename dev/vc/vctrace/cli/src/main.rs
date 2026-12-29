//! vctrace <in.png|jpg> <out.svg> [--preset NAME] [--enhanced] [--set JSON] [--set-file FILE]
//!
//! A small command-line wrapper around VectorCraft's Image Trace crate (`vectorcraft-trace`,
//! storytold/vectorcraft v0.27.0, MIT OR Apache-2.0; the crate itself is unchanged in ../trace).
//! Traces one image with a named preset and writes a plain SVG. Prints one line of JSON with the
//! time and the counts.
use std::fmt::Write as _;
use std::time::Instant;

use kurbo::PathEl;
use vectorcraft_trace::{Raster, TraceParams, enhanced_preset, preset, trace_within};

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

fn num(out: &mut String, v: f64) {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    out.push_str(if s == "-0" || s.is_empty() { "0" } else { s });
}

fn pt(out: &mut String, p: kurbo::Point) {
    num(out, p.x);
    out.push(' ');
    num(out, p.y);
}

fn d_of(bez: &kurbo::BezPath) -> String {
    let mut d = String::new();
    for el in bez.elements() {
        match *el {
            PathEl::MoveTo(p) => {
                d.push('M');
                pt(&mut d, p);
            }
            PathEl::LineTo(p) => {
                d.push('L');
                pt(&mut d, p);
            }
            PathEl::QuadTo(a, p) => {
                d.push('Q');
                pt(&mut d, a);
                d.push(' ');
                pt(&mut d, p);
            }
            PathEl::CurveTo(a, b, p) => {
                d.push('C');
                pt(&mut d, a);
                d.push(' ');
                pt(&mut d, b);
                d.push(' ');
                pt(&mut d, p);
            }
            PathEl::ClosePath => d.push('Z'),
        }
    }
    d
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        fail("usage: vctrace <in> <out.svg> [--preset NAME] [--enhanced] [--set JSON] [--set-file FILE]");
    }
    let (inp, outp) = (&args[1], &args[2]);
    let mut name = "16 Colors".to_string();
    let mut enhanced = false;
    let mut set: Option<String> = None;
    let mut i = 3;
    while i < args.len() {
        let next = || args.get(i + 1).cloned().unwrap_or_else(|| fail("missing value after an option"));
        match args[i].as_str() {
            "--preset" => {
                name = next();
                i += 2;
            }
            "--set" => {
                set = Some(next());
                i += 2;
            }
            "--set-file" => {
                set = Some(std::fs::read_to_string(next()).unwrap_or_else(|e| fail(&format!("set-file: {e}"))));
                i += 2;
            }
            "--enhanced" => {
                enhanced = true;
                i += 1;
            }
            other => fail(&format!("unknown option {other}")),
        }
    }
    let base = if enhanced { enhanced_preset(&name) } else { preset(&name) };
    let mut params: TraceParams = base.unwrap_or_else(|| fail(&format!("unknown preset {name}")));
    if let Some(js) = set {
        let mut v = serde_json::to_value(&params).unwrap_or_else(|e| fail(&format!("params: {e}")));
        let o: serde_json::Value = serde_json::from_str(&js).unwrap_or_else(|e| fail(&format!("--set: {e}")));
        if let (Some(vm), Some(om)) = (v.as_object_mut(), o.as_object()) {
            for (k, val) in om {
                vm.insert(k.clone(), val.clone());
            }
        }
        params = serde_json::from_value(v).unwrap_or_else(|e| fail(&format!("--set: {e}")));
    }

    let t0 = Instant::now();
    let bytes = std::fs::read(inp).unwrap_or_else(|e| fail(&format!("read {inp}: {e}")));
    let img = Raster::decode(&bytes).unwrap_or_else(|e| fail(&format!("decode: {e}")));
    let t_decode = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let res = trace_within(&img, &params, usize::MAX).unwrap_or_else(|e| fail(&format!("trace: {e}")));
    let t_trace = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let (w, h) = (img.width, img.height);
    let mut defs = String::new();
    let mut body = String::new();
    let (mut n_grad, mut n_stroke, mut n_shape) = (0usize, 0usize, 0usize);
    for p in &res.paths {
        let d = d_of(&p.path.to_bezpath());
        if d.is_empty() {
            continue;
        }
        if p.shape.is_some() {
            n_shape += 1;
        }
        if let Some(sw) = p.stroke {
            n_stroke += 1;
            let cap = if p.square_caps { "square" } else { "round" };
            let _ = writeln!(
                body,
                "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{sw:.2}\" stroke-linecap=\"{cap}\" stroke-linejoin=\"round\"/>",
                hex(p.color)
            );
        } else if let Some(g) = &p.gradient {
            let id = format!("g{n_grad}");
            n_grad += 1;
            let _ = write!(
                defs,
                "<linearGradient id=\"{id}\" gradientUnits=\"userSpaceOnUse\" x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\">",
                g.start.x, g.start.y, g.end.x, g.end.y
            );
            for (t, c) in &g.stops {
                let _ = write!(defs, "<stop offset=\"{t:.4}\" stop-color=\"{}\"/>", hex(*c));
            }
            defs.push_str("</linearGradient>\n");
            let _ = writeln!(body, "<path d=\"{d}\" fill=\"url(#{id})\"/>");
        } else {
            let _ = writeln!(body, "<path d=\"{d}\" fill=\"{}\"/>", hex(p.color));
        }
    }
    let mut svg = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\">\n");
    if !defs.is_empty() {
        let _ = write!(svg, "<defs>\n{defs}</defs>\n");
    }
    svg.push_str(&body);
    svg.push_str("</svg>\n");
    std::fs::write(outp, &svg).unwrap_or_else(|e| fail(&format!("write {outp}: {e}")));
    let t_write = t2.elapsed().as_secs_f64();

    println!(
        "{}",
        serde_json::json!({
            "preset": name, "width": w, "height": h,
            "decode_s": t_decode, "trace_s": t_trace, "write_s": t_write,
            "paths": res.paths.len(), "anchors": res.anchor_count(), "colors": res.palette.len(),
            "gradients": n_grad, "strokes": n_stroke, "shapes": n_shape,
            "kb": svg.len() / 1024,
            "palette": res.palette.iter().map(|c| hex(*c)).collect::<Vec<_>>(),
        })
    );
}
