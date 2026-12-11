"""hf-model-radar: CLI para explorar modelos del Hugging Face Hub (API publica, sin token, solo stdlib)."""
import argparse
import json
import sys
import urllib.parse
import urllib.request

API = "https://huggingface.co/api"
WEIGHT_EXT = (".safetensors", ".bin", ".gguf", ".onnx", ".h5", ".msgpack", ".pt", ".pth")


def fetch(path, params=None):
    url = f"{API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "hf-model-radar/0.1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def human(n):
    if n is None:
        return "?"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def short(n):
    n = float(n or 0)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return f"{n:.0f}"


def license_of(info):
    for t in info.get("tags", []):
        if t.startswith("license:"):
            return t.split(":", 1)[1]
    return "sin licencia declarada"


def weights_size(info):
    """Suma el tamano de los archivos de pesos, agrupado por extension."""
    by_ext = {}
    for f in info.get("siblings", []):
        name = f["rfilename"].lower()
        for ext in WEIGHT_EXT:
            if name.endswith(ext) and f.get("size") is not None:
                by_ext[ext] = by_ext.get(ext, 0) + f["size"]
    return by_ext


def cmd_search(a):
    params = {"search": a.query, "sort": a.sort, "direction": -1, "limit": a.limit}
    if a.task:
        params["filter"] = a.task
    models = fetch("/models", params)
    if not models:
        print("Sin resultados.")
        return 1
    for m in models:
        print(f"{m['id']:<55} {short(m.get('downloads')):>7} desc  {short(m.get('likes')):>6} likes  {m.get('pipeline_tag') or '-'}")
    return 0


def cmd_info(a):
    info = fetch(f"/models/{a.model}", {"blobs": "true"})
    params = (info.get("safetensors") or {}).get("total")
    print(f"Modelo:      {info['id']}")
    print(f"Tarea:       {info.get('pipeline_tag') or '-'}   Libreria: {info.get('library_name') or '-'}")
    print(f"Licencia:    {license_of(info)}")
    print(f"Descargas:   {short(info.get('downloads'))} (ultimo mes)   Likes: {short(info.get('likes'))}")
    print(f"Parametros:  {short(params) if params else 'no informado'}")
    print(f"Ultima mod.: {(info.get('lastModified') or '?')[:10]}")
    sizes = weights_size(info)
    for ext, s in sorted(sizes.items(), key=lambda kv: -kv[1]):
        print(f"Pesos {ext:<12} {human(s)}")
    return 0


def cmd_compare(a):
    rows = []
    for mid in a.models:
        info = fetch(f"/models/{mid}", {"blobs": "true"})
        sizes = weights_size(info)
        st = sizes.get(".safetensors")
        rows.append((info["id"], short((info.get("safetensors") or {}).get("total")) if info.get("safetensors") else "?",
                     human(st) if st else "-", license_of(info), short(info.get("downloads"))))
    head = ("modelo", "params", "safetensors", "licencia", "descargas")
    widths = [max(len(str(r[i])) for r in rows + [head]) for i in range(5)]
    for r in [head] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
    return 0


def cmd_vram(a):
    """Estimacion gruesa de memoria para inferencia: params * bytes por parametro * 1.2 de overhead."""
    info = fetch(f"/models/{a.model}")
    total = (info.get("safetensors") or {}).get("total")
    if not total:
        print("El modelo no informa cantidad de parametros; no puedo estimar.", file=sys.stderr)
        return 1
    print(f"{info['id']}: {short(total)} parametros (estimacion gruesa, +20% de overhead)")
    for name, b in (("fp32", 4), ("fp16/bf16", 2), ("int8", 1), ("int4", 0.5)):
        print(f"  {name:<10} ~{human(total * b * 1.2)}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="hfradar", description="Explora modelos del Hugging Face Hub")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="buscar modelos")
    s.add_argument("query")
    s.add_argument("--task", help="filtro, ej: text-classification")
    s.add_argument("--sort", default="downloads", choices=["downloads", "likes", "lastModified"])
    s.add_argument("--limit", type=int, default=10)
    s.set_defaults(fn=cmd_search)
    i = sub.add_parser("info", help="ficha de un modelo")
    i.add_argument("model")
    i.set_defaults(fn=cmd_info)
    c = sub.add_parser("compare", help="comparar modelos lado a lado")
    c.add_argument("models", nargs="+")
    c.set_defaults(fn=cmd_compare)
    v = sub.add_parser("vram", help="estimar memoria segun precision")
    v.add_argument("model")
    v.set_defaults(fn=cmd_vram)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except urllib.error.HTTPError as e:
        print(f"Error HTTP {e.code} del Hub (existe el modelo?)", file=sys.stderr)
    except urllib.error.URLError as e:
        print(f"No pude conectar con el Hub: {e.reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
