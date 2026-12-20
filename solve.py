"""Воспроизводимое извлечение цены покупателя. Данные остаются на компьютере."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERTICALS = ("Goods", "Realty", "Services", "Transport")
NONE = "NONE"
SOURCES = {
    "reader": ("https://github.com/XeOneD/avito_winter.git",
               "ee97e2e00a331768bb7ce898880291cd50686a21"),
    "lexical": ("https://gitverse.ru/Entrywayz/avito-kontest.git",
                "083f365d24fc5987a86b3f8cb90e6991f6e1fdcb"),
}
MODEL_REVISION = "e6e70df3d68ee2b1149a2d9825fb06bf1c727361"
csv.field_size_limit(16 * 1024 * 1024)


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def source(cache, name):
    url, revision = SOURCES[name]
    path = cache / name
    if not path.exists():
        path.mkdir(parents=True)
        git(path, "init", "-q")
    if not (path / ".git").exists():
        raise ValueError(f"Не каталог Git: {path}")
    if not (path / ("solution.ipynb" if name == "lexical" else "release.json")).is_file():
        git(path, "fetch", "--depth=1", url, revision)
        git(path, "checkout", "--quiet", "--detach", revision)
    if git(path, "rev-parse", "HEAD") != revision or git(path, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Неожиданная ревизия или изменённый код: {path}")
    return path


def canonical(messages):
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


def read_csv(path, labeled, *, training=False):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"chat_id", "vertical", "payload"} | ({"target"} if labeled else set())
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: нужны поля {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: нет данных")
    ids = set()
    for row in rows:
        cid = row["chat_id"]
        if not cid or (cid in ids and not training) or row["vertical"] not in VERTICALS:
            raise ValueError(f"{path}: пустой или повторный chat_id либо неизвестная категория")
        ids.add(cid)
        row["messages"] = json.loads(row.pop("payload"))
        if labeled and not row["target"]:
            raise ValueError(f"{path}: пустой target")
    if training:
        labels = {}
        for row in rows:
            labels.setdefault(row["chat_id"], set()).add(row["target"])
        unique = {}
        for row in rows:
            cid = row["chat_id"]
            if len(labels[cid]) == 1:
                unique.setdefault(cid, row)
        rows = list(unique.values())
    return rows


def exact_f1(rows, answers):
    counts = {}
    for row in rows:
        total = counts.setdefault(row["vertical"], [0, 0, 0])
        p, g = answers[row["chat_id"]], row["target"]
        total[0] += p != NONE
        total[1] += g != NONE
        total[2] += p == g != NONE
    per = {v: 2 * c / (p + t) if p + t else 0.0 for v, (p, t, c) in counts.items()}
    return {"macro_f1": sum(per.values()) / len(per), "per_vertical": per}


def calibration(rows):
    seen, result = set(), []
    for row in rows:
        key = canonical(row["messages"])
        if key in seen:
            continue
        seen.add(key)
        tag = "rank:" + row["chat_id"]
        if hashlib.sha256(key.encode()).digest()[0] < 43 and hashlib.sha256(tag.encode()).digest()[0] % 4 == 0:
            result.append(row)
    return result


def logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p) - math.log1p(-p)


def select_price(reader, lexical, threshold):
    if reader is None:
        return NONE
    price, p = reader
    if p >= threshold:
        return price
    (a, u), (b, v) = lexical
    if price == a == b and min(u, v) >= 0.55 and logit(p) >= logit(threshold) - 1.5:
        return price
    return NONE


def load_cells(path):
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def run_cell(path, cells, i, scope, stop=None):
    code = "".join(cells[i]["source"])
    if stop is not None:
        if stop not in code:
            raise ValueError(f"Неожиданная структура {path.name}, ячейка {i}")
        code = code.split(stop, 1)[0]
    exec(compile(code, f"{path.name}:cell-{i}", "exec"), scope)


def lexical_predictions(repo, train, excluded, rows):
    import pandas as pd
    path = repo / "solution.ipynb"
    cells = load_cells(path)
    env = {"__name__": "__main__"}
    for i, stop in [(1, "train, val, test ="), (5, None), (7, "tr, va, te ="),
                    (9, None), (11, "va_prob = fit_predict"), (13, "best_val = best_candidates"),
                    (17, None), (18, "def compare")]:
        run_cell(path, cells, i, env, stop)
    blocked = {canonical(r["messages"]) for r in [*calibration(train), *excluded]}
    fit = [r for r in train if canonical(r["messages"]) not in blocked]
    print(f"Лексическая модель: обучение на {len(fit)} диалогах", flush=True)
    df = pd.DataFrame(rows)[["chat_id", "vertical", "messages"]]
    cand = env["candidates"](df)
    if cand.empty:
        return {}
    p = env["fit_predict"](env["candidates"](pd.DataFrame(fit)), cand)
    top = env["best_candidates"](cand, p)
    revised = env["rerank"](df, cand, p)
    return {k: ((top.loc[k].raw, float(top.loc[k].prob)),
                (revised.loc[k].raw, float(revised.loc[k].prob))) for k in top.index}


def model_predictions(repo, rows, device, windows, model_dir=None):
    # Пинованному ноутбуку передаются только веса и локальные объекты.
    # Ячейка, записывающая ответ из своего каталога, не запускается.
    rel = json.loads((repo / "release.json").read_text(encoding="utf-8"))
    if rel["revision"] != MODEL_REVISION:
        raise ValueError("Неожиданная ревизия весов")
    raw = ("model.safetensors", "config.json", "vocab.json", "merges.txt")
    if model_dir is None:
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(rel["repo_id"], revision=MODEL_REVISION,
                                          allow_patterns=list(raw), token=False))
    for name in raw:
        with (model_dir / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != rel["sha256"][name]:
                raise ValueError(f"Контрольная сумма не совпала: {name}")
    # Не позволяем случайному локальному файлу изменить зафиксированные пороги.
    if (model_dir / "thresholds.json").exists():
        raise ValueError("Удалите thresholds.json из переданного каталога весов")
    path, = (repo / "notebooks").glob("15_*.ipynb")
    cells = load_cells(path)
    env = {"__name__": "__main__"}
    old = os.environ.get("AVITO_MODEL_DIR")
    os.environ["AVITO_MODEL_DIR"] = str(model_dir.resolve())
    try:
        run_cell(path, cells, 1, env)
        torch = env["torch"]
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна; используйте --device cpu")
        env.update(device=device, amp=False, window_limit=windows)
        for i in (3, 5, 7, 9, 11):
            run_cell(path, cells, i, env)
    finally:
        if old is None:
            os.environ.pop("AVITO_MODEL_DIR", None)
        else:
            os.environ["AVITO_MODEL_DIR"] = old
    results = {}
    for cat in VERTICALS:
        group = [env["Dialogue"](r["chat_id"], cat, r["messages"])
                 for r in rows if r["vertical"] == cat]
        if not group:
            continue
        print(f"RuRoBERTa: {cat}, {len(group)} диалогов", flush=True)
        for cid, (price, span, p) in env["predict"](group).items():
            results[cid] = (span, p)
    by_id = {r["chat_id"]: r for r in rows}
    tops = {}
    for cid, (span, p) in results.items():
        if span is None:
            tops[cid] = None
        else:
            turn, lo, hi = span
            msg = by_id[cid]["messages"][turn]
            price = msg["text"][lo:hi]
            if msg["side"] or not price or price != price.strip():
                raise ValueError("Некорректные границы цены")
            tops[cid] = (price, p)
    return tops, env["thresholds"]


def combine(rows, tops, thresholds, lexical):
    empty = ((NONE, 0.0), (NONE, 0.0))
    base, final = {}, {}
    for r in rows:
        cid, cutoff = r["chat_id"], thresholds[r["vertical"]]
        top = tops[cid]
        base[cid] = top[0] if top and top[1] >= cutoff else NONE
        final[cid] = select_price(top, lexical.get(cid, empty), cutoff)
    return base, final


def write_predictions(path, rows, answers):
    if {r["chat_id"] for r in rows} != set(answers):
        raise ValueError("Набор идентификаторов в ответе отличается от входного")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["chat_id", "target_price"])
            for r in rows:
                price = answers[r["chat_id"]]
                if not price or price.strip() != price or (price != NONE and not any(
                    not msg["side"] and price in msg["text"] for msg in r["messages"]
                )):
                    raise ValueError("Цена должна дословно встречаться у покупателя")
                writer.writerow([r["chat_id"], price])
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--model-dir", type=Path, help="Локальная копия четырёх файлов весов/токенизатора")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--windows", type=int, default=8, help="Размер пакета окон, по умолчанию 8")
    parser.add_argument("--limit", type=int, help="Быстрая проверка на первых N строках; не для отправки")
    args = parser.parse_args()
    if args.windows < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--windows и --limit должны быть положительными")
    out = args.output or Path("val_answer.csv" if args.mode == "validate" else "answer.csv")
    train = read_csv(args.data / "train.csv", labeled=True, training=True)
    val = read_csv(args.data / "val.csv", labeled=True)
    rows = val if args.mode == "validate" else read_csv(args.data / "test.csv", labeled=False)
    if out.resolve() in {(args.data / f"{k}.csv").resolve() for k in ("train", "val", "test")}:
        parser.error("Путь ответа совпадает с исходными данными")
    if args.limit:
        rows = rows[:args.limit]
        print(f"Пробный запуск: только {len(rows)} строк. Не загружайте этот CSV на Stepik.")
    lex = lexical_predictions(source(args.cache, "lexical"), train, val, rows)
    tops, thresholds = model_predictions(source(args.cache, "reader"), rows, args.device,
                                         args.windows, args.model_dir)
    base, final = combine(rows, tops, thresholds, lex)
    write_predictions(out, rows, final)
    if args.mode == "validate":
        print(json.dumps({"reader": exact_f1(rows, base), "consensus": exact_f1(rows, final)},
                         ensure_ascii=False, indent=2))
    print(f"Записано {len(rows)} строк: {out}")


if __name__ == "__main__":
    main()
