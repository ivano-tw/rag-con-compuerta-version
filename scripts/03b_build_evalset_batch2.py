"""Paso 3b: segunda tanda de preguntas para completar las 180 (90 por par).

Continúa el muestreo del paso 3 desde el cambio 121 de cada par con el mismo
constructor (BUILDER_SYSTEM, BuildResult), llamado vía `claude -p`. Conserva las 127
preguntas existentes y, si un par no se completa, sube el tope por módulo de a uno.
Salidas: data/processed/batch2/

Uso: python scripts/03b_build_evalset_batch2.py [--verify | --dry-run | --limit N] [--max-per-doc-limit 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vgate import config, evalset  # noqa: E402

FIRST_BATCH_PER_PAIR = 120  # valor por defecto de --per-pair en el paso 3
EFFORT = "medium"  # el que usa evalset.build_questions
OUT = config.PROCESSED / "batch2"
FIRST_CACHE = config.PROCESSED / "llm_cache.jsonl"
BATCH2_CACHE = OUT / "llm_cache_batch2.jsonl"
SCHEMA = evalset.BuildResult

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--max-per-doc", type=int, default=3, help="máximo de cambios por módulo (paso 3: 3)")
ap.add_argument("--max-per-doc-limit", type=int, default=None,
                help="si un par no se completa, sube el tope por módulo de a uno hasta este valor")
ap.add_argument("--target-per-pair", type=int, default=config.TARGET_QUESTIONS // len(config.VERSION_PAIRS),
                help="preguntas por par al final, contando las de la primera tanda (por defecto 90)")
ap.add_argument("--limit", type=int, default=None, help="máximo de llamadas nuevas en esta ejecución")
ap.add_argument("--dry-run", action="store_true", help="no llama al modelo; guarda los mensajes que enviaría")
ap.add_argument("--verify", action="store_true", help="reconstruye los mensajes de la 1.ª tanda y los compara con su caché")
args = ap.parse_args()


_chunks = pd.read_parquet(config.PROCESSED / "chunks.parquet").set_index("chunk_id")
_vectors: dict[tuple[str, str], tuple[pd.Index, np.ndarray]] = {}


def _embedder():
    from sentence_transformers import SentenceTransformer
    import torch

    if not hasattr(_embedder, "model"):
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        _embedder.model = SentenceTransformer(config.EMBED_MODEL, device=dev)
        _embedder.model.max_seq_length = 384  # como index.embedder
    return _embedder.model


def candidates(doc: str, version: str, query: str, prefix: str, k: int = 4) -> list[tuple[str, str]]:
    """Como evalset._candidates, pero por fuerza bruta (sin Qdrant)."""
    if (doc, version) not in _vectors:
        sub = _chunks[(_chunks.doc == doc) & (_chunks.version == version)]
        v = _embedder().encode([f"passage: {t}" for t in sub.text], batch_size=16, normalize_embeddings=True)
        _vectors[(doc, version)] = (sub.index, v)
    ids, v = _vectors[(doc, version)]
    q = _embedder().encode([f"query: {query}"], normalize_embeddings=True)[0]
    order = np.argsort(-(v @ q), kind="stable")[:k]
    return [(f"{prefix}{i + 1}", ids[j]) for i, j in enumerate(order)]


def build_prompt(r) -> tuple[str, dict[str, str]]:
    """Mismo texto que arma evalset.build_questions para cada cambio."""
    cn = candidates(r.doc, r.new, r.change_text, "N")
    co = candidates(r.doc, r.old, r.change_text, "O")
    blocks = "\n\n".join(f"[{lab}] (Python {cid.split(':')[0]})\n{_chunks.at[cid, 'text']}" for lab, cid in cn + co)
    user = (
        f"Versión anterior: Python {r.old}\nVersión nueva: Python {r.new}\n"
        f"Módulo: {r.doc}\n\nCambio registrado (whatsnew {r.new}):\n{r.change_text}\n\n"
        f"Pasajes candidatos:\n{blocks}"
    )
    return user, dict(cn + co)


def cache_key(user: str) -> str:
    """Misma clave de caché que llm.structured."""
    return hashlib.sha256(
        json.dumps([config.BUILDER_MODEL, evalset.BUILDER_SYSTEM, user, SCHEMA.__name__,
                    json.dumps(SCHEMA.model_json_schema()), EFFORT]).encode()
    ).hexdigest()


def load_cache(p: Path) -> dict[str, dict]:
    return {(r := json.loads(l))["key"]: r for l in p.read_text().splitlines()} if p.exists() else {}


changes = pd.read_csv(config.PROCESSED / "changes_all.csv", dtype=str)
first = evalset.sample_changes(changes, per_pair=FIRST_BATCH_PER_PAIR)
q1 = pd.read_csv(config.PROCESSED / "questions.csv", dtype=str)
assert q1.change_id.isin(first.change_id).all(), "questions.csv no sale de los primeros cambios muestreados"

if args.verify:
    cache = load_cache(FIRST_CACHE)
    ok, missing = 0, []
    for r in first.itertuples():
        user, _ = build_prompt(r)
        if cache_key(user) in cache:
            ok += 1
        else:
            missing.append(r.change_id)
    print(f"Mensajes de la 1.ª tanda idénticos a su caché: {ok}/{len(first)}")
    if missing:
        print(f"Sin coincidencia ({len(missing)}): {', '.join(missing)}")
        print("Ninguno aportó preguntas a questions.csv." if not q1.change_id.isin(missing).any()
              else "OJO: alguno aportó preguntas.")
    sys.exit(0)

order = evalset.sample_changes(changes, per_pair=10**9, max_per_doc=args.max_per_doc)
pending = order[~order.change_id.isin(first.change_id)].assign(max_per_doc=args.max_per_doc)
# Cada nivel de tope agrega sus cambios al final, sin reordenar los anteriores.
for t in range(args.max_per_doc + 1, (args.max_per_doc_limit or args.max_per_doc) + 1):
    o = evalset.sample_changes(changes, per_pair=10**9, max_per_doc=t)
    extra = o[~o.change_id.isin(first.change_id) & ~o.change_id.isin(pending.change_id)].assign(max_per_doc=t)
    pending = pd.concat([pending, extra], ignore_index=True)
pending = pending.sort_values(["pair", "max_per_doc"], kind="stable").copy()
pending["position"] = pending.groupby("pair").cumcount() + 1
have = q1.groupby("pair").size().to_dict()
needed = {f"{o}->{n}": max(0, args.target_per_pair - have.get(f"{o}->{n}", 0)) for o, n in config.VERSION_PAIRS}
cap = f"{args.max_per_doc}" + (f" a {args.max_per_doc_limit}" if args.max_per_doc_limit else "")
print(f"Primera tanda: {have} | objetivo por par: {args.target_per_pair} | faltan: {needed}")
print(f"Cambios disponibles después de los {FIRST_BATCH_PER_PAIR} (tope {cap} por módulo): "
      f"{pending.pair.value_counts().sort_index().to_dict()}")


def cli_version() -> str:
    return subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()


def call_builder(user: str) -> dict:
    """Una llamada con salida estructurada vía `claude -p`, sin herramientas ni configuración local."""
    cmd = [
        "claude", "-p", "--model", config.BUILDER_MODEL, "--effort", EFFORT,
        "--system-prompt", evalset.BUILDER_SYSTEM, "--tools", "",
        "--json-schema", json.dumps(SCHEMA.model_json_schema()),
        "--output-format", "json", "--no-session-persistence", "--safe-mode", "--strict-mcp-config",
    ]
    with tempfile.TemporaryDirectory() as empty_dir:
        p = subprocess.run(cmd, input=user, capture_output=True, text=True, cwd=empty_dir, timeout=900)
    try:
        res = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"Salida no válida de claude -p (código {p.returncode}): {p.stdout[-500:]} {p.stderr[-500:]}")
    if res.get("is_error"):
        raise RuntimeError(f"claude -p devolvió error: {res.get('result') or res}")
    data = res.get("structured_output")
    if data is None:
        data = json.loads(res["result"])
    usage = res.get("usage", {})
    return {
        "output": SCHEMA.model_validate(data).model_dump(),
        "stop_reason": res.get("stop_reason"),
        "input_tokens": usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "models": sorted(res.get("modelUsage", {}).keys()),
        # la CLI registra también un modelo auxiliar; la respuesta es del modelo pedido.
        "model_usage": res.get("modelUsage", {}),
        "cost_usd": res.get("total_cost_usd"),
        "duration_ms": res.get("duration_ms"),
    }


OUT.mkdir(parents=True, exist_ok=True)
cache = {**load_cache(FIRST_CACHE), **load_cache(BATCH2_CACHE)}
via = cli_version()
calls, dry_prompts = 0, []
selected = {p: 0 for p in needed}
log, draft = [], []
stopped = None

for r in pending.itertuples():
    row = {"change_id": r.change_id, "pair": r.pair, "position": r.position, "max_per_doc": r.max_per_doc, "doc": r.doc}
    if selected[r.pair] >= needed[r.pair]:
        continue  # par completo: no se gastan más llamadas en él
    user, label2chunk = build_prompt(r)
    k = cache_key(user)
    if k not in cache:
        if args.dry_run:
            dry_prompts.append({"change_id": r.change_id, "pair": r.pair, "key": k, "user": user})
            log.append({**row, "status": "pending"})
            continue
        if args.limit is not None and calls >= args.limit:
            stopped = f"límite de {args.limit} llamadas"
            break
        try:
            t = time.time()
            rec = {"key": k, "model": config.BUILDER_MODEL, **call_builder(user), "via": via, "change_id": r.change_id,
                   "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        except Exception as e:  # límite de uso, red, etc.: se guarda lo hecho y se para
            stopped = f"error en {r.change_id}: {e}"
            break
        calls += 1
        cache[k] = rec
        with BATCH2_CACHE.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {r.change_id} ({r.pair} #{r.position}) usable={rec['output']['usable']} "
              f"preguntas={len(rec['output']['questions'])} {time.time() - t:.0f}s {rec['models']}", flush=True)

    out = cache[k]["output"]
    qs = []
    if out and out["usable"]:
        for q in out["questions"]:
            tv = r.new if q["target"] == "new" else r.old
            gold = label2chunk.get(q["gold"].strip("[] "))
            if gold is None or not gold.startswith(tv + ":"):
                continue  # mismo descarte que evalset.build_questions
            qs.append({
                "change_id": r.change_id, "pair": r.pair, "doc": r.doc, "change_type": out["change_type"],
                "target_version": tv, "other_version": r.old if q["target"] == "new" else r.new,
                "question": q["question"], "reference_answer": q["reference_answer"],
                "other_version_answer": q["other_version_answer"], "gold_chunk_id": gold,
                "change_text": r.change_text,
            })
    fits = bool(qs) and selected[r.pair] + len(qs) <= needed[r.pair]
    if fits:
        selected[r.pair] += len(qs)
    for q in qs:
        q["selected"] = fits
    draft += qs
    log.append({**row, "status": "processed", "usable": bool(out and out["usable"]),
                "n_questions": len(qs), "selected": fits})

pd.DataFrame(log).to_csv(OUT / "changes_batch2.csv", index=False)
if args.dry_run:
    (OUT / "dry_run_prompts.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in dry_prompts))
    print(f"Simulación: {len(dry_prompts)} llamadas como máximo (se corta antes si un par se completa). "
          f"Mensajes en {OUT / 'dry_run_prompts.jsonl'}")
    sys.exit(0)

cols = ["qid", "change_id", "pair", "doc", "change_type", "target_version", "other_version", "question",
        "reference_answer", "other_version_answer", "gold_chunk_id", "change_text"]
d = pd.DataFrame(draft, columns=cols[1:] + ["selected"])
d.insert(0, "qid", [f"r2-{i:03d}" for i in range(len(d))])
d.to_csv(OUT / "questions_batch2_draft.csv", index=False)
d[d.selected][cols].to_csv(OUT / "questions_batch2.csv", index=False)

b2 = list(load_cache(BATCH2_CACHE).values())
summary = {
    "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "via": via, "model": config.BUILDER_MODEL, "effort": EFFORT,
    "max_per_doc": args.max_per_doc, "max_per_doc_limit": args.max_per_doc_limit,
    "changes_by_max_per_doc": {str(k): int(v) for k, v in pd.DataFrame(log).groupby("max_per_doc").size().items()} if log else {},
    "target_per_pair": args.target_per_pair, "first_batch": have, "needed": needed,
    "selected": selected, "final_total": {p: have.get(p, 0) + selected[p] for p in selected},
    "changes_processed": int(sum(x["status"] == "processed" for x in log)),
    "changes_usable": int(sum(x.get("usable", False) for x in log)),
    "questions_built": len(d), "calls_this_run": calls, "calls_batch2_total": len(b2),
    "tokens_batch2": {"input": sum(c["input_tokens"] for c in b2), "output": sum(c["output_tokens"] for c in b2)},
    "cost_usd_equivalent_batch2": round(sum(c.get("cost_usd") or 0 for c in b2), 2),
    "stopped": stopped,
    "changes_left_unused": {p: int(((pending.pair == p) & ~pending.change_id.isin([x["change_id"] for x in log])).sum())
                            for p in selected},
}
(OUT / "summary_batch2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2))
if stopped:
    print(f"\nDetenido: {stopped}. Volver a ejecutar continúa desde aquí (la caché conserva lo hecho).")
