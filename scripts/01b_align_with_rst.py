"""Paso 1b: alinea el corpus ya construido con el .rst de CPython de cada versión.

1. Firmas: los .po solo traen el texto traducible, así que ningún pasaje nombraba el objeto
   que documenta (p. ej. base64.z85encode). Se insertan sin mover los cortes: los chunk_id,
   y con ellos los pasajes de oro, no cambian.
2. Documentos eliminados: python-docs-es conserva los .po de módulos que esa versión ya no
   tiene (p. ej. cgi en 3.13). Se quitan.
Después hay que rehacer el índice (paso 2).

Uso: python scripts/01b_align_with_rst.py [--cpython-doc "data/raw/py{version}/cpython/Doc"]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vgate import config, corpus  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cpython-doc", help="ruta al Doc/ de CPython, con {version}")
args = ap.parse_args()
root = (lambda v: Path(args.cpython_doc.format(version=v))) if args.cpython_doc else corpus.cpython_doc

old_seg = pd.read_parquet(config.PROCESSED / "segments.parquet")
old_all = pd.read_parquet(config.PROCESSED / "chunks.parquet")
seg = corpus.add_signatures(corpus.drop_removed_docs(old_seg, root), root)
chunks = corpus.chunk_segments(seg)

# En los documentos que quedan: mismos fragmentos y mismos segmentos, más las firmas.
kept = set(zip(seg["version"], seg["doc"]))
old = old_all[[k in kept for k in zip(old_all["version"], old_all["doc"])]].reset_index(drop=True)
sig = set(seg.loc[seg.lang == "sig", "src_hash"])
assert chunks["chunk_id"].tolist() == old["chunk_id"].tolist()
assert chunks["start_line"].tolist() == old["start_line"].tolist()
assert all(
    [x for x in a if x not in sig] == [x for x in b if x not in sig]
    for a, b in zip(chunks["src_hashes"], old["src_hashes"])
)

seg.to_parquet(config.PROCESSED / "segments.parquet", index=False)
chunks.to_parquet(config.PROCESSED / "chunks.parquet", index=False)

stats = {}
for v in config.VERSIONS:
    s, c, o, oa = seg[seg.version == v], chunks[chunks.version == v], old[old.version == v], old_all[old_all.version == v]
    stats[v] = {
        "removed_docs": sorted(set(oa["doc"]) - set(c["doc"])),
        "removed_chunks": int(len(oa) - len(c)),
        "signatures": int((s.lang == "sig").sum()),
        "chunks_changed": int((c["text"].values != o["text"].values).sum()),
        "chunks": int(len(c)),
        "avg_chunk_chars": int(c["text"].str.len().mean()),
    }
(config.RESULTS / "rst_alignment_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
print(json.dumps({v: {k: x for k, x in d.items() if k != "removed_docs"} for v, d in stats.items()}, indent=2))
