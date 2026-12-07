"""Conformación del corpus versionado a partir de python-docs-es (.po).

Cada entrada de un archivo .po es un segmento: `msgid` (texto fuente en inglés) y
`msgstr` (traducción al español). Se conserva la traducción cuando existe y no está
marcada como *fuzzy*; en caso contrario se usa el texto fuente y se marca `lang=en`.

Salidas (data/processed):
  segments.parquet  un registro por segmento y versión
  chunks.parquet    fragmentos (agrupación de segmentos consecutivos) a indexar
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import polib

from . import config

_ws = re.compile(r"\s+")


def norm(text: str) -> str:
    return _ws.sub(" ", text).strip()


def h(text: str) -> str:
    return hashlib.sha1(norm(text).encode()).hexdigest()[:16]


def _line(entry: polib.POEntry) -> int:
    try:
        return int(entry.occurrences[0][1])
    except (IndexError, ValueError):
        return 0


def load_segments(sections: list[str] | None = None) -> pd.DataFrame:
    """Lee todos los .po de las versiones configuradas.

    `sections=None` lee el corpus completo (para estadísticas); en caso contrario solo
    las carpetas indicadas (p. ej. ["library"]).
    """
    rows = []
    for v in config.VERSIONS:
        base = config.RAW / f"py{v}"
        for f in sorted(base.rglob("*.po")):
            rel = f.relative_to(base).with_suffix("").as_posix()
            section = rel.split("/")[0] if "/" in rel else "_root"
            if sections is not None and section not in sections:
                continue
            for e in polib.pofile(str(f)):
                if e.obsolete or not e.msgid.strip():
                    continue
                translated = bool(e.msgstr.strip()) and "fuzzy" not in e.flags
                rows.append(
                    {
                        "version": v,
                        "doc": rel,
                        "section": section,
                        "line": _line(e),
                        "msgid": e.msgid,
                        "text": e.msgstr if translated else e.msgid,
                        "lang": "es" if translated else "en",
                        "src_hash": h(e.msgid),
                    }
                )
    return pd.DataFrame(rows)


# Directivas de Sphinx que documentan un objeto. Su firma no es traducible, así que no
# está en los .po; se toma del .rst de CPython al que apunta el submódulo de python-docs-es.
_DIRECTIVE = re.compile(r"^(\s*)\.\.\s+(?:py:)?([a-z-]+)::\s*(.*)$")
_OBJECTS = {
    "function", "method", "classmethod", "staticmethod", "abstractmethod", "coroutinefunction",
    "coroutinemethod", "awaitablefunction", "awaitablemethod", "decorator", "decoratormethod",
    "class", "exception", "attribute", "data", "opcode", "option", "cmdoption", "describe",
    "pdbcommand", "envvar", "monitoring-event",
}
_UNQUALIFIED = {"opcode", "option", "cmdoption", "describe", "pdbcommand", "envvar", "monitoring-event"}
_PREFIX = {
    "class": "class ", "exception": "exception ", "classmethod": "classmethod ",
    "staticmethod": "static ", "abstractmethod": "abstractmethod ", "coroutinefunction": "coroutine ",
    "coroutinemethod": "coroutine ", "awaitablefunction": "awaitable ", "awaitablemethod": "awaitable ",
}


def cpython_doc(version: str) -> Path:
    return config.RAW / f"py{version}" / "cpython" / "Doc"


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def rst_signatures(lines: list[str]) -> list[dict]:
    """Firmas de un .rst: texto como lo muestra Sphinx y rango de líneas de su cuerpo (base 1)."""
    out, module, classes, n, i = [], None, [], len(lines), 0
    while i < n:
        m = _DIRECTIVE.match(lines[i])
        if not m:
            i += 1
            continue
        ind, kind, arg = len(m[1]), m[2], m[3].strip()
        classes = [c for c in classes if i < c["end"]]
        if kind in ("module", "currentmodule"):
            module = None if arg == "None" else arg
            i += 1
            continue
        if kind not in _OBJECTS:
            i += 1
            continue
        sigs, j, opts = [arg] if arg else [], i + 1, {}
        while j < n and lines[j].strip() and _indent(lines[j]) > ind and not lines[j].strip().startswith(":"):
            sigs.append(lines[j].strip())
            j += 1
        while j < n and lines[j].strip().startswith(":") and _indent(lines[j]) > ind:
            k, _, val = lines[j].strip()[1:].partition(":")
            opts[k] = val.strip()
            j += 1
        end = j
        while end < n and (not lines[end].strip() or _indent(lines[end]) > ind):
            end += 1
        joined = []
        for x in sigs:  # una barra al final continúa la firma en la línea siguiente
            if joined and joined[-1].endswith("\\"):
                joined[-1] = joined[-1][:-1].rstrip() + " " + x
            else:
                joined.append(x)
        mod, texts, outer = opts.get("module", module), [], classes[-1]["qual"] if classes else None
        for sig in (x.replace("\\*", "*") for x in joined):
            if kind in _UNQUALIFIED:
                texts.append(sig)
                continue
            name = sig.split("(")[0].split(" -> ")[0].strip()
            rest = sig[len(name):]
            if outer and "." not in name:
                qual = f"{outer}.{name}"
            elif mod and not name.startswith(mod + "."):
                qual = f"{mod}.{name}"
            else:
                qual = name
            texts.append(("@" if kind.startswith("decorator") else _PREFIX.get(kind, "")) + qual + rest)
        if kind in ("class", "exception") and texts:  # varias clases en una directiva: hermanas
            classes.append({"qual": texts[-1].split("(")[0].split()[-1], "end": end})
        if texts:
            out.append({"line": i + 1, "body": (j + 1, end), "text": "\n".join(texts)})
        i += 1
    return out


def _check_doc_root(seg: pd.DataFrame, doc_root) -> None:
    for v in seg["version"].unique():
        if not doc_root(v).is_dir():
            raise FileNotFoundError(f"Falta {doc_root(v)}: git submodule update --init en python-docs-es")


def drop_removed_docs(seg: pd.DataFrame, doc_root=cpython_doc) -> pd.DataFrame:
    """Quita los documentos que python-docs-es conserva pero que ya no existen en esa versión
    de CPython (p. ej. cgi en 3.13): describirían como vigente un módulo eliminado."""
    _check_doc_root(seg, doc_root)
    pairs = seg[["version", "doc"]].drop_duplicates()
    keep = {(v, d) for v, d in pairs.itertuples(index=False) if (doc_root(v) / f"{d}.rst").exists()}
    return seg[[k in keep for k in zip(seg["version"], seg["doc"])]].reset_index(drop=True)


def add_signatures(seg: pd.DataFrame, doc_root=cpython_doc) -> pd.DataFrame:
    """Agrega la firma de cada objeto como segmento (lang="sig") antes de su descripción.

    Solo se agrega si el cuerpo de la directiva tiene algún segmento; las firmas existentes
    se reemplazan, así que es idempotente.
    """
    seg = seg[seg["lang"] != "sig"]
    _check_doc_root(seg, doc_root)
    rows = []
    for (v, doc), g in seg.groupby(["version", "doc"], sort=False):
        path = doc_root(v) / f"{doc}.rst"
        if not path.exists():
            continue
        lines = sorted(set(g["line"]))
        for s in rst_signatures(path.read_text(encoding="utf-8").splitlines()):
            lo, hi = s["body"]
            if any(lo <= x <= hi for x in lines):
                rows.append(
                    {
                        "version": v, "doc": doc, "section": g["section"].iat[0], "line": s["line"],
                        "msgid": s["text"], "text": s["text"], "lang": "sig", "src_hash": h(s["text"]),
                    }
                )
    # Primero las firmas: el orden estable las deja antes de un segmento de la misma línea.
    return pd.concat([pd.DataFrame(rows, columns=seg.columns), seg], ignore_index=True)


def chunk_segments(seg: pd.DataFrame, max_chars: int = config.CHUNK_MAX_CHARS) -> pd.DataFrame:
    """Agrupa segmentos consecutivos del mismo documento y versión en fragmentos."""
    chunks = []
    for (v, doc), g in seg.sort_values(["version", "doc", "line"]).groupby(["version", "doc"], sort=False):
        buf, hashes, langs, start = [], [], [], None
        idx = 0

        def flush():
            nonlocal buf, hashes, langs, idx, start
            if not buf:
                return
            text = "\n".join(buf)
            chunks.append(
                {
                    "chunk_id": f"{v}:{doc}:{idx}",
                    "version": v,
                    "doc": doc,
                    "start_line": start,
                    "text": text,
                    "src_hashes": list(hashes),
                    "frac_es": sum(l == "es" for l in langs) / max(1, sum(l != "sig" for l in langs)),
                }
            )
            idx += 1
            buf, hashes, langs, start = [], [], [], None

        size, pending = 0, []
        for r in g.itertuples():
            # Las firmas no cuentan para el tope y van con el segmento que las sigue.
            if r.lang == "sig":
                pending.append(r)
                continue
            if buf and size + len(r.text) > max_chars:
                flush()
                size = 0
            if start is None:
                start = r.line
            for x in pending + [r]:
                buf.append(x.text)
                hashes.append(x.src_hash)
                langs.append(x.lang)
            size += len(r.text)
            pending = []
        for x in pending:
            buf.append(x.text)
            hashes.append(x.src_hash)
            langs.append(x.lang)
        flush()
    out = pd.DataFrame(chunks)
    out["point_id"] = range(len(out))
    return out


def version_presence(seg: pd.DataFrame) -> dict[str, set[tuple[str, str]]]:
    """Para cada versión, el conjunto de (doc, hash del texto fuente) presentes.

    Es la base de la señal de alineación de versión: un segmento recuperado de otra
    versión sigue siendo válido para la versión solicitada si su texto fuente existe,
    idéntico, en el mismo documento de esa versión.
    """
    return {v: set(zip(g["doc"], g["src_hash"])) for v, g in seg.groupby("version")}


def build(sections: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    sections = sections or config.CORPUS_SECTIONS
    seg = add_signatures(drop_removed_docs(load_segments(sections)))
    chunks = chunk_segments(seg)
    seg.to_parquet(config.PROCESSED / "segments.parquet", index=False)
    chunks.to_parquet(config.PROCESSED / "chunks.parquet", index=False)
    return seg, chunks


def load_chunks() -> pd.DataFrame:
    return pd.read_parquet(config.PROCESSED / "chunks.parquet")


def load_presence() -> dict[str, set[tuple[str, str]]]:
    return version_presence(pd.read_parquet(config.PROCESSED / "segments.parquet"))
