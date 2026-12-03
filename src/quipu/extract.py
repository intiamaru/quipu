"""LLM knowledge-graph extraction, guided by the graph's ontology.

One call extracts entities and relations for a batch of passages. In strict mode the
model may only use the ontology's types; in open mode the ontology is a suggestion and
new types are allowed (and recorded in the graph's ontology by the database).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .llm import LLM, parse_json

SYSTEM = """You build knowledge graphs from text. You extract every named entity and every
factual relation, so that multi-hop questions can later be answered by walking the graph.
Reply with JSON only."""

PROMPT = """Extract a knowledge graph from each passage below.

Rules:
- Entities: every person, organization, place, work (book, film, song, album...), event, product,
  date or year, number with a unit, and key concept. Use the most complete name that appears in
  the passage ("Marie Skłodowska Curie", not "she"). Resolve pronouns to names.
- Relations: subject-predicate-object triples whose subject and object are entity names from your
  list. Predicates are short snake_case verbs ("born_in", "directed", "member_of", "released_in").
  Cover every fact in the passage, including dates and numbers.
- "fact" is one standalone sentence stating the triple with full names, understandable without the passage.
- "description" is a short phrase about the entity as described in this passage.
{ontology}
Return exactly:
{{"passages": [{{"id": <id>, "entities": [{{"name": str, "type": str, "description": str}}],
  "relations": [{{"source": str, "type": str, "target": str, "fact": str}}]}}]}}

Passages:
{passages}"""


@dataclass
class Extraction:
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)


def _ontology_block(ontology: dict | None) -> str:
    if not ontology or not (ontology.get("entities") or ontology.get("relations")):
        return ""
    strict = ontology.get("mode") == "strict"
    lines = ["", "Ontology (" + ("use ONLY these types" if strict else
                                   "prefer these types; add new ones only when nothing fits") + "):"]
    for e in ontology.get("entities", []):
        props = ", ".join(e.get("properties") or {})
        lines.append(f"- entity {e['name']}" + (f": {e['description']}" if e.get("description") else "")
                     + (f" (properties: {props})" if props else ""))
    for r in ontology.get("relations", []):
        src = "|".join(r.get("source") or []) or "any"
        tgt = "|".join(r.get("target") or []) or "any"
        lines.append(f"- relation {r['name']}: {src} -> {tgt}"
                     + (f" ({r['description']})" if r.get("description") else ""))
    if any(e.get("properties") for e in ontology.get("entities", [])):
        lines.append('Entities may carry a "properties" object with the listed property names.')
    return "\n".join(lines) + "\n"


_TYPE_RE = re.compile(r"[^A-Za-z0-9_]+")


def clean_type(t: str | None, default: str) -> str:
    t = _TYPE_RE.sub("_", (t or "").strip()).strip("_")
    if not t:
        return default
    if t[0].isdigit():
        t = "_" + t
    return t[:64]


COMPACT_PROMPT = """Extract a knowledge graph from each passage below.

Rules:
- Entities: every person, organization, place, work (book, film, song, album...), event, product,
  date or year, number with a unit, and key concept. Use the most complete name in the passage.
  Resolve pronouns to names.
- Relations: subject | predicate | object triples between entity names from your list.
  Predicates are short snake_case verbs (born_in, directed, member_of, released_in).
  Cover every fact in the passage, including dates and numbers.
{ontology}
Output format, nothing else (no JSON, no commentary):
#<passage id>
E: <entity name> | <EntityType>
R: <subject> | <predicate> | <object>

Passages:
{passages}"""


def _parse_compact(reply: str, n: int) -> list[dict]:
    items: dict[int, dict] = {}
    cur = None
    for raw in reply.splitlines():
        line = raw.strip().strip("`")
        if line.startswith("#"):
            try:
                cur = int(line[1:].strip().strip("[]:"))
                items.setdefault(cur, {"id": cur, "entities": [], "relations": []})
            except ValueError:
                cur = None
            continue
        if cur is None or ":" not in line:
            continue
        tag, rest = line.split(":", 1)
        parts = [x.strip() for x in rest.split("|")]
        tag = tag.strip().upper()
        if tag == "E" and parts and parts[0]:
            items[cur]["entities"].append({"name": parts[0], "type": parts[1] if len(parts) > 1 else "Entity"})
        elif tag == "R" and len(parts) >= 3 and parts[0] and parts[2]:
            s, p, o = parts[0], parts[1], " | ".join(parts[2:])
            items[cur]["relations"].append({"source": s, "type": p, "target": o,
                                            "fact": f"{s} {p.replace('_', ' ')} {o}"})
    return list(items.values())


def extract(llm: LLM, passages: list[str], ontology: dict | None = None,
            fmt: str = "auto") -> list[Extraction]:
    """Extract one Extraction per passage (same order). Never raises on bad output:
    passages the model skipped come back empty.

    fmt: "compact" (line format, ~3x fewer output tokens, no descriptions/properties),
         "json" (descriptions, properties, natural-language facts), or "auto" (json only when
         the ontology declares properties)."""
    if fmt == "auto":
        fmt = "json" if any((e.get("properties") or {}) for e in (ontology or {}).get("entities", [])) else "compact"
    if fmt == "compact":
        block = "\n\n".join(f"#{i}\n{p}" for i, p in enumerate(passages))
        reply = llm.complete(COMPACT_PROMPT.format(ontology=_ontology_block(ontology), passages=block),
                             system=SYSTEM.replace(" Reply with\nJSON only.", ""), max_tokens=8000)
        return _collect(_parse_compact(reply, len(passages)), len(passages))
    block = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages))
    reply = llm.complete(PROMPT.format(ontology=_ontology_block(ontology), passages=block),
                         system=SYSTEM, max_tokens=8000)
    try:
        data = parse_json(reply)
    except (ValueError, json.JSONDecodeError):
        return [Extraction() for _ in passages]
    items = data.get("passages", []) if isinstance(data, dict) else data
    return _collect(items, len(passages))


def _collect(items, n: int) -> list[Extraction]:
    out = [Extraction() for _ in range(n)]
    for item in items if isinstance(items, list) else []:
        try:
            idx = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if not 0 <= idx < n:
            continue
        ents, seen = [], set()
        for e in item.get("entities") or []:
            name = str(e.get("name") or "").strip()
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            etype = clean_type(e.get("type"), "Entity")
            if etype.islower() or etype.isupper():
                etype = etype.capitalize()  # "person"/"PERSON" -> "Person": one node per entity
            ent = {"name": name[:300], "type": etype,
                   "description": str(e.get("description") or "")[:500]}
            if isinstance(e.get("properties"), dict):
                ent["properties"] = e["properties"]
            ents.append(ent)
        types = {e["name"].lower(): e["type"] for e in ents}
        rels = []
        for r in item.get("relations") or []:
            s, t = str(r.get("source") or "").strip(), str(r.get("target") or "").strip()
            if not s or not t or s.lower() == t.lower():
                continue
            rel = {"source": s[:300], "target": t[:300], "type": clean_type(r.get("type"), "related_to").lower(),
                   "fact": str(r.get("fact") or f"{s} {r.get('type', 'related to')} {t}")[:1000]}
            if s.lower() in types:
                rel["source_type"] = types[s.lower()]
            if t.lower() in types:
                rel["target_type"] = types[t.lower()]
            for k in ("valid_from", "valid_to", "properties", "exclusive"):
                if r.get(k) is not None:
                    rel[k] = r[k]
            rels.append(rel)
        out[idx] = Extraction(ents, rels)
    return out
