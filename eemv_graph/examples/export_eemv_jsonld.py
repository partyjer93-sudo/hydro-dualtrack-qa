# -*- coding: utf-8 -*-
"""Export representative EEMV records to W3C-aligned JSON-LD (SOSA/SSN, OWL-Time, RDF Data Cube, PROV-O)."""
from __future__ import annotations

import json
import pathlib
from typing import Any

EEMV_DIR = pathlib.Path(__file__).resolve().parent.parent
MAIN_FACTS = EEMV_DIR / "extracted" / "eemv_facts.jsonl"
BJ_FACTS = EEMV_DIR / "external_beijing" / "extracted" / "eemv_facts.jsonl"
OUT_JSONLD = pathlib.Path(__file__).resolve().parent / "eemv_semantic_examples.jsonld"

TARGET_IDS = {
    "fact_b5dc0c4f3801",  # Three Gorges 2020 sediment peak (12,650 x 10^4 t, Aug 13-23, 2020)
    "fact_eb4ae1987f63",  # Taihu 2023 annual peak water level (3.70 m, WH-TH-2023-U02-P01)
    "fact_7cbc42cce5bf",  # Beijing 2023 Haidian water consumption excl. losses (28,924.9 x 10^4 m3)
}


def load_target_facts() -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for p in (MAIN_FACTS, BJ_FACTS):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            fid = d.get("fact_id")
            if fid in TARGET_IDS:
                found[fid] = d
    missing = TARGET_IDS - set(found)
    if missing:
        raise RuntimeError(f"Missing target fact_ids: {missing}")
    return [found[fid] for fid in ("fact_b5dc0c4f3801", "fact_eb4ae1987f63", "fact_7cbc42cce5bf")]


def fact_to_jsonld_nodes(fact: dict[str, Any]) -> dict[str, Any]:
    fid = fact["fact_id"]
    pid = fact["passage_id"]
    doc_id = fact["doc_id"]
    obs_uri = f"urn:eemv:observation:{fid}"
    foi_uri = f"urn:eemv:entity:{fact['subject']}"
    prop_uri = f"urn:eemv:metric:{fact['metric']}"
    time_uri = f"urn:eemv:time:{fid}"
    passage_uri = f"urn:eemv:passage:{pid}"
    doc_uri = f"urn:eemv:document:{doc_id}"

    return {
        "@id": obs_uri,
        "@type": ["sosa:Observation", "qb:Observation", "prov:Entity"],
        "sosa:hasFeatureOfInterest": {
            "@id": foi_uri,
            "@type": "sosa:FeatureOfInterest",
            "rdfs:label": fact["subject"],
        },
        "sosa:observedProperty": {
            "@id": prop_uri,
            "@type": "sosa:ObservableProperty",
            "rdfs:label": fact["metric"],
            "eemv:statisticalCaliber": fact.get("qualifier") or "",
        },
        "sosa:phenomenonTime": {
            "@id": time_uri,
            "@type": "time:Interval",
            "rdfs:label": fact.get("time_raw") or "",
            "time:hasBeginning": {
                "@type": "time:Instant",
                "time:inXSDDate": {"@value": fact.get("time_start"), "@type": "xsd:date"},
            },
            "time:hasEnd": {
                "@type": "time:Instant",
                "time:inXSDDate": {"@value": fact.get("time_end"), "@type": "xsd:date"},
            },
        },
        "sosa:hasResult": {
            "@type": "qudt:QuantityValue",
            "qudt:numericValue": {"@value": fact["num_val"], "@type": "xsd:decimal"},
            "eemv:rawUnit": fact.get("unit") or "",
            "eemv:canonicalUnit": fact.get("canon_unit") or "",
            "eemv:canonicalNumericValue": {"@value": fact["num_val_base"], "@type": "xsd:decimal"},
        },
        "prov:wasDerivedFrom": {
            "@id": passage_uri,
            "@type": "prov:Entity",
            "eemv:passageId": pid,
            "eemv:unitId": fact.get("unit_id") or "",
            "prov:isPartOf": {
                "@id": doc_uri,
                "@type": "prov:Entity",
                "eemv:docId": doc_id,
                "eemv:publicationYear": {"@value": fact.get("year"), "@type": "xsd:gYear"},
            },
            "prov:value": fact.get("evidence_quote") or "",
        },
        "eemv:extractionSource": fact.get("source") or "llm",
    }


def main() -> None:
    facts = load_target_facts()
    doc = {
        "@context": {
            "sosa": "http://www.w3.org/ns/sosa/",
            "ssn": "http://www.w3.org/ns/ssn/",
            "time": "http://www.w3.org/2006/time#",
            "qb": "http://purl.org/linked-data/cube#",
            "prov": "http://www.w3.org/ns/prov#",
            "qudt": "http://qudt.org/schema/qudt/",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "xsd": "http://www.w3.org/2001/XMLSchema#",
            "eemv": "https://w3id.org/eemv/vocab#",
        },
        "@graph": [fact_to_jsonld_nodes(f) for f in facts],
    }
    OUT_JSONLD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSONLD.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(facts)} EEMV records to {OUT_JSONLD}")


if __name__ == "__main__":
    main()

