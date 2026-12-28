"""Select an mtsamples-focused subset of the local graph that fits Neo4j Aura Free.

Reads the local Neo4j (read-only) and writes demo_graph/{notes,mentions}.csv.
Run from the repo root: python backend/build_demo_graph.py
"""
import collections, csv, math, os, re
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from neo4j import GraphDatabase

MAX_RELS = 340_000      # Aura Free allows 400k; the rest is headroom for uploads
NOTES_PER_TERM = 4
ENTS_PER_NOTE = 35
CANDIDATES = 120
GROUPS = {
    "Disease_disorder": "Diagnoses", "Sign_symptom": "Findings", "Medication": "Medications",
    "Therapeutic_procedure": "Procedures", "Diagnostic_procedure": "Tests",
    "Biological_structure": "Anatomy",
}
# Measurements and time phrases ("one dose", "year - old") only waste the relationship budget.
SKIP = {"Time", "Duration", "Date", "Age", "Dosage", "Distance", "Volume", "Lab_value", "Frequency", "Quantitative_concept"}
STOP = set("""a an and or of in on at to for the is was are be been by as with without from no not has have had
he she his her they it its this that these those all any some other than then there here who which when
out up down over under after before during between left right upper lower mild moderate severe large small
normal abnormal negative positive low high open close changes change disease disorder syndrome failure loss
above below secondary evidence history status patient time day days week weeks year years old new acute
chronic body cell repair valve spinal vascular blood pressure iii well noted seen done given also may more
one two three four five male female none plan exam review system care past present use used following does did symptoms diagnostic physical height weight""".split())
SHORT_OK = set("cad mi uti dvt tia cva gerd copd chf afib pain mass cyst rash gout asthma".split())


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def ngrams(text):
    w = text.split()
    return {" ".join(w[i:i + n]) for n in range(1, 6) for i in range(len(w) - n + 1)}


def clean(key):
    words = key.split()
    if not words or words[0] in STOP and len(words) == 1 or key.replace(" ", "").isdigit():
        return False
    if words[0] in {"and", "or", "of", "the", "to", "in", "with"} or words[-1] in {"and", "or", "of", "the", "to", "in", "with"}:
        return False
    return len(key) >= 4 or key in SHORT_OK


def main():
    load_dotenv()
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                                  auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
    rows = list(csv.DictReader(open("mtsamples.csv")))
    seen, dx = collections.Counter(), collections.Counter()
    heading = r"(?:DIAGNOS[EI]S|IMPRESSION|ASSESSMENT|CHIEF COMPLAINT)[A-Z ]*:,?(.{0,300}?)(?=,[A-Z][A-Z /]{3,}:|$)"
    for r in rows:
        seen.update(ngrams(norm(" ".join([r["transcription"], r["description"], r["keywords"], r["sample_name"]]))))
        found = [ngrams(norm(s)) for s in re.findall(heading, r["transcription"])]
        if found:
            dx.update(set().union(*found))

    with driver.session() as s:
        ents = s.run("MATCH (e:MedicalEntity) "
                     "RETURN e.name AS n, coalesce(e.category, 'Other') AS c, COUNT { (e)<-[:MENTIONS]-() } AS d").data()

    vocab, targets = {}, {}
    for e in ents:
        key = norm(e["n"])
        if key in seen and clean(key) and e["n"][0].isalnum() and e["n"][-1].isalnum() and e["c"] not in SKIP:
            idf = math.log(2_700_000 / (e["d"] + 1))
            vocab[e["n"]] = (key, e["c"], idf)
            condition = e["c"] in ("Disease_disorder", "Sign_symptom")
            if (condition and (dx[key] >= 1 or seen[key] >= 2)) or (" " in key and (dx[key] >= 1 or seen[key] >= 2)):
                targets[e["n"]] = 3 * dx[key] + seen[key]
            elif e["c"] not in GROUPS:
                del vocab[e["n"]]
    order = sorted(targets, key=lambda n: (vocab[n][1] not in ("Disease_disorder", "Sign_symptom"), -targets[n], n))
    print(f"vocabulary {len(vocab)}, target conditions {len(order)}")

    def candidates(term):
        q = ("MATCH (e:MedicalEntity {name: $t})<-[:MENTIONS]-(n:ClinicalNote) %s WITH n LIMIT $k "
             "MATCH (p:Patient)-[:HAS_NOTE]->(n)-[:MENTIONS]->(x) "
             "RETURN elementId(n) AS note, elementId(p) AS pat, p.id AS subject, n.type AS type, collect(x.name) AS names")
        with driver.session() as s:
            found = s.run(q % "WHERE n.type = 'Discharge'", t=term, k=CANDIDATES).data()
            if len(found) < NOTES_PER_TERM:
                found = s.run(q % "", t=term, k=CANDIDATES).data()
        for c in found:
            c["names"] = [x for x in c["names"] if x in vocab]
            c["score"] = sum(vocab[x][2] for x in c["names"])
        best, pats = [], set()
        for c in sorted(found, key=lambda c: (-c["score"], c["note"])):
            if c["pat"] not in pats:
                best.append(c)
                pats.add(c["pat"])
            if len(best) == NOTES_PER_TERM:
                break
        return best

    with ThreadPoolExecutor(8) as pool:
        per_term = dict(zip(order, pool.map(candidates, order)))

    notes, rels = {}, 0
    # Round robin, so every condition gets one note before any gets a second.
    for rank in range(NOTES_PER_TERM):
        for term in order:
            if rank >= len(per_term[term]):
                continue
            c = per_term[term][rank]
            if c["note"] in notes:
                kept = notes[c["note"]]["names"]
                if term not in kept and rels < MAX_RELS:
                    kept.append(term)
                    rels += 1
                continue
            kept = sorted(c["names"], key=lambda x: (x != term, -targets.get(x, 0)))[:ENTS_PER_NOTE]
            if rels + len(kept) + 1 > MAX_RELS:
                continue
            notes[c["note"]] = {"pat": c["pat"], "subject": c["subject"], "type": c["type"], "names": kept}
            rels += len(kept) + 1

    pat_ids = {}
    os.makedirs("demo_graph", exist_ok=True)
    with open("demo_graph/notes.csv", "w") as nf, open("demo_graph/mentions.csv", "w") as mf:
        nw, mw = csv.writer(nf), csv.writer(mf)
        nw.writerow(["patient_id", "note_id", "type", "description"])
        mw.writerow(["note_id", "name", "category"])
        for i, note in enumerate(notes.values()):
            pid = pat_ids.setdefault(note["pat"], f"demo-p{len(pat_ids):05d}")
            nid = f"demo-n{i:05d}"
            parts = []
            other = [x.lower() for x in note["names"] if vocab[x][1] not in GROUPS][:8]
            if other:
                parts.append(f"Terms: {', '.join(other)}")
            for cat, title in GROUPS.items():
                if cat == "Biological_structure":
                    continue
                names = [x.lower() for x in note["names"] if vocab[x][1] == cat][:8]
                if names:
                    parts.append(f"{title}: {', '.join(names)}")
            nw.writerow([pid, nid, note["type"], f"[{note['type']}] " + "; ".join(parts)])
            mw.writerows([nid, x, vocab[x][1]] for x in note["names"])
    # Local only (demo_graph/ is gitignored): lets add_demographics.py find each patient's source notes.
    with open("demo_graph/id_map.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "subject_id"])
        subjects = {n["pat"]: n["subject"] for n in notes.values()}
        w.writerows([demo, subjects[pat]] for pat, demo in pat_ids.items())
    used = {x for n in notes.values() for x in n["names"]}
    total_nodes = len(pat_ids) + len(notes) + len(used)
    print(f"patients {len(pat_ids)}, notes {len(notes)}, entities {len(used)}")
    print(f"TOTAL nodes {total_nodes}, relationships {rels}")
    print(f"targets present {sum(t in used for t in order)}/{len(order)}")
    driver.close()


if __name__ == "__main__":
    main()
