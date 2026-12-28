"""Add gender to the demo patients, read from the local MIMIC-IV discharge summaries.

Needs demo_graph/id_map.csv (written by build_demo_graph.py). Sets Patient.gender in the database named by NEO4J_URI, and prefixes note descriptions.
Age is not included: the note files redact it ("___ year old").

  python backend/add_demographics.py           # report coverage only
  python backend/add_demographics.py --write   # also update the database
"""
import csv, gzip, os, re, sys

from neo4j import GraphDatabase

SEX = re.compile(r"\bsex:\s*([mf])\b", re.I)

def main():
    csv.field_size_limit(sys.maxsize)
    ids = {r["subject_id"]: r["patient_id"] for r in csv.DictReader(open("demo_graph/id_map.csv"))}
    genders = {}
    with gzip.open("citi data/note/discharge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            pid = ids.get(row["subject_id"])
            sex = pid and SEX.search(row["text"][:600])
            if sex:
                genders[pid] = sex.group(1).upper()

    rows = [{"id": pid, "gender": genders.get(pid)} for pid in ids.values()]
    print(f"patients {len(rows)}, with gender {len(genders)}")
    if "--write" not in sys.argv:
        return

    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.environ["NEO4J_URI"], auth=auth) as driver:
        for i in range(0, len(rows), 2000):
            driver.execute_query(
                """UNWIND $rows AS r MATCH (p:Patient {id: r.id}) SET p.gender = r.gender
                   WITH p, r WHERE r.gender IS NOT NULL
                   MATCH (p)-[:HAS_NOTE]->(n:ClinicalNote) WHERE NOT n.description STARTS WITH '('
                   SET n.description = '(' + r.gender + ') ' + n.description""", rows=rows[i:i + 2000])
        print(driver.execute_query("MATCH (p:Patient) RETURN count(p.gender) AS gender").records[0].data())


if __name__ == "__main__":
    main()
