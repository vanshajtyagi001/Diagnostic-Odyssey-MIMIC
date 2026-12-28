"""Load demo_graph/*.csv into the database named by NEO4J_URI (meant for Aura Free).

  NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io NEO4J_USER=neo4j NEO4J_PASSWORD=... \
  python backend/load_demo_graph.py
"""
import csv, os

from neo4j import GraphDatabase


def main():
    uri = os.environ["NEO4J_URI"]
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    notes = list(csv.DictReader(open("demo_graph/notes.csv")))
    mentions = list(csv.DictReader(open("demo_graph/mentions.csv")))
    with GraphDatabase.driver(uri, auth=auth) as driver:
        def run(query, rows=None):
            for i in range(0, len(rows or [0]), 2000):
                driver.execute_query(query, rows=(rows or [])[i:i + 2000])

        for label, key in [("Patient", "id"), ("ClinicalNote", "id"), ("MedicalEntity", "name")]:
            run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (x:{label}) REQUIRE x.{key} IS UNIQUE")
        run("CREATE FULLTEXT INDEX medical_entity_name_ft IF NOT EXISTS FOR (e:MedicalEntity) ON EACH [e.name]")
        run("""UNWIND $rows AS r
               MERGE (p:Patient {id: r.patient_id})
               MERGE (n:ClinicalNote {id: r.note_id}) SET n.type = r.type, n.description = r.description
               MERGE (p)-[:HAS_NOTE]->(n)""", notes)
        print("notes loaded")
        entities = list({m["name"]: m for m in mentions}.values())
        run("UNWIND $rows AS r MERGE (e:MedicalEntity {name: r.name}) SET e.category = r.category", entities)
        print("entities loaded")
        run("""UNWIND $rows AS r
               MATCH (n:ClinicalNote {id: r.note_id}), (e:MedicalEntity {name: r.name})
               MERGE (n)-[:MENTIONS]->(e)""", mentions)
        res = driver.execute_query("MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS rels")
        print(res.records[0].data())


if __name__ == "__main__":
    main()
