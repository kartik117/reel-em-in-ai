"""Regenerates .github/assets/architecture.png.

Not part of the app -- a one-off documentation tool. Run with:
    pip install diagrams && python scripts/architecture_diagram.py
(requires graphviz: `brew install graphviz` / `apt install graphviz`)
"""

from diagrams import Cluster, Diagram, Edge
from diagrams.onprem.client import Client
from diagrams.onprem.database import Neo4J
from diagrams.programming.language import Python

graph_attr = {"fontsize": "14", "bgcolor": "white", "pad": "0.4", "nodesep": "0.7", "ranksep": "1.0"}

with Diagram(
    "Reel 'em In AI Architecture",
    filename=".github/assets/architecture",
    show=False,
    direction="LR",
    graph_attr=graph_attr,
):
    with Cluster("Ingest (one-time)"):
        pdfs = Client("5 real state PDFs\n(WA, OR, CA, ID, MT)")
        parser = Python("pdfplumber\n(extract + chunk)")
        extraction = Python("species + waterbody\n(gazetteer + regex)")
        ingest = Python("ingest\n(one-shot)")
        pdfs >> parser >> extraction >> ingest

    chroma = Python("chroma\n(dense, local ONNX\nembedding)")
    neo4j = Neo4J("neo4j\n(State/Species/\nWaterBody/Chunk)")

    with Cluster("Query (per request)"):
        client = Client("client")
        api = Python("api\n(FastAPI)")
        bm25 = Python("bm25\n(in-memory,\nrebuilt at startup)")
        client >> Edge(label="POST /ask") >> api

    ingest >> Edge(label="embeddings") >> chroma
    ingest >> Edge(label="graph writes") >> neo4j

    api >> Edge(style="dashed", label="hybrid (RRF)") >> bm25
    api >> Edge(style="dashed", label="hybrid (RRF)") >> chroma
    api >> Edge(style="dashed", label="graph augmentation") >> neo4j
