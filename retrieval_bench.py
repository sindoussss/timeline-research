"""Retrieval test: does searching the lab's library find the paper a physicist would expect?

Each case is a short search phrase, written the way the journal and the scout write them (often with an
abbreviation, an author's name or other words than the paper's title), and the paper or papers that answer
it, by identifier. The test reports how often a right paper lands in the top 10 (what the writers see), in
the top 50 (what a reranker could still fix), and the mean reciprocal rank.

Cases whose papers are not in the library are reported as missing, not as failures of ranking.
Run it against the live library with:  python retrieval_bench.py --data-dir <lab data folder>
"""
import argparse
import json
import sqlite3
from pathlib import Path

# (search phrase, identifiers of papers that answer it, kind). Kinds: "words" shares the title's words;
# "paraphrase" uses other words, abbreviations or authors' names.
CASES = (
    ("chronology protection", ["10.1103/physrevd.46.603"], "words"),
    ("Hawking time machines forbidden by vacuum polarization", ["10.1103/physrevd.46.603"], "paraphrase"),
    ("QEI bounds on wormhole throat size", ["10.1103/physrevd.53.5496"], "paraphrase"),
    ("Ford Roman quantum inequality wormhole", ["10.1103/physrevd.53.5496"], "paraphrase"),
    ("Morris Thorne Yurtsever wormhole time machine", ["10.1103/physrevlett.61.1446"], "paraphrase"),
    ("converting a wormhole into a time machine", ["10.1103/physrevlett.61.1446"], "paraphrase"),
    ("time machines weak energy condition", ["10.1103/physrevlett.61.1446"], "words"),
    ("Gott cosmic string time machine energy", ["10.1103/physrevd.50.6190"], "paraphrase"),
    ("tachyonic total momentum of two moving cosmic strings", ["10.1103/physrevd.50.6190"], "paraphrase"),
    ("faster than light particles and causality", ["10.1038/226194b0"], "paraphrase"),
    ("ANEC in quantum field theory", ["10.1103/physrevd.52.r564", "10.1103/physrevd.92.124009"], "paraphrase"),
    ("proof of averaged null energy condition with a null projected quantum inequality",
     ["10.1103/physrevd.92.124009"], "words"),
    ("violation of a quantum energy inequality counterexample", ["arxiv:gr-qc/0409007"], "paraphrase"),
    ("warp drive without negative energy", ["10.1088/1361-6382/abdf6e", "10.14738/aivp.123.17054"], "paraphrase"),
    ("Alcubierre metric with positive energy density", ["10.14738/aivp.123.17054"], "words"),
    ("Goedel universe chronology holography", ["10.1103/physrevd.67.106003"], "paraphrase"),
    ("review of CTCs from Godel to chronology protection", ["10.3390/universe7010012"], "paraphrase"),
    ("Casimir energy supporting a wormhole", ["10.1088/1361-6382/aebade"], "paraphrase"),
    ("testing no-signaling with a PT symmetric quantum system", ["10.1038/nphoton.2016.144"], "paraphrase"),
    ("computational power of post-selected CTCs", ["10.1007/s10701-011-9601-0"], "paraphrase"),
    ("P-CTC teleportation time travel", ["10.1103/physrevd.84.025007"], "paraphrase"),
    ("Deutsch CTC model density matrix consistency", ["arxiv:1110.6361"], "words"),
    ("parallel cosmic strings closed timelike curves", ["10.1007/bf00772618"], "words"),
    ("wormholes for interstellar travel teaching general relativity", ["10.1119/1.15620"], "words"),
    ("Morris Thorne 1988 traversable wormhole", ["10.1119/1.15620", "10.1103/physrevlett.61.1446"], "paraphrase"),
    ("ion storage ring test of special relativity time dilation", ["10.1103/physrevlett.113.120405"], "paraphrase"),
    ("Ives-Stilwell lithium ions", ["10.1103/physrevlett.113.120405"], "paraphrase"),
    ("Hafele Keating flying atomic clocks", ["10.1126/science.177.4044.168"], "paraphrase"),
    ("cosmic ray muon lifetime dilation", ["10.1119/1.16841"], "paraphrase"),
    ("photon rocket mass ratio limits", ["10.1016/j.actaastro.2017.03.011"], "paraphrase"),
    ("laser beam riding light sail stability", ["10.3847/2041-8213/aa619b"], "words"),
    ("communication capacity through noisy closed timelike curves", ["10.1103/znyd-npk5"], "paraphrase"),
    ("Novikov self-consistency principle least action", ["10.1142/s021827189600028x"], "paraphrase"),
    ("CTCs and superluminal signalling", ["10.1103/physreva.89.022311"], "paraphrase"),
    ("retrocausal model of Bell experiments with time dilation", ["10.1098/rspa.2019.0546"], "paraphrase"),
    ("negative energy seen by accelerated observers", ["10.1103/physrevd.87.085001"], "words"),
    ("gravitational redshift with eccentric GPS satellites", ["10.1016/j.heliyon.2023.e13178"], "words"),
    ("grandfather paradox and entangled timelines", ["10.3390/e28121300", "arxiv:2303.07635"], "paraphrase"),
    ("quantum clocks advanced by postselection", ["arxiv:2611.12609"], "paraphrase"),
    ("frequency resolved quantum inequality throat scale", ["10.5281/zenodo.23460242"], "words"),
)


def evaluate(rank, papers, cases=CASES):
    """rank(query, papers, limit) -> ranked records with "id". Returns the scores and one row per case."""
    import re

    # One paper often has several records (arXiv, journal DOI, a reprint) whose titles differ only in
    # punctuation; search shows one of them, so any version of a target paper counts as finding it.
    same_title = lambda title: tuple(re.findall(r"[^\W_]+", str(title).casefold()))
    titles = {paper.get("id"): same_title(paper.get("title")) for paper in papers}
    rows = []
    for query, targets, kind in cases:
        wanted = [target for target in targets if target in titles]
        if not wanted:
            rows.append({"query": query, "kind": kind, "rank": None, "missing": True})
            continue
        wanted_titles = {titles[target] for target in wanted}
        ranked = rank(query, papers, 50)
        position = next((index + 1 for index, record in enumerate(ranked)
                         if record["id"] in wanted or same_title(record.get("title")) in wanted_titles), None)
        rows.append({"query": query, "kind": kind, "rank": position, "missing": False})
    scored = [row for row in rows if not row["missing"]]

    def share(test, kind=None):
        group = [row for row in scored if kind is None or row["kind"] == kind]
        return round(sum(1 for row in group if test(row)) / max(1, len(group)), 3)

    top10 = lambda row: row["rank"] is not None and row["rank"] <= 10
    summary = {
        "cases": len(scored), "missing": len(rows) - len(scored),
        "top10": share(top10), "top50": share(lambda row: row["rank"] is not None),
        "mrr": round(sum(1 / row["rank"] for row in scored if row["rank"]) / max(1, len(scored)), 3),
        "top10_words": share(top10, "words"), "top10_paraphrase": share(top10, "paraphrase"),
    }
    return summary, rows


def load_library(data_dir):
    with sqlite3.connect(f"file:{Path(data_dir) / 'lab.sqlite3'}?mode=ro", uri=True) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT json FROM papers")]


def main():
    import papers

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--show", action="store_true", help="list every case and its rank")
    args = parser.parse_args()
    from retrieval_holdout import HOLDOUT

    library = load_library(args.data_dir)
    for name, cases in (("tuning", CASES), ("held-out", HOLDOUT)):
        summary, rows = evaluate(papers.rank_papers, library, cases)
        if args.show:
            for row in rows:
                rank = "missing" if row["missing"] else (row["rank"] or "-")
                print(f"{str(rank):>8}  {row['kind']:<10}  {row['query']}")
        print(name, json.dumps(summary))


if __name__ == "__main__":
    main()
