# -*- coding: utf-8 -*-
"""
Retrieval eval for Socrateel: labeled question -> expected source, hit@k.

No API key needed: this only measures the retrieval pipeline, not the LLM.
Run:
    python eval_retrieval.py

Why this exists: the debate persona will keep getting prompt iterations,
and prompts are easy to cargo-cult. This harness pins the retrieval layer
down so persona changes can't silently regress the pipeline. As the corpus
grows from the bundled cheat-sheet to full-length books, this is the number
that stays honest.
"""

import bot

# (query, expected marker) -- expected marker must appear in the
# retrieved chunk's text for the query to count as a hit.
EVAL_SET = [
    ("自由是不是越多越好", "论自由"),
    ("人性本恶所以需要法律", "荀子"),
    ("政府为什么要分权制衡", "联邦党人文集"),
    ("计划经济为什么会失败", "通往奴役之路"),
    ("什么是社会正义", "正义论"),
    ("如果没有国家会怎样", "利维坦"),
    ("君主应该怎么统治", "君主论"),
    ("民族这个概念是怎么来的", "想象的共同体"),
    ("国家为什么有的富有的穷", "国家为什么会失败"),
    ("民为贵是什么思想", "孟子"),
    ("法和势哪个更重要", "韩非子"),
    ("不平等什么时候是正当的", "正义论"),
]


def main():
    index = bot.load_index()
    n = len(EVAL_SET)
    for k in (1, 3):
        hits = 0
        misses = []
        for query, expected in EVAL_SET:
            got = bot.retrieve(index, query, top_k=k)
            if any(expected in d["text"] or expected in d["source"] for d in got):
                hits += 1
            else:
                misses.append(query)
        print(f"hit@{k}: {hits}/{n} = {hits / n:.0%}")
        for m in misses:
            print(f"  miss: {m}")


if __name__ == "__main__":
    main()
