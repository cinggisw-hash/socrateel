# -*- coding: utf-8 -*-
"""
苏格拉铁 · 键政陪练 bot 原型
政治哲学辩论陪练：经典书籍知识库(轻量RAG) + 辩论人格 system prompt

依赖（仅对话需要，建索引零依赖）:
    pip install openai

配置（环境变量）:
    JZBOT_API_KEY     API key（必填才可对话）
    JZBOT_BASE_URL    OpenAI 兼容 API 地址，默认 https://api.deepseek.com
    JZBOT_CHAT_MODEL  对话模型名，默认 deepseek-chat
    JZBOT_TOP_K       每轮检索引用条数，默认 6

用法:
    python bot.py                    # 交互对话
    python bot.py --rebuild          # books/ 加了新书后重建索引
    python bot.py --ask "自由是不是越多越好"   # 单轮问答测试

对话中命令:
    /book   查看知识库状态    /reset 清空对话    /quit 退出
"""

import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
BOOKS_DIR = BASE / "books"
PROMPT_FILE = BASE / "system_prompt.md"
INDEX_FILE = BASE / "index.json"

CHUNK_SIZE = 800
TOP_K = int(os.getenv("JZBOT_TOP_K", "6"))

API_KEY = os.getenv("JZBOT_API_KEY", "").strip()
BASE_URL = os.getenv("JZBOT_BASE_URL", "https://api.deepseek.com").strip()
CHAT_MODEL = os.getenv("JZBOT_CHAT_MODEL", "deepseek-chat").strip()

BANNER = """
=====================================================
   苏格拉铁 · 键政陪练 bot
   命令: /book 知识库 | /reset 清空 | /quit 退出
   流程: 先复述你的观点(最强版) -> 给分歧定性 -> 再开打
=====================================================
"""


def _reconfig_console():
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def tokenize(text):
    """英文按词 + 中文按二字组：语言无关的轻量分词"""
    text = text.lower()
    words = re.findall(r"[a-z0-9]+", text)
    bigrams = []
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(seg) == 1:
            bigrams.append(seg)
        else:
            bigrams.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return words + bigrams


def iter_book_files():
    if not BOOKS_DIR.exists():
        return []
    return sorted(list(BOOKS_DIR.glob("*.txt")) + list(BOOKS_DIR.glob("*.md")))


def chunk_text(text):
    """按段落合并切块，超长段落硬切，目标约 800 字/块"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf, size = [], [], 0
    for p in paras:
        while len(p) > CHUNK_SIZE:
            if buf:
                chunks.append("\n".join(buf))
                buf, size = [], 0
            chunks.append(p[:CHUNK_SIZE])
            p = p[CHUNK_SIZE // 2:]
        if buf and size + len(p) + 1 > CHUNK_SIZE:
            chunks.append("\n".join(buf))
            buf, size = [], 0
        buf.append(p)
        size += len(p) + 1
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def build_index():
    docs, df = [], Counter()
    files = iter_book_files()
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="ignore")
        for c in chunk_text(raw):
            docs.append({"source": f.name, "text": c, "tokens": tokenize(c)})
    for d in docs:
        df.update(set(d["tokens"]))
    n = max(len(docs), 1)
    for d in docs:
        tf = Counter(d.pop("tokens"))
        vec = {t: (1 + math.log(v)) * math.log(1 + (n + 1) / (df[t] + 1))
               for t, v in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        d["vec"] = {t: w / norm for t, w in vec.items()}
    index = {"docs": docs, "df": dict(df), "n": n}
    INDEX_FILE.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"[索引] {len(files)} 个文件 -> {len(docs)} 个知识块（已写入 {INDEX_FILE.name}）")
    return index


def load_index():
    if INDEX_FILE.exists():
        latest = max((f.stat().st_mtime for f in iter_book_files()), default=0.0)
        if INDEX_FILE.stat().st_mtime >= latest:
            try:
                return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            except Exception:
                pass
    return build_index()


def retrieve(index, query, top_k=TOP_K):
    """TF-IDF 余弦相似度检索，返回最相关的知识块"""
    docs, df, n = index["docs"], index["df"], index["n"]
    qtf = Counter(tokenize(query))
    if not qtf or not docs:
        return []
    qvec = {t: (1 + math.log(v)) * math.log(1 + (n + 1) / (df.get(t, 0) + 1))
            for t, v in qtf.items()}
    qnorm = math.sqrt(sum(w * w for w in qvec.values())) or 1.0
    scored = []
    for d in docs:
        s = sum(w * d["vec"].get(t, 0.0) for t, w in qvec.items()) / qnorm
        scored.append((s, d))
    scored.sort(key=lambda x: -x[0])
    return [d for s, d in scored[:top_k] if s > 0.02]


def context_block(refs):
    if not refs:
        return ""
    parts = ["[知识库检索结果：相关经典片段，按相关度排序，引用时注明出处]"]
    for i, d in enumerate(refs, 1):
        parts.append(f"{i}) 出自《{d['source']}》\n{d['text'][:600]}")
    return "\n\n".join(parts)


def stream_reply(client, index, system, history, question):
    ctx = context_block(retrieve(index, question))
    messages = [{"role": "system", "content": system}] + history[-12:]
    messages.append({"role": "user", "content": question if not ctx else question + "\n" + ctx})
    print("\n苏格拉铁> ", end="", flush=True)
    full = ""
    stream = client.chat.completions.create(
        model=CHAT_MODEL, messages=messages, stream=True, temperature=0.8)
    for part in stream:
        delta = part.choices[0].delta.content or ""
        full += delta
        print(delta, end="", flush=True)
    print()
    return full


def make_client():
    try:
        from openai import OpenAI
    except ImportError:
        print("[缺依赖] 请先执行: pip install openai")
        sys.exit(1)
    return OpenAI(api_key=API_KEY, base_url=BASE_URL)


def main():
    _reconfig_console()
    args = sys.argv[1:]

    if "--rebuild" in args:
        build_index()
        return

    if not API_KEY:
        print("[缺配置] 未检测到 JZBOT_API_KEY")
        print('  PowerShell:  $env:JZBOT_API_KEY="sk-你的key"')
        print("  CMD:         set JZBOT_API_KEY=sk-你的key")
        print("  现在可先体验纯索引模式: python bot.py --rebuild")
        return

    index = load_index()
    system = PROMPT_FILE.read_text(encoding="utf-8") if PROMPT_FILE.exists() else ""
    client = make_client()

    if "--ask" in args:
        i = args.index("--ask")
        question = " ".join(args[i + 1:]).strip()
        if question:
            stream_reply(client, index, system, [], question)
        return

    print(BANNER)
    history = []
    while True:
        try:
            q = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[再见，键政不朽]")
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            print("[再见，键政不朽]")
            break
        if q == "/reset":
            history = []
            print("[对话已清空]")
            continue
        if q == "/book":
            files = iter_book_files()
            print(f"[知识库] {len(files)} 个文件, {len(index['docs'])} 个知识块")
            print("  " + ", ".join(f.name for f in files))
            continue
        try:
            reply = stream_reply(client, index, system, history, q)
        except Exception as e:
            print(f"\n[调用失败] {e}")
            continue
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
