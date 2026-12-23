<div align="center">

# Socrateel · 苏格拉铁

**A political-philosophy debate sparring bot — RAG over the classics, steelman-first.**

`Python 3.9+` · `zero-dependency retrieval` · `streaming` · `MIT`

</div>

---

## The problem

Political arguments online go nowhere — not because people lack information, but because they argue past each other. Most debates quietly collapse into one of five unresolved types — **facts, definitions, values, logical fallacies, or is/ought confusion** — and the participants rarely notice which one they're stuck in.

Socrateel makes that visible. Before every rebuttal it:

1. **Steelmans** your argument into its strongest form (beating the weak version doesn't count),
2. **Classifies the disagreement** into one of the five types,
3. **Names the fallacy** if one is present (straw man, slippery slope, appeal to motive...),
4. **Cites the relevant classic** — from Plato's *Republic* to Han Feizi — with source and camp labels,
5. Then argues back, under explicit anti-sycophancy rules: no polite agreement when you're wrong.

## How it works

```
   books/*.txt                     any OpenAI-compatible LLM
       │                                       ▲
       ▼                                       │ streamed rebuttal
┌───────────────────────┐      ┌────────────────┴─────────────────┐
│ chunking: ~800 chars, │      │ persona: system_prompt.md        │
│ paragraph-aware      │      │ steelman → classify → cite →      │
│ retrieval: char-bigram│────►│ rebut; anti-sycophancy + cross-  │
│ TF-IDF (zh + en)     │ top-k│ camp citation + 13-fallacy list   │
└───────────────────────┘      └──────────────────────────────────┘
```

## Design decisions

**1. Zero-dependency retrieval.** Char-bigram TF-IDF instead of an embedding API: the corpus ships with the repo, indexes offline with no key, and the whole retrieval layer is one swappable function (`bot.retrieve`). At this corpus size, the quality gap doesn't justify a vector database plus an API key in the critical path.

**2. Retrieval before personality.** The debate persona lives in plain-text [`system_prompt.md`](system_prompt.md) — editable, versioned, and portable (paste it into Coze / Dify / any agent platform and it works unchanged). The product is the prompt plus the corpus; the code is plumbing.

**3. Evals on the pipeline.** [`eval_retrieval.py`](eval_retrieval.py) measures hit@k against a labeled question set, with no API key needed. Prompts get iterated constantly; this harness keeps the retrieval layer from silently regressing.

## Measured results

`python eval_retrieval.py` on a fresh clone (no API key required):

| Metric | Score |
|---|---|
| hit@1 | **67%** (8/12) |
| hit@3 | **75%** (9/12) |

Honest read: the bundled corpus is a single cheat-sheet of 28 classics compressed into 4 chunks, so retrieval granularity is coarse — queries like「自由是不是越多越好」rank the right chunk 4th of 4. Shipping the number anyway means the next corpus change (full-length public-domain texts, finer chunks) has a baseline to beat, and the embedding upgrade has a control group.

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/socrateel.git
cd socrateel
pip install -r requirements.txt

# any OpenAI-compatible endpoint (DeepSeek / OpenAI / Ollama ...)
export JZBOT_API_KEY=sk-...            # required for chat
export JZBOT_BASE_URL=https://api.deepseek.com   # default
export JZBOT_CHAT_MODEL=deepseek-chat             # default

python bot.py                          # interactive
python bot.py --ask "自由是不是越多越好"   # one-shot
python eval_retrieval.py               # retrieval eval, no key needed
```

Drop any public-domain classic as `books/<title>.txt` (see [书单.md](书单.md) for curated sources), then `python bot.py --rebuild`.

## What I'd do next

- [ ] Embedding-based retrieval — drop-in swap of `retrieve()`, rerun the eval against this baseline
- [ ] Response-quality evals — LLM-as-judge on a debate rubric (fallacy correctness, citation accuracy)
- [ ] sqlite conversation memory across sessions
- [ ] Telegram / Discord adapters

## 中文说明

**苏格拉铁**是一个政治哲学键政陪练：每轮先复述你的观点（最强版 steelman）→ 给分歧定性（事实/定义/价值/逻辑/事实价值混淆）→ 点名逻辑谬误 → 引用经典开打。检索层为零依赖 TF-IDF（中文二字组 + 英文词），知识库内置 28 部经典速查卡；完整书单与公版下载渠道见 [书单.md](书单.md)。人设 prompt（`system_prompt.md`）可整段迁移到扣子/Dify 等平台。

## Boundaries by design

Socrateel debates political *philosophy* — texts and arguments — and only that. It refuses to evaluate sitting politicians or take sides in current affairs; live-politics questions get translated back into their underlying philosophical question. The corpus is public-domain classics plus original cheat-sheet summaries written for this repo.

## License

MIT — see [LICENSE](LICENSE).
