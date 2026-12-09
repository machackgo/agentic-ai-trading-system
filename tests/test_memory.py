import json

from trading_agent.memory import ReflectionMemory, tokenize


def test_tokenizer_strips_punctuation_and_stop_words():
    assert tokenize("AAPL, the MACD is bullish!") == ["aapl", "macd", "bullish"]


def test_empty_memory_and_bad_k():
    m = ReflectionMemory()
    assert m.retrieve("anything") == []
    m.add("aapl earnings", "lesson")
    assert m.retrieve("aapl", k=0) == []
    assert m.retrieve("the a an") == []          # only stop words


def test_top_k_by_bm25():
    m = ReflectionMemory()
    m.add("AAPL earnings beat strong guidance", "Buying on strong earnings news was profitable.")
    m.add("NVDA export restrictions bearish", "Selling before bearish news helps protect capital.")
    m.add("SPY flat low volume", "Holding in a flat market avoided fees.")
    m.add("MSFT cloud growth", "Cloud growth headlines were already priced in.")
    out = m.retrieve("AAPL earnings report bullish", k=2)
    assert out[0] == "Buying on strong earnings news was profitable."
    assert len(out) == 1                          # only documents with score > 0
    assert len(m.retrieve("nvda spy msft aapl", k=2)) == 2


def test_overlap_fallback_when_idf_not_positive():
    m = ReflectionMemory()
    m.add("aapl rsi neutral macd bullish", "r1")
    m.add("aapl rsi neutral macd bearish", "r2")
    # every query term occurs in both documents -> BM25 IDF <= 0 -> overlap ranking
    assert set(m.retrieve("aapl rsi neutral", k=2)) == {"r1", "r2"}
    assert m.retrieve("tsla", k=2) == []


def test_persistence_roundtrip(tmp_path):
    p = tmp_path / "mem.json"
    m = ReflectionMemory(str(p))
    m.add("SPY rally", "Do not chase gaps.", timestamp=1)
    assert json.loads(p.read_text())[0] == {"situation": "SPY rally", "reflection": "Do not chase gaps.",
                                            "timestamp": 1}
    assert len(ReflectionMemory(str(p))) == 1
    p.write_text("{not json")
    assert len(ReflectionMemory(str(p))) == 0
