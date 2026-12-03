"""Prompts shared by compare_engines.py and tuff_cli_bench.py."""
PROMPTS = {  # same 8 prompts as bench.py
    "explain_en": "Explain in practical terms how to design a memory hierarchy for serving mixture-of-experts "
                  "language models on a laptop: DRAM, NAND SSD, prefetching and energy.",
    "chat_ru": "Почему небо голубое? Объясни простыми словами и добавь пару интересных фактов о свете.",
    "code_py": "Write a Python function that parses a CSV file of transactions (date, amount, category), "
               "and returns monthly totals per category. Include type hints, error handling and a short test.",
    "math": "A train leaves city A at 9:00 at 80 km/h, another leaves city B, 300 km away, at 10:00 at 100 km/h "
            "towards A. When and where do they meet? Show the reasoning step by step.",
    "json_extract": "Extract all people, companies and dates from this text as JSON with keys people, companies, "
                    "dates: 'On 3 March 2025 Maria Lopez joined Northwind Labs as CTO, after eight years at "
                    "Contoso; the deal was announced by CEO Tom Becker on 10 March.'",
    "translate": "Translate to German and French, keeping the tone: 'Thanks for your patience - the update is "
                 "rolling out today and should fix the sync issue you reported last week.'",
    "creative_ru": "Напиши короткий рассказ (8-10 предложений) о маяке, который научился разговаривать с кораблями.",
    "plan": "I have 6 weeks to prepare for a half marathon, currently running 15 km per week. Give me a "
            "week-by-week plan with rest days and one sentence of rationale per week.",
}
PARA = ("Section {i}. The storage subsystem streams expert weights from the SSD into a fixed pool of slots; "
        "a lookahead router predicts the next layer's experts while the current layer computes, and a "
        "per-layer cache keeps the experts of recent tokens. Measurements are taken with page-aligned "
        "direct reads so that the operating system cache cannot hide memory. ")


def long_prompt(n_tok):  # ~68 tokens per paragraph for gpt-oss tokenizer
    k = max(1, n_tok // 68)
    return "".join(PARA.format(i=i) for i in range(k)) + \
        "\n\nQuestion: summarise the document above in three sentences and say how many sections it has."
