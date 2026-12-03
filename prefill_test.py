"""Time-to-first-token test for the chat engine (prefill speed), short and long prompts.
Usage: LES_NATIVE_LIB=les_native4.dylib LES_PREFILL_PREFETCH=1 python3 prefill_test.py <model_dir> <budget_gb>"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat"))
import chat_server as C

model_dir, budget = sys.argv[1], float(sys.argv[2])
eng = C.Engine(model_dir, budget, 0, 8, 32)
long_text = ("Ниже приведён фрагмент технического отчёта. " +
             "Система хранит веса модели на SSD и подгружает эксперты по мере необходимости, "
             "используя предсказание маршрутизации следующего слоя и кеш по слоям. " * 40)
for name, msg in (("short", "Привет! Как дела?"), ("long", long_text + "\nКратко перескажи суть в двух предложениях.")):
    eng.cache = None  # no history reuse: measure a cold prompt
    evs = []
    eng.generate([{"role": "user", "content": msg}], 24, 0.0, 0.0, False, evs.append)
    st = [e for e in evs if e["type"] == "start"][0]; dn = [e for e in evs if e["type"] == "done"][0]
    print(f"{name}: prompt {st['prompt_tokens']} tok, prefill {st['prefill_s']} s, "
          f"decode {dn['decode_tok_s']} tok/s, SSD {dn['GB_from_SSD']} GB", flush=True)
