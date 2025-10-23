#%%
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "facebook/m2m100_418M"

tok = M2M100Tokenizer.from_pretrained(MODEL)
mdl = M2M100ForConditionalGeneration.from_pretrained(
    MODEL, low_cpu_mem_usage=True
).to(DEVICE).eval()

# (선택) CPU면 선형층만 동적 INT8 양자화 → 메모리↓ 약간, 속도↑ 약간
# if DEVICE == "cpu":
#     mdl = torch.quantization.quantize_dynamic(
#         mdl, {torch.nn.Linear}, dtype=torch.qint8
#     )

torch.set_num_threads(4)        # CPU 스레드 제한/최적
NUM_BEAMS = 2                   # 1~2로 낮추면 체감 빨라짐
MAX_NEW_TOKENS = 64             # 64~96로 줄이면 충분

def en2ko(text: str) -> str:
    tok.src_lang = "en"
    enc = tok(text, return_tensors="pt").to(DEVICE)
    bos_id = tok.get_lang_id("ko")
    with torch.no_grad():
        out = mdl.generate(
            **enc,
            forced_bos_token_id=bos_id,
            num_beams=4,          # 더 빠르게: 1~4
            max_new_tokens=96,    # 문장이 짧으면 64~96
            early_stopping=True
        )
    return tok.batch_decode(out, skip_special_tokens=True)[0]

print(en2ko("Hi, translation is so weird. and, How are you? my exam grade is low."))