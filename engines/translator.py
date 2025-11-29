import os
import json
import re
from transformers import MarianMTModel, MarianTokenizer
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import torch

# directory setting
THIS_DIR = os.path.dirname(__file__)  # .../Chatbot/engines
BASE_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))  # .../Chatbot

KO_EN_MODEL_DIR = os.path.join(BASE_DIR, "fine_tuning", "opus_mt_ko_en_medical_small")
EN_KO_MODEL_DIR = os.path.join(BASE_DIR, "fine_tuning", "m2m100_en_ko_medical_manual")

EN_ZH_MODEL_DIR = os.path.join(BASE_DIR, "fine_tuning", "opus_mt_en_zh")

class translator:
    def __init__(self):
        # --- MarianMT (ko → en) ---
        # auto download when start (cache)
        self.MODEL_NAME_MAP = {
            # ('ko', 'en'): "Helsinki-NLP/opus-mt-ko-en",
            ('ko', 'en'): KO_EN_MODEL_DIR,
            ('zh', 'en'): "Helsinki-NLP/opus-mt-zh-en",
            # ('en', 'ko'): "facebook/m2m100_418M",
            ('en', 'ko'): EN_KO_MODEL_DIR,
            ('en', 'zh'): EN_ZH_MODEL_DIR
        }
        # self.MODEL_NAME = "Helsinki-NLP/opus-mt-ko-en"
        # self.tokenizer = MarianTokenizer.from_pretrained(self.MODEL_NAME)
        # self.model = MarianMTModel.from_pretrained(self.MODEL_NAME)

        self.tokenizers = {}
        self.models = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for (lang_from, lang_to), MODEL_NAME in self.MODEL_NAME_MAP.items():
            if (lang_from, lang_to) == ('en', 'ko'):
                self.tokenizers[(lang_from, lang_to)] = M2M100Tokenizer.from_pretrained(MODEL_NAME)
                self.models[(lang_from, lang_to)] = M2M100ForConditionalGeneration.from_pretrained(
                    MODEL_NAME, low_cpu_mem_usage=True
                )
                self.models[(lang_from, lang_to)].to(self.device).eval()
            else:
                self.tokenizers[(lang_from, lang_to)] = MarianTokenizer.from_pretrained(MODEL_NAME)
                self.models[(lang_from, lang_to)] = MarianMTModel.from_pretrained(MODEL_NAME)
                self.models[(lang_from, lang_to)].to(self.device).eval()
            # print(lang_from, lang_to, MODEL_NAME)

        # load medical lexicon
        self.medical_lexicon = self._load_medical_lexicon(top_k=500)

        return

    # -----------------------------
    # 1) load medical lexicon
    # -----------------------------
    def _load_medical_lexicon(self, path: str | None = None, top_k: int | None = None) -> dict:
        """
        medical_lexicon_en_ko.json을 읽어서
        { "hypertension": "고혈압", ... } 형태의 dict로 변환.
        """
        if path is None:
            # path setting based on location of translator.py
            base_dir = os.path.dirname(__file__)
            path = os.path.join(base_dir, "../fine_tuning/medical_lexicon_en_ko.json")

        if not os.path.exists(path):
            print(f"[translator] medical lexicon not found. Starts without lexicon: {path}")
            return {}

        try:
            with open(path, "r", encoding="utf-8") as f:
                entries = json.load(f)
        except Exception as e:
            print(f"[translator] fail to load medical lexicon: {e}")
            return {}

        # use top_k words
        if top_k is not None:
            entries = entries[:top_k]

        mapping: dict[str, str] = {}
        for item in entries:
            en = item.get("en")
            ko = item.get("ko")
            if not en or not ko:
                continue
            mapping[en.lower()] = ko

        print(f"[translator] load medical lexicon completed: {len(mapping)} entries")
        return mapping

    # -----------------------------
    # 2) apply to en→ko translation results
    # -----------------------------
    def _enforce_medical_terms(self, src_en: str, ko_translation: str) -> str:
        """
        - src_en: original English sentence
        - ko_translation: en->ko translation result
        - self.medical_lexicon: { "hypertension": "고혈압", ... }

        if medical terms are in src sentence and translation result has that term too,
        replace that English term into Korean term.
        """
        if not self.medical_lexicon:
            return ko_translation

        out = ko_translation
        lowered_src = src_en.lower()

        for en_term, ko_term in self.medical_lexicon.items():
            # if original English sentence doesn't have term -> skip
            if en_term not in lowered_src:
                continue

            # if translation result already has ko_term, skip
            if ko_term in out:
                continue

            # if translation result has en_term, replace it.
            pattern = re.compile(re.escape(en_term), re.IGNORECASE)
            if pattern.search(out):
                out = pattern.sub(ko_term, out)

        return out

    def translate_zh_to_en(self, text: str) -> str:
        model = self.models[('zh', 'en')]
        tokenizer = self.tokenizers[('zh', 'en')]

        inputs = tokenizer([text],
                           return_tensors="pt",
                           padding=True,
                           truncation=True,
                           max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                num_beams=4,
                max_new_tokens=256,
                length_penalty=1.0,
                early_stopping=True
            )
        return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def translate_en_to_zh(self, text: str) -> str:
        model = self.models[('en', 'zh')]
        tokenizer = self.tokenizers[('en', 'zh')]

        # 짧은 입력에선 길이를 너무 크게 열지 않기
        max_new = 64 if len(text) <= 50 else 128

        inputs = tokenizer([text],
                           return_tensors="pt",
                           padding=True,
                           truncation=True,
                           max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        # with torch.no_grad():
        #     generated = model.generate(
        #         **inputs,
        #         num_beams=4,
        #         max_new_tokens=256,
        #         length_penalty=1.0,
        #         early_stopping=True
        #     )

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                num_beams=4,  # 필요시 2로 더 가볍게
                max_new_tokens=max_new,  # 32~96 권장
                no_repeat_ngram_size=3,  # n-gram 반복 금지
                repetition_penalty=1.15,  # 반복 패널티
                length_penalty=1.0,  # 너무 길어지지 않게
                early_stopping=True
            )

        out = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        return out.strip()

    def translate_ko_to_en(self, text: str) -> str:
        model = self.models[('ko', 'en')]
        tokenizer = self.tokenizers[('ko', 'en')]

        inputs = tokenizer([text],
                           return_tensors="pt",
                           padding=True,
                           truncation=True,
                           max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                num_beams=4,
                max_new_tokens=256,
                length_penalty=1.0,
                early_stopping=True
            )
        return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    # en -> ko : M2M100
    # slighly different from other models
    def translate_en_to_ko(self, text: str) -> str:
        model = self.models[('en', 'ko')]
        tokenizer = self.tokenizers[('en', 'ko')]
        tokenizer.src_lang = "en"

        enc = tokenizer(text, return_tensors="pt").to(self.device)
        bos_id = tokenizer.get_lang_id("ko")
        with torch.no_grad():
            out = model.generate(
                **enc,
                forced_bos_token_id=bos_id,
                num_beams=4,  # 더 빠르게: 1~4
                max_new_tokens=96,  # 문장이 짧으면 64~96
                early_stopping=True
            )

        return tokenizer.batch_decode(out, skip_special_tokens=True)[0]


    def detect_language(self, text):
        return 'zh'
        # return 'en'
        # return 'ko'

    def translate(self, text, src=None, tgt=None):
        # lang_from = self.detect_language(text)
        # lang_from, lang_to = 'ko', 'zh'
        if(src == None):
            return 'source language not detected'
        if(tgt == None):
            return 'target language not detected'

        lang_from, lang_to = src, tgt

        result = ''
        match (lang_from, lang_to):
            case ('ko', 'en'):
                result = self.translate_ko_to_en(text)
            case ('en', 'ko'):
                result = self.translate_en_to_ko(text)
            case ('zh', 'en'):
                result = self.translate_zh_to_en(text)
            case ('en', 'zh'):
                result = self.translate_en_to_zh(text)
            case ('ko', 'zh'):
                result = self.translate_ko_to_en(text)
                result = result.replace('.', '')
                result = self.translate_en_to_zh(result)
            case ('zh', 'ko'):
                result = self.translate_zh_to_en(text)
                result = result.replace('.', '')
                result = self.translate_en_to_ko(result)
        return result


