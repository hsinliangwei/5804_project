import json
import os
import argparse
from typing import List, Dict, Any, Set

import requests
from google.cloud import translate_v2 as google_translate
from google.oauth2 import service_account
import deepl

GOOGLE_KEY_JSON_PATH = "../apikey/google.json"
DEEPL_KEY_JSON_PATH  = "../apikey/deepl.json"


# ---------------------------
# dataset load & filter
# ---------------------------

def load_dataset_ko(path: str) -> List[Dict[str, Any]]:
    """JSON 파일에서 데이터 로드.
    최상단이 list이든 dict이든 웬만하면 리스트로 만들어서 반환."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        data = obj
    elif isinstance(obj, dict):
        # 흔한 형태: {"data": [ ... ]}
        for key in ("data", "items", "results"):
            if key in obj and isinstance(obj[key], list):
                data = obj[key]
                break
        else:
            # 값 중에 리스트가 있으면 그걸로
            for v in obj.values():
                if isinstance(v, list):
                    data = v
                    break
            else:
                # 단일 객체
                data = [obj]
    else:
        raise ValueError(f"Unexpected JSON structure: {type(obj)}")

    return data


def filter_medical(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """domain == '의학' 인 데이터만 필터링."""
    return [item for item in data if item.get("domain") == "의학"]


def load_dataset_zh(path: str) -> List[Dict[str, Any]]:
    """JSON 파일에서 데이터 로드.
    최상단이 list이든 dict이든 웬만하면 리스트로 만들어서 반환."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        data = obj
    elif isinstance(obj, dict):
        # 흔한 형태: {"data": [ ... ]}
        for key in ("data", "items", "results"):
            if key in obj and isinstance(obj[key], list):
                data = obj[key]
                break
        else:
            # 값 중에 리스트가 있으면 그걸로
            for v in obj.values():
                if isinstance(v, list):
                    data = v
                    break
            else:
                # 단일 객체
                data = [obj]
    else:
        raise ValueError(f"Unexpected JSON structure: {type(obj)}")

    return data


# ---------------------------
# Google translate client
# ---------------------------

def create_google_client(google_key_path: str | None):
    """make Google Translation v2 client.
    - google_key_path가 있으면 그 JSON으로 서비스 계정 생성
    """

    if google_key_path:
        client = google_translate.Client.from_service_account_json(google_key_path)
    else:
        if not google_key_path:
            raise ValueError("Google API key doesn't exist")

    return client


def translate_google(client, text: str, src: str, tgt: str) -> str:
    """translate with Google Cloud Translation API(v2)"""
    if not text.strip():
        return ""

    result = client.translate(
        text,
        source_language=src,
        target_language=tgt,
        format_="text",
    )
    # translation results may be returned in HTML encoding,
    # if necessarily, post-process needed
    return result["translatedText"]


# ---------------------------
# create DeepL translation client
# ---------------------------

def create_deepl_client(deepl_auth_key_path: str | None = None):
    """create DeepL Translator object.
    - read deepl api key from deepl_auth_key_path"""
    if deepl_auth_key_path:
        with open(deepl_auth_key_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            key = data["key"]

    else:
        raise ValueError("DeepL API doesn't exist ")

    translator = deepl.Translator(key)
    return translator


def translate_deepl(translator, text: str, src: str, tgt: str) -> str:
    """translate with DeepL API.
    DeepL language code uses capital words(EN, KO)."""
    if not text.strip():
        return ""

    # ko/en -> KO/EN
    src_lang = src.upper()
    tgt_lang = tgt.upper()

    result = translator.translate_text(
        text,
        source_lang=src_lang,
        target_lang=tgt_lang,
    )
    return result.text


# ---------------------------
# manage output file (JSONL, caching)
# ---------------------------

def load_existing_sns(output_path: str) -> Set[str]:
    """이미 번역된 sn 목록을 불러와서, 같은 데이터 중복 번역을 피함."""
    if not os.path.exists(output_path):
        return set()

    sns = set()
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "sn" in obj:
                    sns.add(obj["sn"])
                if "id" in obj:
                    sns.add(obj["id"])
            except json.JSONDecodeError:
                continue
    return sns


def append_result(output_path: str, record: Dict[str, Any]):
    """JSONL 파일에 한 줄 추가."""
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")


# ---------------------------
# 메인 로직
# ---------------------------

def main(param):

    input_data_path = param["input_data_path"]
    start_idx = param["start_idx"]
    end_idx = param["end_idx"]
    src_lang = param["src_lang"]
    tgt_lang = param["tgt_lang"]
    res_dir = param["res_dir"]
    use_google = param["use_google"]
    use_deepl = param["use_deepl"]



    if src_lang == tgt_lang:
        raise ValueError("src와 tgt는 달라야 합니다. (ko->en 또는 en->ko)")

    os.makedirs(res_dir, exist_ok=True)

    is_dataset_ko = False

    # 1) 데이터 로드 & 의학 도메인 필터
    if src_lang == "ko" or tgt_lang == "ko":
        data = load_dataset_ko(input_data_path)
        data_med = filter_medical(data)
        is_dataset_ko = True
    elif src_lang == "zh" or tgt_lang == "zh":
        data = load_dataset_zh(input_data_path)
        is_dataset_ko = False

    print(f"Dataset Information: ")
    if is_dataset_ko:
        print(f"Total Data: {len(data)}, Medical Domain: {len(data_med)}개")
    else:
        print(f"Medical Domain: {len(data)}개")

    # 인덱스 범위 자르기
    start = max(0, start_idx)
    if is_dataset_ko:
        end = len(data_med) if end_idx is None else min(len(data_med), end_idx)
        subset = data_med[start:end]
    else:
        end = len(data) if end_idx is None else min(len(data), end_idx)
        subset = data[start:end]

    print(f"Execute range (idx): [{start} : {end}) → {len(subset)} sentences")

    # 2) 클라이언트 준비
    google_client = None
    deepl_client = None

    if use_google:
        google_client = create_google_client(GOOGLE_KEY_JSON_PATH)
        print("Google Translation Client is Ready")

    if use_deepl:
        deepl_client = create_deepl_client(DEEPL_KEY_JSON_PATH)
        print("DeepL Client is Ready")

    # 3) 출력 파일 경로 설정 (엔진+언어쌍별)
    # 예: google_ko_en.jsonl, deepl_ko_en.jsonl
    google_out_path = os.path.join(res_dir, f"google_{src_lang}_{tgt_lang}.jsonl")
    deepl_out_path = os.path.join(res_dir, f"deepl_{src_lang}_{tgt_lang}.jsonl")

    # 이미 번역된 sn 목록 (중복 호출 방지)
    done_google = load_existing_sns(google_out_path) if use_google else set()
    done_deepl = load_existing_sns(deepl_out_path) if use_deepl else set()

    print(f"Saved Google Translation Results: {len(done_google)}")
    print(f"Saved DeepL Translation Results: {len(done_deepl)}개")

    # 4) translation loop
    for idx, item in enumerate(subset, start=start):
        if is_dataset_ko:
            sn = item.get("sn") or f"idx_{idx}"
        else:
            sn = item.get("id") or f"idx_{idx}"

        if is_dataset_ko:
            if src_lang == "ko":
                src_text = item.get("ko", "").strip()
                ref_text = item.get("en", "").strip()
            else:
                src_text = item.get("en", "").strip()
                ref_text = item.get("ko", "").strip()
        else:
            if src_lang == "zh":
                src_text = item.get("zh", "").strip()
                ref_text = item.get("en", "").strip()
            else:
                src_text = item.get("en", "").strip()
                ref_text = item.get("zh", "").strip()

        if not src_text:
            print(f"[{idx}] sn={sn}: source text not found, skipped")
            continue

        print(f"\n[{idx}] sn={sn}")
        print(f"  src ({src_lang}): {src_text}")

        # Google 번역
        if use_google and sn not in done_google:
            try:
                g_trans = translate_google(google_client, src_text, src=src_lang, tgt=tgt_lang)
                print(f"  Google: {g_trans}")
                record = {
                    "sn": sn,
                    "engine": "google",
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "source_text": src_text,
                    "ref_text": ref_text,
                    "translation": g_trans,
                    "domain": item.get("domain"),
                    "file_name": item.get("file_name"),
                }
                append_result(google_out_path, record)
            except Exception as e:
                print(f"  [Google Translation Error] {e}")
        else:
            if use_google:
                print("  (Google) Already translated, skipped")

        # DeepL 번역
        if use_deepl and sn not in done_deepl:
            try:
                if tgt_lang == "en":
                    tgt_lang = "EN-US"

                d_trans = translate_deepl(deepl_client, src_text, src=src_lang, tgt=tgt_lang)
                print(f"  DeepL : {d_trans}")

                record = {
                    "sn": sn,
                    "engine": "deepl",
                    "src_lang": src_lang,
                    "tgt_lang": tgt_lang,
                    "source_text": src_text,
                    "ref_text": ref_text,
                    "translation": d_trans,
                    "domain": item.get("domain"),
                    "file_name": item.get("file_name"),
                }
                append_result(deepl_out_path, record)
            except Exception as e:
                print(f"  [DeepL Translation Error] {e}")
        else:
            if use_deepl:
                print("  (DeepL) Already translated, skipped")

    print("\n=== Completed ===")
    if use_google:
        print(f"Google Result: {google_out_path}")
    if use_deepl:
        print(f"DeepL Result: {deepl_out_path}")


if __name__ == "__main__":


    param = {
        # "input_data_path" : "../datasets/ko_en_tech_train_set_1195228.json",    # ko-en data
        "input_data_path": "../datasets/nejm_train_zh_en_parallel.json",     # zh-en data

        "start_idx" : 0,
        "end_idx" : 1000,
        "src_lang" : "zh",
        "tgt_lang" : "en",
        "res_dir" : "./trans_results/",
        "use_google" : True,
        "use_deepl" : True
    }
    main(param)
    param = {
        # "input_data_path": "../datasets/ko_en_tech_train_set_1195228.json",  # ko-en data
        "input_data_path": "../datasets/nejm_train_zh_en_parallel.json",     # zh-en data

        "start_idx": 0,
        "end_idx": 1000,
        "src_lang": "en",
        "tgt_lang": "zh",
        "res_dir": "./trans_results/",
        "use_google": True,
        "use_deepl": True
    }
    main(param)
