# build_medical_lexicon.py
import json
from collections import Counter

# dataset file path setting
DATA_PATH = "../datasets/ko_en_tech_train_set_1195228.json"
OUT_PATH = "./medical_lexicon_en_ko.json"

MIN_FREQ = 3   # minimum frequency


def load_dataset(path: str):
    """
    load ko-en dataset
    {
      "data": [ {...}, {...}, ... ]
    }
    or
    [ {...}, {...}, ... ]
    support both.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            data = obj["data"]
        else:
            for v in obj.values():
                if isinstance(v, list):
                    data = v
                    break
            else:
                data = [obj]
    elif isinstance(obj, list):
        data = obj
    else:
        raise ValueError(f"Unexpected JSON structure: {type(obj)}")

    print(f"Total items in file: {len(data)}")
    return data


def tokenize_simple(text: str):
    """
    seperate tokens
    """
    return text.strip().split()


def main():
    data = load_dataset(DATA_PATH)

    # 1) domain == '의학'
    medical = [d for d in data if d.get("domain") == "의학"]

    if not medical:
        print("⚠️ domain=='의학' not found. all data are used")
        medical = data

    print(f"Using {len(medical)} items to build lexicon.")

    pairs_counter = Counter()

    for item in medical:
        ko = item.get("ko", "")
        en = item.get("en", "")
        if not ko or not en:
            continue

        ko_tokens = tokenize_simple(ko)
        en_tokens = tokenize_simple(en)

        # very simple way:
        # - English token (above 3 length)
        # - Korean token (above 2 length)
        # count co-appearance frequency
        for en_tok in en_tokens:
            if len(en_tok) < 3:  # except a, of, in
                continue
            for ko_tok in ko_tokens:
                if len(ko_tok) < 2:  # 조사/어미 등 너무 짧은 것 제외
                    continue
                pairs_counter[(en_tok.lower(), ko_tok)] += 1

    # 2) filtering with minimum count
    lexicon_raw = []
    for (en_tok, ko_tok), freq in pairs_counter.items():
        if freq >= MIN_FREQ:
            lexicon_raw.append({"en": en_tok, "ko": ko_tok, "freq": freq})

    # 3) remain ko that has the highest frequency per same en
    best_map = {}
    for item in lexicon_raw:
        en_tok = item["en"]
        ko_tok = item["ko"]
        freq = item["freq"]
        if en_tok not in best_map or freq > best_map[en_tok]["freq"]:
            best_map[en_tok] = {"ko": ko_tok, "freq": freq}

    export = [
        {"en": en, "ko": v["ko"], "freq": v["freq"]}
        for en, v in best_map.items()
    ]
    export.sort(key=lambda x: -x["freq"])

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)

    print(f"Saved lexicon with {len(export)} entries to {OUT_PATH}")


if __name__ == "__main__":
    main()
