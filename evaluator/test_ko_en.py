import json
from typing import List, Dict
import sacrebleu

from engines.translator import translator as Trns


# -------------------------------
# 1. loading dataset
# -------------------------------

def load_dataset(path: str) -> List[dict]:
    """
    load data from JSON file.
    format: { "data": [ { "sn": "...", "ko": "...", "en": "...", ... }, ... ] }
    or [ {...}, {...}, ... ] format.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        return obj
    elif isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            return obj["data"]
        # 다른 키에 리스트가 들어있는 경우도 커버
        for v in obj.values():
            if isinstance(v, list):
                return v
        return [obj]
    else:
        raise ValueError(f"Unexpected dataset structure: {type(obj)}")


def filter_medical(data: List[dict]) -> List[dict]:
    """
    filter domain == '의학' samples.
    (hypothesis that data have 'domain' field)
    """
    medical = [item for item in data if item.get("domain") == "의학"]
    return medical


# -------------------------------
# 2. system print JSON loading (Google / DeepL)
# -------------------------------

def load_system_outputs(path: str) -> Dict[str, str]:
    """
    Google / DeepL translation results file loading
    - JSON array
      [ {"sn": "...", "translation": "..."}, ... ]
    - JSON object with "data"
      { "data": [ {...}, ... ] }
    - JSONL (json per line)
    all supported.
    return: { sn(str) : translation(str) }
    """
    items = []

    if path is None:
        return {}

    with open(path, "r", encoding="utf-8") as f:
        # try total JSON
        try:
            obj = json.load(f)
            if isinstance(obj, list):
                items = obj
            elif isinstance(obj, dict):
                if "data" in obj and isinstance(obj["data"], list):
                    items = obj["data"]
                else:
                    #
                    for v in obj.values():
                        if isinstance(v, list):
                            items = v
                            break
                    else:
                        items = [obj]
        except json.JSONDecodeError:
            # read again with JSONL format
            f.seek(0)
            for line in f:
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))

    mapping: Dict[str, str] = {}
    for it in items:
        sn = it.get("sn")
        if sn is None:
            continue
        sn = str(sn)
        trans = it.get("translation", "")
        if trans is None:
            trans = ""
        mapping[sn] = trans.strip()

    print(f"Loaded {len(mapping)} system outputs from {path}")
    return mapping


# -------------------------------
# 3. Simple word overlap score
# -------------------------------

def word_overlap_score(ref: str, hyp: str) -> float:
    """
    word overlap ratio in Correct answer(ref) over translation result(hyp) sentences
    It's simple and intuitive metric.
    """
    ref_tokens = ref.lower().split()
    hyp_tokens = hyp.lower().split()

    ref_set = set(ref_tokens)
    hyp_set = set(hyp_tokens)

    if not ref_set:
        return 0.0

    common = ref_set.intersection(hyp_set)
    return len(common) / len(ref_set)


# -------------------------------
# 4. Main evaluation function
# -------------------------------

def evaluate_translation_model_with_systems(
    dataset_path: str,
    google_path: str | None = None,
    deepl_path: str | None = None,
    max_samples: int | None = None,
    src_lang: str = "ko",   # "ko" or "en"
    tgt_lang: str = "en",   # "en" or "ko"
    output_path: str | None = None,  # ← file path to save evaluation results (JSON)
):
    """
    - dataset_path: ko-en parallel dataset (sn, ko, en included)
    - google_path : Google translation results in JSON/JSONL (sn, translation)
    - deepl_path  : DeepL translation results JSON/JSONL (sn, translation)
    - src_lang, tgt_lang: "ko", "en" combination (ko->en, en->ko)
    - output_path : file path to save evaluation results
    """

    assert src_lang in ("ko", "en")
    assert tgt_lang in ("ko", "en")
    assert src_lang != tgt_lang

    # 1) load data
    data_all = load_dataset(dataset_path)
    print("Dataset loaded.")
    print(f"Total items: {len(data_all)}")

    # 2) filter with medical domain
    data = filter_medical(data_all)
    print(f"Medical domain items: {len(data)}")

    if max_samples is not None:
        data = data[:max_samples]
        print(f"Using first {len(data)} samples.")

    total = len(data)
    if total == 0:
        print("No medical-domain samples found. Abort.")
        return

    # 3) load other translation results (Google / DeepL)
    google_outputs = load_system_outputs(google_path) if google_path else {}
    deepl_outputs = load_system_outputs(deepl_path) if deepl_path else {}

    # 4) initialize our model
    tr = Trns()

    # Our model
    refs_our: List[str] = []
    hyps_our: List[str] = []
    overlap_our: List[float] = []

    # Google
    refs_google: List[str] = []
    hyps_google: List[str] = []
    overlap_google: List[float] = []

    # DeepL
    refs_deepl: List[str] = []
    hyps_deepl: List[str] = []
    overlap_deepl: List[float] = []

    # progress counter
    processed = 0

    # 5) get results in ref/hyp in a loop
    for i, item in enumerate(data):
        sn = item.get("sn")
        if sn is None:
            sn = i  # sn 없으면 index로 대체
        sn = str(sn)

        ko_text = item.get("ko", "").strip()
        en_text = item.get("en", "").strip()

        if src_lang == "ko" and tgt_lang == "en":
            src_text = ko_text
            ref_text = en_text
        elif src_lang == "en" and tgt_lang == "ko":
            src_text = en_text
            ref_text = ko_text
        else:
            continue  #

        if not src_text or not ref_text:
            continue

        # === progress count ===
        processed += 1
        if processed <= 3:
            # print in detail for first n cases
            print(f"\n=== Sample {processed} (sn={sn}) ===")
            print(f"SRC ({src_lang}): {src_text}")
            print(f"REF ({tgt_lang}): {ref_text}")
        # print progress periodically (every 10 cases)
        if processed % 10 == 0 or processed == total:
            pct = processed / total * 100
            print(f"[Progress] {processed}/{total} ({pct:.1f}%) processed")

        # --- Our model ---
        try:
            our_trans = tr.translate(src_text, src=src_lang, tgt=tgt_lang).strip()
            refs_our.append(ref_text)
            hyps_our.append(our_trans)
            overlap_our.append(word_overlap_score(ref_text, our_trans))

            if processed <= 3:
                print(f"OUR       : {our_trans}")
        except Exception as e:
            print(f"[Our model error @ sn={sn}] {e}")

        # --- Google ---
        if sn in google_outputs:
            g_trans = google_outputs[sn]
            if g_trans:
                refs_google.append(ref_text)
                hyps_google.append(g_trans)
                overlap_google.append(word_overlap_score(ref_text, g_trans))

                if processed <= 3:
                    print(f"Google    : {g_trans}")

        # --- DeepL ---
        if sn in deepl_outputs:
            d_trans = deepl_outputs[sn]
            if d_trans:
                refs_deepl.append(ref_text)
                hyps_deepl.append(d_trans)
                overlap_deepl.append(word_overlap_score(ref_text, d_trans))

                if processed <= 3:
                    print(f"DeepL     : {d_trans}")

    # 6) evaluate score by sacrebleu + make result
    print("\n======================================")
    print("          EVALUATION SUMMARY          ")
    print("======================================")
    print(f"Direction: {src_lang} -> {tgt_lang}")
    print(f"(Medical domain only)")
    print(f"Processed samples: {processed}\n")

    results: dict = {
        "direction": f"{src_lang}->{tgt_lang}",
        "num_samples": processed,
        "our_model": None,
        "google": None,
        "deepl": None,
    }

    # Our model
    if hyps_our:
        bleu_our = sacrebleu.corpus_bleu(hyps_our, [refs_our]).score
        chrf_our = sacrebleu.corpus_chrf(hyps_our, [refs_our]).score
        avg_overlap_our = sum(overlap_our) / len(overlap_our)

        print(f"Our model vs Reference (N={len(hyps_our)}):")
        print(f"  - BLEU : {bleu_our:.2f}")
        print(f"  - chrF : {chrf_our:.2f}")
        print(f"  - Word overlap (avg): {avg_overlap_our:.3f}")
        print()

        results["our_model"] = {
            "N": len(hyps_our),
            "BLEU": bleu_our,
            "chrF": chrf_our,
            "word_overlap_avg": avg_overlap_our,
        }
    else:
        print("Our model: no hypotheses collected.\n")

    # Google
    if hyps_google:
        bleu_g = sacrebleu.corpus_bleu(hyps_google, [refs_google]).score
        chrf_g = sacrebleu.corpus_chrf(hyps_google, [refs_google]).score
        avg_overlap_g = sum(overlap_google) / len(overlap_google)

        print(f"Google vs Reference (N={len(hyps_google)}):")
        print(f"  - BLEU : {bleu_g:.2f}")
        print(f"  - chrF : {chrf_g:.2f}")
        print(f"  - Word overlap (avg): {avg_overlap_g:.3f}")
        print()

        results["google"] = {
            "N": len(hyps_google),
            "BLEU": bleu_g,
            "chrF": chrf_g,
            "word_overlap_avg": avg_overlap_g,
        }
    else:
        print("Google: no hypotheses collected.\n")

    # DeepL
    if hyps_deepl:
        bleu_d = sacrebleu.corpus_bleu(hyps_deepl, [refs_deepl]).score
        chrf_d = sacrebleu.corpus_chrf(hyps_deepl, [refs_deepl]).score
        avg_overlap_d = sum(overlap_deepl) / len(overlap_deepl)

        print(f"DeepL vs Reference (N={len(hyps_deepl)}):")
        print(f"  - BLEU : {bleu_d:.2f}")
        print(f"  - chrF : {chrf_d:.2f}")
        print(f"  - Word overlap (avg): {avg_overlap_d:.3f}")
        print()

        results["deepl"] = {
            "N": len(hyps_deepl),
            "BLEU": bleu_d,
            "chrF": chrf_d,
            "word_overlap_avg": avg_overlap_d,
        }
    else:
        print("DeepL: no hypotheses collected.\n")

    # 7) Save Results
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_path}")



# -------------------------------
# 6. run example
# -------------------------------
if __name__ == "__main__":
    dataset_path = "../datasets/ko_en_tech_train_set_1195228.json"

    google_ko_en_path = "./trans_results/google_ko_en.jsonl"
    deepl_ko_en_path  = "./trans_results/deepl_ko_en.jsonl"

    google_en_ko_path = "./trans_results/google_en_ko.jsonl"
    deepl_en_ko_path  = "./trans_results/deepl_en_ko.jsonl"

    # example: en -> ko medical domain evaluate + save results
    evaluate_translation_model_with_systems(
        dataset_path=dataset_path,
        google_path=google_en_ko_path,
        deepl_path=deepl_en_ko_path,
        max_samples=1000,
        src_lang="en",
        tgt_lang="ko",
        output_path="score_results/en_ko_eval.json",
    )

    # if want evaluate ko -> en separately :
    # evaluate_translation_model_with_systems(
    #     dataset_path=dataset_path,
    #     google_path=google_ko_en_path,
    #     deepl_path=deepl_ko_en_path,
    #     max_samples=1000,
    #     src_lang="ko",
    #     tgt_lang="en",
    #     output_path="score_results/ko_en_eval.json",
    # )

