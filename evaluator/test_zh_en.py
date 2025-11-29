import json
from typing import List, Dict
import sacrebleu

from engines.translator import translator as Trns


# -------------------------------
# 1. load dataset
# -------------------------------

def load_zh_en_dataset(path: str) -> List[dict]:
    """
    load zh-en parallel dataset
    format: [ { "id": ..., "zh": "...", "en": "..." }, ... ]
         or { "data": [ {...}, ... ] } format is supported.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, list):
        data = obj
    elif isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            data = obj["data"]
        else:
            for v in obj.values():
                if isinstance(v, list):
                    data = v
                    break
            else:
                data = [obj]
    else:
        raise ValueError(f"Unexpected zh-en dataset structure: {type(obj)}")

    return data


# -------------------------------
# 2. system print loading JSON (Google / DeepL)
# -------------------------------

def load_system_outputs(path: str) -> Dict[str, str]:
    """
    loading Google / DeepL translation results.
    - JSON array
      [ {"sn": "...", "translation": "..."}, ... ]
    - JSON object with "data"
      { "data": [ {...}, ... ] }
    - JSONL (json per line)
    both formats are supported.
    return: { sn(str) : translation(str) }
    """
    items = []

    if path is None:
        return {}

    with open(path, "r", encoding="utf-8") as f:
        # try all JSON
        try:
            obj = json.load(f)
            if isinstance(obj, list):
                items = obj
            elif isinstance(obj, dict):
                if "data" in obj and isinstance(obj["data"], list):
                    items = obj["data"]
                else:
                    for v in obj.values():
                        if isinstance(v, list):
                            items = v
                            break
                    else:
                        items = [obj]
        except json.JSONDecodeError:
            # read again JSONL format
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
# 3. simple word overlap score
# -------------------------------

def word_overlap_score(ref: str, hyp: str) -> float:
    """
    word overlap ratio between correct answer(ref) and result(hyp) sentences
    very simple but intuitive metric.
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
# 4. main evaluation
# -------------------------------

def evaluate_zh_en_with_systems(
    dataset_path: str,
    google_path: str | None = None,
    deepl_path: str | None = None,
    max_samples: int | None = None,
    src_lang: str = "zh",   # "zh" or "en"
    tgt_lang: str = "en",   # "en" or "zh"
    output_path: str | None = None,  # file path for saving results (JSON)
):
    """
    evaluate zh-en translation:
    - dataset_path: zh-en parallel dataset (id, zh, en)
    - google_path : Google translation result JSON/JSONL (sn, translation, src_lang, tgt_lang)
    - deepl_path  : DeepL translation result JSON/JSONL (sn, translation, src_lang, tgt_lang)
    - src_lang, tgt_lang: "zh", "en" combination (zh->en, en->zh)
    - output_path : file path for saving evaluation results with JSON format
    """

    assert src_lang in ("zh", "en")
    assert tgt_lang in ("zh", "en")
    assert src_lang != tgt_lang

    # 1) load dataset
    data = load_zh_en_dataset(dataset_path)
    print("ZH-EN dataset loaded.")
    print(f"Total items: {len(data)}")

    if max_samples is not None:
        data = data[:max_samples]
        print(f"Using first {len(data)} samples.")

    total = len(data)
    if total == 0:
        print("No samples found. Abort.")
        return

    # 2) load system print (Google / DeepL)
    google_outputs = load_system_outputs(google_path) if google_path else {}
    deepl_outputs = load_system_outputs(deepl_path) if deepl_path else {}

    # 3) initialize our model
    tr = Trns()

    # for our model
    refs_our: List[str] = []
    hyps_our: List[str] = []
    overlap_our: List[float] = []

    # for Google
    refs_google: List[str] = []
    hyps_google: List[str] = []
    overlap_google: List[float] = []

    # for DeepL
    refs_deepl: List[str] = []
    hyps_deepl: List[str] = []
    overlap_deepl: List[float] = []

    processed = 0

    # 4) get ref/hyp for each system in a loop
    for i, item in enumerate(data):
        sent_id = item.get("id", i)
        sn = str(sent_id)   # id

        zh_text = item.get("zh", "").strip()
        en_text = item.get("en", "").strip()

        if src_lang == "zh" and tgt_lang == "en":
            src_text = zh_text
            ref_text = en_text
        elif src_lang == "en" and tgt_lang == "zh":
            src_text = en_text
            ref_text = zh_text
        else:
            continue

        if not src_text or not ref_text:
            continue

        processed += 1

        # print details for first several sample
        if processed <= 3:
            print(f"\n=== Sample {processed} (id={sent_id}, sn={sn}) ===")
            print(f"SRC ({src_lang}): {src_text}")
            print(f"REF ({tgt_lang}): {ref_text}")

        # print progress (example: per 50 results)
        if processed % 10 == 0 or processed == total:
            pct = processed / total * 100
            print(f"[Progress] {processed}/{total} ({pct:.1f}%) processed")

        # --- our model ---
        try:
            our_trans = tr.translate(src_text, src=src_lang, tgt=tgt_lang).strip()
            refs_our.append(ref_text)
            hyps_our.append(our_trans)
            overlap_our.append(word_overlap_score(ref_text, our_trans))

            if processed <= 3:
                print(f"OUR       : {our_trans}")
        except Exception as e:
            print(f"[Our model error @ id={sent_id}] {e}")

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

    # 5) calculate scores by sacrebleu and make results
    print("\n======================================")
    print("          ZH-EN EVALUATION SUMMARY    ")
    print("======================================")
    print(f"Direction: {src_lang} -> {tgt_lang}")
    print(f"Processed samples: {processed}\n")

    # if tgt_lang == 'zh', set BLEU tokenizer to 'zh'
    bleu_kwargs = {}
    if tgt_lang == "zh":
        bleu_kwargs = {"tokenize": "zh"}

    results: dict = {
        "direction": f"{src_lang}->{tgt_lang}",
        "num_samples": processed,
        "our_model": None,
        "google": None,
        "deepl": None,
    }

    # out model
    if hyps_our:
        bleu_our = sacrebleu.corpus_bleu(hyps_our, [refs_our], **bleu_kwargs).score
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
        bleu_g = sacrebleu.corpus_bleu(hyps_google, [refs_google], **bleu_kwargs).score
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
        bleu_d = sacrebleu.corpus_bleu(hyps_deepl, [refs_deepl], **bleu_kwargs).score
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

    # 6) save results
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_path}")




# -------------------------------
# 6. run example
# -------------------------------
if __name__ == "__main__":
    zh_en_dataset_path = "../datasets/nejm_train_zh_en_parallel.json"  # example: {"id", "zh", "en"} format

    google_zh_en_path = "./trans_results/google_zh_en.jsonl"
    deepl_zh_en_path  = "./trans_results/deepl_zh_en.jsonl"

    google_en_zh_path = "./trans_results/google_en_zh.jsonl"
    deepl_en_zh_path = "./trans_results/deepl_en_zh.jsonl"

    # evaluate zh->en
    # evaluate_zh_en_with_systems(
    #     dataset_path=zh_en_dataset_path,
    #     max_samples=1000,  # sample size
    #
    #     # zh-en
    #     google_path=google_zh_en_path,
    #     deepl_path=deepl_zh_en_path,
    #     src_lang="zh",
    #     tgt_lang="en",
    #     output_path="./score_results/zh_en_eval.json",
    #
    # )

    # evaluate en->zh
    evaluate_zh_en_with_systems(
        dataset_path=zh_en_dataset_path,
        max_samples=1000,  # sample size

        # en-zh
        google_path=google_en_zh_path,
        deepl_path=deepl_en_zh_path,
        src_lang="en",
        tgt_lang="zh",
        output_path="./score_results/en_zh_eval.json",

    )
