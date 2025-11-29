# train_ko_en_medical_finetune.py
import json
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "Helsinki-NLP/opus-mt-ko-en"
OUTPUT_DIR = "./opus_mt_ko_en_medical_small"   # directory to save model
DATA_PATH = "../datasets/ko_en_tech_train_set_1195228.json"            # ko-en dataset file path

MAX_SAMPLES = 10000   # the number of samples
MAX_SOURCE_LEN = 128
MAX_TARGET_LEN = 128


def load_medical_pairs(path):
    """
    ko-en 의료 도메인 데이터 로드.
    기대 구조:
    {
      "data": [
        { "ko": "...", "en": "...", "domain": "...", ... },
        ...
      ]
    }
    또는 그냥 [ {...}, {...}, ... ] 형태도 지원.
    """
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    # 1) extract from "data" key
    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            data = obj["data"]
        else:
            for v in obj.values():
                if isinstance(v, list):
                    data = v
                    break
            else:
                # if not exist list, regard as only one object
                data = [obj]
    elif isinstance(obj, list):
        data = obj
    else:
        raise ValueError(f"Unexpected JSON structure: {type(obj)}")

    print(f"Total items in file: {len(data)}")

    # 2) filter domain == '의학'
    medical = [d for d in data if d.get("domain") == "의학"]
    print(len(medical))

    if not medical:
        print("⚠️ domain=='의학' not found. all data used. ")
        medical = data

    # 3) MAX_SAMPLES
    if MAX_SAMPLES is not None and len(medical) > MAX_SAMPLES:
        medical = medical[:MAX_SAMPLES]

    print(f"Loaded {len(medical)} sentence pairs for training.")
    return medical


def main():
    raw_data = load_medical_pairs(DATA_PATH)

    # transform to HF Dataset
    ds = Dataset.from_list(
        [{"ko": d["ko"], "en": d["en"]} for d in raw_data]
    )

    # train / valid split (9:1)
    train_ds, valid_ds = ds.train_test_split(test_size=0.1, seed=42).values()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def preprocess(examples):
        # source: ko, target: en
        model_inputs = tokenizer(
            examples["ko"],
            max_length=MAX_SOURCE_LEN,
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["en"],
                max_length=MAX_TARGET_LEN,
                truncation=True,
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True)
    tokenized_valid = valid_ds.map(preprocess, batched=True)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # minimal settings for CPU
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=5e-5,
        num_train_epochs=2,        # 1 epoch
        weight_decay=0.01,
        logging_steps=50,
        save_steps=50,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    # save final model
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Fine-tuned model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
