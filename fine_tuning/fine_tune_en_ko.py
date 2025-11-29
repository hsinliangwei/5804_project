# finetune_en_ko_m2m100_small.py

import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "facebook/m2m100_418M"
DATA_PATH = "../datasets/ko_en_tech_train_set_1195228.json"  # 네 데이터 경로로 수정
OUTPUT_DIR = "./m2m100_en_ko_medical_small"

MAX_SAMPLES = 500     # 너무 크면 부담됨 → 1000~2000 정도 추천
MAX_SOURCE_LEN = 128   # 영어
MAX_TARGET_LEN = 128   # 한국어


from transformers import Trainer

class MyTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # M2M100 + 최신 Trainer 조합에서 간혹 decoder_inputs_embeds가 함께 들어와서
        # "decoder_input_ids와 동시에 쓸 수 없다" 에러가 나므로, 여기서 정리해 준다.
        inputs.pop("decoder_inputs_embeds", None)
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)


def load_dataset(path: str):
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


def main():
    raw = load_dataset(DATA_PATH)

    # 1) domain이 '의학'인 것만 쓰고 싶으면:
    medical = [d for d in raw if d.get("domain") == "의학"]
    if not medical:
        print("⚠️ domain=='의학' 데이터가 없어서 전체 사용")
        medical = raw

    # en→ko 방향: source=en, target=ko
    pairs = []
    for d in medical:
        en = d.get("en", "").strip()
        ko = d.get("ko", "").strip()
        if not en or not ko:
            continue
        pairs.append({"en": en, "ko": ko})

    if MAX_SAMPLES is not None and len(pairs) > MAX_SAMPLES:
        pairs = pairs[:MAX_SAMPLES]

    print(f"Using {len(pairs)} sentence pairs for fine-tuning.")

    ds = Dataset.from_list(pairs)
    ds = ds.train_test_split(test_size=0.1, seed=42)
    train_ds = ds["train"]
    valid_ds = ds["test"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # M2M100은 src_lang 세팅이 필요
    tokenizer.src_lang = "en"
    tokenizer.tgt_lang = "ko"

    model.config.decoder_start_token_id = tokenizer.get_lang_id("ko")

    def preprocess(examples):
        inputs = examples["en"]
        targets = examples["ko"]

        # source: 영어
        tokenizer.src_lang = "en"
        model_inputs = tokenizer(
            inputs,
            max_length=MAX_SOURCE_LEN,
            truncation=True,
        )

        # target: 한국어
        tokenizer.tgt_lang = "ko"
        labels = tokenizer(
            targets,
            max_length=MAX_TARGET_LEN,
            truncation=True,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True)
    tokenized_valid = valid_ds.map(preprocess, batched=True)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,        # CPU니까 작게
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,        # 논리적 batch size ≈ 8
        learning_rate=5e-5,
        num_train_epochs=1,                   # 1 epoch만 (시간 되면 2까지)
        warmup_steps=200,
        weight_decay=0.01,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        use_cpu=True,                         # GPU가 없으면 명시적으로
        label_smoothing_factor=0.1,
    )

    # trainer = Trainer(
    #     model=model,
    #     args=training_args,
    #     train_dataset=tokenized_train,
    #     eval_dataset=tokenized_valid,
    #     data_collator=data_collator,
    #     tokenizer=tokenizer,
    # )
    trainer = MyTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Fine-tuned en->ko model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
