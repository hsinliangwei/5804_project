import json
import math
from typing import List, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from torch.optim import AdamW
from tqdm.auto import tqdm

# -----------------------------
# setting variables
# -----------------------------
MODEL_NAME = "facebook/m2m100_418M"
DATA_PATH = "../datasets/ko_en_tech_train_set_1195228.json"  # file path setting
OUTPUT_DIR = "./m2m100_en_ko_medical_manual"

MAX_SAMPLES = 10000
MAX_SOURCE_LEN = 128    # en
MAX_TARGET_LEN = 128    # ko

BATCH_SIZE = 2          #
NUM_EPOCHS = 1          #
LEARNING_RATE = 5e-5
GRAD_ACCUM_STEPS = 8    # 2 * 8 = logical batch size 16

DEVICE = torch.device("cpu")  # force cpu


# -----------------------------
# load dataset
# -----------------------------
def load_dataset(path: str) -> List[Dict]:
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


def build_en_ko_pairs(raw: List[Dict]) -> List[Dict]:
    # filter domain == '의학'
    medical = [d for d in raw if d.get("domain") == "의학"]
    if not medical:
        print("⚠️ domain=='의학' not found. all data are used")
        medical = raw

    pairs = []
    for d in medical:
        en = d.get("en", "").strip()
        ko = d.get("ko", "").strip()
        if not en or not ko:
            continue
        pairs.append({"en": en, "ko": ko})

    if MAX_SAMPLES is not None and len(pairs) > MAX_SAMPLES:
        pairs = pairs[:MAX_SAMPLES]

    print(f"Using {len(pairs)} en->ko pairs for training.")
    return pairs


# -----------------------------
# PyTorch Dataset
# -----------------------------
class EnKoDataset(Dataset):
    def __init__(self, pairs: List[Dict], tokenizer, max_src_len: int, max_tgt_len: int):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        en = item["en"]
        ko = item["ko"]

        # source: 영어
        self.tokenizer.src_lang = "en"
        src_enc = self.tokenizer(
            en,
            max_length=self.max_src_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # target: ko
        # m2m100 uses labels with token ID
        self.tokenizer.tgt_lang = "ko"
        tgt_enc = self.tokenizer(
            ko,
            max_length=self.max_tgt_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # remove batch dimension(=1)
        item_out = {
            "input_ids": src_enc["input_ids"].squeeze(0),
            "attention_mask": src_enc["attention_mask"].squeeze(0),
            "labels": tgt_enc["input_ids"].squeeze(0),
        }
        return item_out


def collate_fn(batch):
    # already max_length padding, simple stack used
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


# -----------------------------
# main learning loop
# -----------------------------
def main():
    # 1) load data
    raw = load_dataset(DATA_PATH)
    pairs = build_en_ko_pairs(raw)

    # train / valid split (90/10)
    split_idx = int(len(pairs) * 0.9)
    train_pairs = pairs[:split_idx]
    valid_pairs = pairs[split_idx:]

    # 2) model/tokenizer
    print("Loading model & tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # for generation
    model.config.forced_bos_token_id = tokenizer.get_lang_id("ko")

    model.to(DEVICE)
    model.train()

    train_dataset = EnKoDataset(train_pairs, tokenizer, MAX_SOURCE_LEN, MAX_TARGET_LEN)
    valid_dataset = EnKoDataset(valid_pairs, tokenizer, MAX_SOURCE_LEN, MAX_TARGET_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # 3) optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    # omit scheduler (it is mini training)
    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * NUM_EPOCHS
    print(f"Total training steps (approx): {total_steps}")

    # 4) training loop
    global_step = 0
    for epoch in range(NUM_EPOCHS):
        print(f"\n===== Epoch {epoch + 1}/{NUM_EPOCHS} =====")
        epoch_loss = 0.0
        optimizer.zero_grad()

        progress_bar = tqdm(train_loader, desc=f"Training (epoch {epoch + 1})")

        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            # gradient accumulation
            loss = loss / GRAD_ACCUM_STEPS
            loss.backward()

            epoch_loss += loss.item()

            if (step + 1) % GRAD_ACCUM_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                avg_loss = epoch_loss / (global_step + 1e-8)
                progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

        print(f"Epoch {epoch + 1} finished. Avg loss: {epoch_loss / (len(train_loader) / GRAD_ACCUM_STEPS + 1e-8):.4f}")

        # calculate valid loss
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in valid_loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                val_loss += outputs.loss.item()
                val_steps += 1
        if val_steps > 0:
            print(f"Validation loss: {val_loss / val_steps:.4f}")
        model.train()

    # 5) save model
    print(f"\nSaving model to {OUTPUT_DIR} ...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
