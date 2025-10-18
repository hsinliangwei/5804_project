from flask import Flask, render_template, request, jsonify
from transformers import MarianMTModel, MarianTokenizer
import torch

app = Flask(__name__)
# for Korean/Chinese characters
app.config["JSON_AS_ASCII"] = False

# --- MarianMT (ko → en) ---
# auto download when start (cache)
MODEL_NAME = "Helsinki-NLP/opus-mt-ko-en"
tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
model = MarianMTModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()

def translate_ko_to_en(text: str) -> str:
    inputs = tokenizer([text],
                       return_tensors="pt",
                       padding=True,
                       truncation=True,
                       max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            num_beams=4,
            max_new_tokens=256,
            length_penalty=1.0,
            early_stopping=True
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    if not user_msg:
        return jsonify({"ok": False, "error": "Empty message"}), 400

    try:
        # basic action: Korean → English translation
        bot_reply = translate_ko_to_en(user_msg)
        return jsonify({"ok": True, "reply": bot_reply})
    except Exception as e:
        return jsonify({"ok": False, "error": f"translation failed: {e}"}), 500

if __name__ == "__main__":
    # simple run server
    app.run(host="0.0.0.0", port=5000, debug=True)
