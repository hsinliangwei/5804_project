from flask import Flask, render_template, request, jsonify
from engines.translator import translator as trns

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

my_tr = trns()  # load once at start

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_msg = (data.get("message") or "").strip()
    src = (data.get("src") or "").lower().strip()   # "en" | "ko" | "zh" ...
    tgt = (data.get("tgt") or "").lower().strip()

    if not user_msg:
        return jsonify({"ok": False, "error": "Empty message"}), 400

    # default lang
    if not src: src = "en"
    if not tgt: tgt = "ko"

    # simple inspection
    if src == tgt:
        # return as it is or error
        return jsonify({"ok": True, "reply": user_msg})

    try:
        # translator provides translate(text, src, tgt) interface
        bot_reply = my_tr.translate(user_msg, src=src, tgt=tgt)
        return jsonify({"ok": True, "reply": bot_reply})
    except Exception as e:
        return jsonify({"ok": False, "error": f"translation failed: {e}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)  # for dev
