from flask import Flask, render_template, request, jsonify
from engines.translator import translator as trns

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

my_tr = trns()  # 내부에서 모델 1회 로드 → 재사용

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

    # 기본값(원하면 바꿔도 됨): 미지정 시 en→ko
    if not src: src = "en"
    if not tgt: tgt = "ko"

    # 간단 검증
    if src == tgt:
        # 그대로 반환하거나, 에러를 주고 싶으면 메시지 바꿔도 됨
        return jsonify({"ok": True, "reply": user_msg})

    try:
        # translator는 translate(text, src, tgt) 인터페이스를 제공한다고 가정
        bot_reply = my_tr.translate(user_msg, src=src, tgt=tgt)
        return jsonify({"ok": True, "reply": bot_reply})
    except Exception as e:
        return jsonify({"ok": False, "error": f"translation failed: {e}"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)  # 개발용
