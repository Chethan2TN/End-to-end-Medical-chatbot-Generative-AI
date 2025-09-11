from flask import Flask, request, jsonify, render_template
from src.helper import get_response

app = Flask(__name__)

# ✅ Homepage route → renders chat UI
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# ✅ Chatbot API route
@app.route("/get", methods=["POST"])
def get_bot_response():
    data = request.get_json()
    user_msg = data.get("msg")
    
    if not user_msg:
        return jsonify({"response": "No message provided"}), 400
    
    bot_response = get_response(user_msg)
    return jsonify({"response": bot_response})

if __name__ == "__main__":
    app.run(port=8080, debug=True)
