from flask import Flask, render_template, jsonify, request

app = Flask(__name__)

# --- หน้าแรก (โหลดไฟล์ HTML ของคุณ) ---
@app.route('/')
def home():
    return render_template('index.html')

# --- API สำหรับค้นหานักเตะ (ส่วนเชื่อมต่อกับ AI) ---
@app.route('/api/search', methods=['POST'])
def search_player():
    data = request.json
    player_name = data.get('name')
    position = data.get('position')
    
    # [TODO] ตรงนี้คือที่ที่คุณจะเอาโค้ด AI มาใส่
    # ตัวอย่างผลลัพธ์จำลอง (Mock Data)
    print(f"Searching for: {player_name} in {position}")
    
    mock_results = [
        {"name": "Kevin De Bruyne", "team": "Man City", "similarity": 98},
        {"name": "Martin Ødegaard", "team": "Arsenal", "similarity": 95},
        {"name": "Bruno Fernandes", "team": "Man Utd", "similarity": 100} # ตัวเอง
    ]
    
    return jsonify(results=mock_results)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)