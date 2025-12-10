import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import uvicorn

app = FastAPI()

# --- 1. SETUP: โหลดข้อมูล ---
# ใช้ os.path เพื่อให้หาไฟล์เจอแน่นอน
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "players_data.csv")

# โหลด CSV
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    # เติมค่าว่างกัน Error
    df = df.fillna(0)
    print("✅ Loaded Database Successfully")
else:
    print("❌ Error: players_data.csv not found!")
    df = pd.DataFrame() # สร้างตารางเปล่ากันพัง

# เตรียมข้อมูลสำหรับคำนวณ (Features)
# เลือกคอลัมน์ที่เป็นตัวเลขและเกี่ยวกับฟอร์มการเล่น
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
features = [c for c in numeric_cols if 'per_90' in c or 'Workrate' in c]

# Scale ข้อมูลเตรียมไว้เลย (ทำครั้งเดียวตอนเปิด App)
if not df.empty and features:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
else:
    X_scaled = np.array([])

# --- 2. API MODEL: รูปแบบคำสั่งที่รับจากหน้าเว็บ ---
class SearchRequest(BaseModel):
    name: str
    position: str = "MF"

# --- 3. LOGIC: ฟังก์ชันค้นหา ---
@app.post("/api/search")
async def search_player(req: SearchRequest):
    if df.empty: return {"results": []}
    
    search_name = req.name.lower()
    
    # 1. ค้นหาคนต้นแบบ
    target = df[df['Player'].str.lower().str.contains(search_name, na=False)]
    
    if target.empty:
        return {"results": []}

    # 2. ดึงข้อมูลคนต้นแบบ (Target Info) **ต้องทำตรงนี้ก่อน**
    target_row = target.iloc[0]
    target_idx = target.index[0]
    
    # ประกาศตัวแปร target_role ตรงนี้เลย เพื่อให้เอาไปใช้ต่อได้
    target_role = target_row['Archetype'] if 'Archetype' in target_row else 'General'

    # เตรียมข้อมูลคนต้นแบบส่งกลับ
    target_info = {
        "name": target_row['Player'],
        "cluster": target_role,
        "position": target_row.get('Pos', req.position),
        "squad": target_row['Squad']
    }

    # 3. คำนวณความเหมือน
    target_vector = X_scaled[target_idx].reshape(1, -1)
    sim_scores = cosine_similarity(target_vector, X_scaled)[0]
    
    results_df = df.copy()
    results_df['Similarity'] = sim_scores * 100
    
    # 4. กรองเฉพาะ Role เดียวกัน (ตามที่คุณต้องการ)
    # ตอนนี้ใช้ target_role ได้แล้ว เพราะเราประกาศไว้ข้างบนแล้ว
    results_df = results_df[results_df['Archetype'] == target_role]
    
    # 5. เลือก Top 5 (ตัดคนแรกออกเพราะคือตัวเอง)
    # หมายเหตุ: การตัด .iloc[1:6] จะเวิร์คถ้าคนต้นแบบมีความเหมือนสูงสุด
    # แต่ถ้ากรอง Role แล้วคนต้นแบบหายไป (ซึ่งไม่ควรเกิด) โค้ดนี้ก็ยังทำงานได้
    top_5 = results_df.sort_values('Similarity', ascending=False)
    
    # กันเหนียว: ลบชื่อตัวเองออกจากผลลัพธ์ (ถ้ามี)
    top_5 = top_5[top_5['Player'] != target_row['Player']].head(5)
    
    # 6. เตรียมข้อมูล Results ส่งกลับ
    response_data = []
    for _, row in top_5.iterrows():
        role = row['Archetype'] if 'Archetype' in row else 'General'
        
        response_data.append({
            "name": row['Player'],
            "team": row['Squad'],
            "position": row.get('Pos', req.position),
            "cluster": role,
            "gls": f"{row.get('Gls_per_90', 0):.2f}",
            "ast": f"{row.get('Ast_per_90', 0):.2f}",
            "tkl": f"{row.get('Tkl_per_90', 0):.2f}",
            "similarity": f"{row['Similarity']:.1f}"
        })
        
    # ส่งกลับทั้ง Target และ Results
    return {
        "target": target_info, 
        "results": response_data
    }
    
# --- 4. ROUTE: แสดงหน้าเว็บ (HTML) ---
@app.get("/", response_class=HTMLResponse)
async def read_root():
    # 1. ระบุตำแหน่งไฟล์ index.html (ให้อยู่ระดับเดียวกับ app.py)
    html_path = os.path.join(base_dir, "index.html")
    
    # 2. เช็กว่ามีไฟล์จริงไหม
    if os.path.exists(html_path):
        # 3. แก้ตรงนี้! ให้เปิดไฟล์จาก html_path โดยตรง (ไม่ต้องมี templates/)
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
            
    # ถ้าหาไม่เจอ ให้ Print บอกว่าในโฟลเดอร์มีไฟล์อะไรบ้าง (ไว้ดู Log แก้บั๊ก)
    return f"Error: index.html not found at {html_path}. Files inside root: {os.listdir(base_dir)}"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)