# app.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import uvicorn

# --- 1. SETUP & LOAD DATA ---
app = FastAPI()

# โหลดข้อมูล (แก้ path ให้ตรงกับไฟล์ csv ของคุณ)
# แนะนำให้ใช้ไฟล์ที่ Process มาเสร็จแล้ว (มี Cluster, มี Archetype แล้ว)
df = pd.read_csv("players_data.csv") 

# เตรียม Features สำหรับคำนวณ (ทำเหมือนใน Notebook)
# ตัวอย่าง: เลือกเฉพาะคอลัมน์ตัวเลขมาทำ Similarity
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# ตัดพวก ID หรือ Age ออกถ้าไม่จำเป็น
features_to_use = [c for c in numeric_cols if 'per_90' in c or 'Workrate' in c] 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features_to_use].fillna(0))

# --- 2. API MODEL (รับข้อมูลจาก JS) ---
class SearchRequest(BaseModel):
    name: str
    position: str = "MF" # Default

# --- 3. API LOGIC (สมองของ AI) ---
@app.post("/api/search")
async def search_player(req: SearchRequest):
    search_name = req.name.lower()
    
    # หาชื่อนักเตะ
    # (Logic เดียวกับ find_similar_players_smart ใน Notebook)
    target = df[df['Player'].str.lower().str.contains(search_name)]
    
    if target.empty:
        return {"results": []} # ไม่เจอส่งตัวเปล่า

    # ดึง index คนต้นแบบ
    target_idx = target.index[0]
    target_vector = X_scaled[target_idx].reshape(1, -1)
    
    # คำนวณความเหมือน
    sim_scores = cosine_similarity(target_vector, X_scaled)[0]
    
    # สร้าง DataFrame ผลลัพธ์
    results_df = df.copy()
    results_df['Similarity'] = sim_scores * 100
    
    # กรองเอา Top 5 (ไม่เอาตัวเอง)
    top_5 = results_df.sort_values('Similarity', ascending=False).iloc[1:6]
    
    # แปลงเป็น JSON เพื่อส่งกลับไปหน้าเว็บ
    # ต้อง mapping ชื่อ key ให้ตรงกับที่ javascript รอรับ (name, team, similarity)
    response_data = []
    for _, row in top_5.iterrows():
        response_data.append({
            "name": row['Player'],
            "team": row['Squad'],
            "similarity": f"{row['Similarity']:.1f}"
        })
        
    return {"results": response_data}

# --- 4. SERVE HTML (หน้าบ้าน) ---
@app.get("/", response_class=HTMLResponse)
async def read_root():
    # อ่านไฟล์ index.html ส่งไปให้ Browser
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# สำหรับรัน Local test (ถ้าใช้ HF Docker ไม่ต้องแก้ตรงนี้)
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)