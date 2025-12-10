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
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, "players_data.csv")

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    df = df.fillna(0)
    print("✅ Loaded Database Successfully")
else:
    print("❌ Error: players_data.csv not found!")
    df = pd.DataFrame()

# เตรียม Features
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
features = [c for c in numeric_cols if 'per_90' in c or 'Workrate' in c]

if not df.empty and features:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
else:
    X_scaled = np.array([])

# --- [NEW] LOGIC V42: ฟังก์ชันระบุ Role ฉบับสมบูรณ์ ---
def get_detailed_role_v42(row):
    # ป้องกัน Error กรณี Pos เป็น NaN หรือไม่ใช่ String
    if pd.isna(row['Pos']): return "General Player"
    
    pos = str(row['Pos']).split(',')[0].strip()

    # GK
    if pos == 'GK': return 'Shot Stopper'

    # DEFENDERS
    if pos == 'DF':
        # 1. Inverted Fullback
        is_high_passer = (row['PrgP_per_90'] > 5.0)
        is_hard_worker = (row['Def_Workrate'] > 3.6)
        if is_high_passer and is_hard_worker: return "Inverted Fullback"

        # 2. Elite Ball-Playing Defender (Bastoni Rule)
        if (row['PrgP_per_90'] > 5.5): return "Ball-Playing Defender"

        # 3. Elite Defensive Fullback (Wan-Bissaka Rule)
        if (row['Def_Workrate'] > 5.0): return "Defensive Fullback"

        # 4. Attacking Fullback
        is_creator = (row['SCA_per_90'] > 2.0)
        is_carrier = (row['PrgC_per_90'] > 2.2) 
        if is_creator or is_carrier: return "Attacking Fullback"

        # 5. Standard BPD
        if (row['PrgP_per_90'] > 4.5): return "Ball-Playing Defender"

        # 6. Defensive Fullback (Standard)
        is_workhorse_fb = (row['Def_Workrate'] > 4.0) 
        is_std_fb = (row['PrgC_per_90'] > 1.0)
        if is_workhorse_fb or is_std_fb: return "Defensive Fullback"

        return "Stopper Defender"

    # MIDFIELDERS
    if pos == 'MF':
        is_controller = (row['Gls_per_90'] < 0.15) and (row['PrgP_per_90'] > 8.0)
        if is_controller: return "Central Midfielder"

        is_god_tier = (row['SCA_per_90'] > 4.5) or (row['PrgP_per_90'] > 8.0 and row['SCA_per_90'] > 4.0)
        is_carrier_am = (row['PrgC_per_90'] > 3.2) and (row['PrgP_per_90'] > 6.0)
        is_dynamic_creator = (row['SCA_per_90'] > 3.5) and (row['PrgP_per_90'] > 6.5) and (row['PrgC_per_90'] > 2.0)
        is_std_creator = (row['Gls_per_90'] + row['Ast_per_90'] > 0.45) and (row['PrgP_per_90'] > 3.8 or row['PrgC_per_90'] > 2.0) and (row['Def_Workrate'] < 3.2)
        
        if (is_god_tier or is_carrier_am or is_dynamic_creator or is_std_creator):
            return "Attacking Midfielder"

        is_extreme_carry = (row['PrgC_per_90'] > 3.5) 
        is_high_creator = (row['SCA_per_90'] > 3.2) or (row['PrgP_per_90'] > 4.5)
        is_low_scorer = (row['Gls_per_90'] < 0.30)
        
        if is_extreme_carry and is_high_creator and is_low_scorer:
             return "Wide Playmaker"

        if row['PrgC_per_90'] > 4.0: return "Scoring Winger"

        is_high_passer = row['PrgP_per_90'] > 7.0
        is_low_scorer = row['Gls_per_90'] < 0.20
        is_static = row['PrgC_per_90'] < 2.0
        if is_high_passer and is_low_scorer and is_static: return "Deep-Lying Playmaker"

        if row['Def_Workrate'] > 4.5: return "Defensive Midfielder"
        return "Central Midfielder"

    # FORWARDS
    if pos == 'FW':
        is_playmaker_fwd = (row['PrgP_per_90'] > 3.2) and (row['PrgC_per_90'] > 2.5) and \
                           (row['PrgC_per_90'] < 4.5) and (row['Gls_per_90'] < 0.45)
        if is_playmaker_fwd: return "Attacking Midfielder" 

        is_carry_winger = row['PrgC_per_90'] > 2.0
        if is_carry_winger: 
            is_very_creative = (row['SCA_per_90'] > 3.5) or (row['PrgP_per_90'] > 3.0)
            is_elite_scorer = (row['Gls_per_90'] > 0.50)
            if is_very_creative and not is_elite_scorer: return "Wide Playmaker" 
            return "Scoring Winger"

        if row['Gls_per_90'] > 0.68: return "Complete Forward"
        if row['Sh_per_90'] > 4.0: return "Target Man"
        
        is_hold_up = (row['PrgC_per_90'] > 1.0) and (row['PrgC_per_90'] < 2.2)
        is_pure_target = (row['PrgP_per_90'] < 1.8)
        if is_hold_up and is_pure_target: return "Target Man"

        is_static_target = (row['PrgC_per_90'] < 1.0) and (row['Gls_per_90'] > 0.55)
        if is_static_target: return "Target Man"

        is_runner = (row['PrgC_per_90'] > 1.6) and (row['PrgC_per_90'] <= 2.1)
        is_finisher = (row['Gls_per_90'] > 0.5)
        if is_runner and is_finisher: return "Poacher"

        if row['PrgC_per_90'] <= 1.0: return "Poacher"
        return "Complete Forward"

    return "General Player"

# --- คำนวณ Role ใหม่ทุกครั้งที่เริ่ม App ---
# (สำคัญ: ถ้า CSV เก่ายังเป็น Role เดิม บรรทัดนี้จะอัปเดตให้เป็น V42)
if not df.empty:
    df['Archetype'] = df.apply(get_detailed_role_v42, axis=1)

# --- 2. API MODEL ---
class SearchRequest(BaseModel):
    name: str
    position: str = "MF"

# --- 3. API LOGIC ---
# ในไฟล์ app.py แก้ไขฟังก์ชัน search_player

@app.post("/api/search")
async def search_player(req: SearchRequest):
    if df.empty: return {"results": []}
    
    search_name = req.name.lower()
    
    # 1. หาคนต้นแบบ
    target = df[df['Player'].str.lower().str.contains(search_name, na=False)]
    if target.empty: return {"target": None} # ไม่เจอส่งกลับแบบนี้

    target_row = target.iloc[0]
    target_idx = target.index[0]
    target_role = target_row['Archetype']

    target_info = {
        "name": target_row['Player'],
        "cluster": target_role,
        "position": target_row.get('Pos', req.position),
        "squad": target_row['Squad'],
        "age": int(target_row['Age'])
    }

    # 2. คำนวณความเหมือน
    target_vector = X_scaled[target_idx].reshape(1, -1)
    sim_scores = cosine_similarity(target_vector, X_scaled)[0]
    
    results_df = df.copy()
    results_df['Similarity'] = sim_scores * 100
    
    # กรอง Role เดียวกันก่อนเลย (จะได้เร็ว)
    base_results = results_df[results_df['Archetype'] == target_role]

    # --- LIST 1: SIMILAR PLAYERS (ไม่สนอายุ, เอาคนเหมือนที่สุด) ---
    similar_df = base_results.sort_values('Similarity', ascending=False)
    similar_df = similar_df[similar_df['Player'] != target_row['Player']].head(5) # ตัดตัวเองออก
    
    # --- LIST 2: WONDERKIDS (อายุ <= 23, เอาคนเหมือนที่สุด) ---
    wonder_df = base_results[base_results['Age'] <= 23].sort_values('Similarity', ascending=False)
    wonder_df = wonder_df[wonder_df['Player'] != target_row['Player']].head(5) # ตัดตัวเองออก

    # ฟังก์ชันช่วยแปลง DataFrame เป็น List of Dicts
    def format_results(dataframe):
        data_list = []
        for _, row in dataframe.iterrows():
            data_list.append({
                "name": row['Player'],
                "team": row['Squad'],
                "position": row.get('Pos', req.position),
                "cluster": row['Archetype'],
                "age": int(row['Age']), # เพิ่มอายุ
                "gls": f"{row.get('Gls_per_90', 0):.2f}",
                "ast": f"{row.get('Ast_per_90', 0):.2f}",
                "tkl": f"{row.get('Tkl_per_90', 0):.2f}",
                "similarity": f"{row['Similarity']:.1f}"
            })
        return data_list

    # ส่งกลับทีเดียว 2 ชุด
    return {
        "target": target_info,
        "similar": format_results(similar_df),     # ชุดที่ 1
        "wonderkids": format_results(wonder_df)    # ชุดที่ 2
    }

# --- 4. ROUTE: แสดงหน้าเว็บ ---
@app.get("/", response_class=HTMLResponse)
async def read_root():
    html_path = os.path.join(base_dir, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return f"Error: index.html not found at {html_path}"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)