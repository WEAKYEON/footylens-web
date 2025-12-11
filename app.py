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
    if pd.isna(row['Pos']): return "General Player"
    
    pos = str(row['Pos']).split(',')[0].strip()

    # GK
    if pos == 'GK': return 'Shot Stopper'

    # DEFENDERS
    if pos == 'DF':
        is_high_passer = (row['PrgP_per_90'] > 5.0)
        is_hard_worker = (row['Def_Workrate'] > 3.6)
        if is_high_passer and is_hard_worker: return "Inverted Fullback"

        if (row['PrgP_per_90'] > 5.5): return "Ball-Playing Defender"
        if (row['Def_Workrate'] > 5.0): return "Defensive Fullback"

        is_creator = (row['SCA_per_90'] > 2.0)
        is_carrier = (row['PrgC_per_90'] > 2.2) 
        if is_creator or is_carrier: return "Attacking Fullback"

        if (row['PrgP_per_90'] > 4.5): return "Ball-Playing Defender"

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
if not df.empty:
    df['Archetype'] = df.apply(get_detailed_role_v42, axis=1)

# --- 2. API MODEL ---
class SearchRequest(BaseModel):
    name: str
    position: str = "All"
    team: str = ""

class PlayerDetailRequest(BaseModel):
    name: str
    team: str = ""

# --- 3. API LOGIC ---

# ✅ API 1: ค้นหานักเตะ (Search)
@app.post("/api/search")
async def search_player(req: SearchRequest):
    if df.empty: return {"results": []}
    
    search_name = req.name.lower()
    search_team = req.team.lower()
    
    # 1. หาคนต้นแบบ
    target = df[df['Player'].str.lower().str.contains(search_name, na=False)]
    if search_team and not target.empty:
        target = target[target['Squad'].str.lower().str.contains(search_team, na=False)]
    
    if target.empty: return {"target": None}

    target_row = target.iloc[0]
    target_idx = target.index[0]
    target_role = target_row['Archetype']

    target_info = {
        "name": target_row['Player'],
        "cluster": target_role,
        "squad": target_row['Squad'],
        "age": int(target_row['Age']),
        "position": target_row.get('Pos', req.position)
    }

    # เลือกสถิติโชว์ตาม Role
    role_lower = target_role.lower()
    stat1_col, stat1_label = 'Gls_per_90', 'Gls/90'
    stat2_col, stat2_label = 'Ast_per_90', 'Ast/90'

    if any(x in role_lower for x in ['striker', 'forward', 'poacher', 'target', 'scoring']):
        stat1_col, stat1_label = 'Gls_per_90', 'Goals'
        stat2_col, stat2_label = 'xG_per_90', 'xG'
    elif any(x in role_lower for x in ['playmaker', 'attacking mid', 'creative', 'winger']):
        stat1_col, stat1_label = 'Ast_per_90', 'Assists'
        stat2_col, stat2_label = 'SCA_per_90', 'SCA'
    elif any(x in role_lower for x in ['central mid', 'deep-lying', 'ball-playing']):
        stat1_col, stat1_label = 'PrgP_per_90', 'Prog.Pass'
        stat2_col, stat2_label = 'PrgC_per_90', 'Prog.Carry'
    elif any(x in role_lower for x in ['defender', 'defensive', 'stopper', 'back']):
        stat1_col, stat1_label = 'Tkl_per_90', 'Tackles'
        stat2_col, stat2_label = 'Int_per_90', 'Intercepts'

    dynamic_headers = {"stat1": stat1_label, "stat2": stat2_label}

    # 2. คำนวณความเหมือน
    target_vector = X_scaled[target_idx].reshape(1, -1)
    sim_scores = cosine_similarity(target_vector, X_scaled)[0]
    
    results_df = df.copy()
    results_df['Similarity'] = sim_scores * 100
    
    # กรอง Role เดียวกัน
    results_df = results_df[results_df['Archetype'] == target_role]

    # กรอง Position ตาม Dropdown
    if req.position != "All":
        results_df = results_df[results_df['Pos'].astype(str).str.contains(req.position, case=False, na=False)]
    
    # เรียงลำดับความเหมือน
    base_results = results_df.sort_values('Similarity', ascending=False)

    # --- Similar Players (ตัดตัวเองออก + เอาแค่ 5 คน) ---
    similar_df = base_results[base_results['Player'] != target_row['Player']].head(5)
    
    # --- Wonderkids (อายุ <= 23 + ตัดตัวเองออก + เอาแค่ 5 คน) ---
    wonder_df = base_results[
        (base_results['Age'] <= 23) & 
        (base_results['Player'] != target_row['Player'])
    ].head(5) # <-- ตัดชั้นที่ 1

    def format_results(dataframe):
        data_list = []
        for _, row in dataframe.iterrows():
            data_list.append({
                "name": row['Player'],
                "team": row['Squad'],
                "cluster": row['Archetype'], 
                "age": int(row['Age']),
                "val1": f"{row.get(stat1_col, 0):.2f}",
                "val2": f"{row.get(stat2_col, 0):.2f}",
                "similarity": f"{row['Similarity']:.1f}"
            })
        return data_list

    return {
        "target": target_info,
        "headers": dynamic_headers,
        "similar": format_results(similar_df)[:5],    # <-- ตัดชั้นที่ 2 (ชัวร์สุดๆ)
        "wonderkids": format_results(wonder_df)[:5]   # <-- ตัดชั้นที่ 2 (ชัวร์สุดๆ)
    }

# ✅ API 2: ดึงรายละเอียดนักเตะ (Player Details)
@app.post("/api/player_details")
async def get_player_details(req: PlayerDetailRequest):
    if df.empty: return {}
    
    target = df[
        (df['Player'] == req.name) & 
        (df['Squad'] == req.team)
    ]
    
    if target.empty:
        target = df[df['Player'] == req.name]
        if target.empty: return {}

    row = target.iloc[0]
    
    return {
        "name": row['Player'],
        "team": row['Squad'],
        "nation": row.get('Nation', '-').split(' ')[-1],
        "pos": row['Pos'] if row['Pos'] != 0 else "-",
        "age": int(row['Age']),
        "matches": int(row.get('Starts', 0)),
        "minutes": int(row.get('Min', 0)),
        "cluster": row.get('Archetype', 'General'),
        "gls": round(row.get('Gls_per_90', 0), 2),
        "xg": round(row.get('xG_per_90', 0), 2),
        "sh": round(row.get('Sh_per_90', 0), 2),
        "ast": round(row.get('Ast_per_90', 0), 2),
        "xa": round(row.get('xA_per_90', 0), 2),
        "sca": round(row.get('SCA_per_90', 0), 2),
        "prg_p": round(row.get('PrgP_per_90', 0), 2),
        "prg_c": round(row.get('PrgC_per_90', 0), 2),
        "succ_drib": round(row.get('Drib_Succ_per_90', 0), 2) if 'Drib_Succ_per_90' in row else 0,
        "touches": round(row.get('Touches_per_90', 0), 0) if 'Touches_per_90' in row else 0,
        "tkl": round(row.get('Tkl_per_90', 0), 2),
        "int": round(row.get('Int_per_90', 0), 2),
        "blocks": round(row.get('Blocks_per_90', 0), 2) if 'Blocks_per_90' in row else 0,
        "aer_won": round(row.get('Aer_Won_per_90', 0), 2) if 'Aer_Won_per_90' in row else 0,
    }

# ✅ API 3: Rankings (Top 10)
@app.get("/api/rankings")
async def get_rankings(position: str = "All"):
    if df.empty: return {"labels": [], "teams": [], "scores": []}
    
    # ... (ส่วนกรอง position และคำนวณคะแนน เหมือนเดิม ไม่ต้องแก้) ...
    scorer = df.copy()
    if position != "All":
        scorer = scorer[scorer['Pos'].astype(str).str.contains(position, case=False, na=False)]

    if scorer.empty: return {"labels": [], "teams": [], "scores": []}

    cols = ['Gls_per_90', 'Ast_per_90', 'SCA_per_90', 'PrgP_per_90', 'Tkl_per_90', 'Int_per_90']
    for col in cols:
        if col in scorer.columns:
            max_val = scorer[col].max()
            min_val = scorer[col].min()
            scorer[col] = (scorer[col] - min_val) / (max_val - min_val) if max_val > min_val else 0

    scorer['AI_Score'] = (
        scorer.get('Gls_per_90', 0) * 20 + 
        scorer.get('Ast_per_90', 0) * 15 + 
        scorer.get('SCA_per_90', 0) * 15 + 
        scorer.get('PrgP_per_90', 0) * 15 + 
        scorer.get('Tkl_per_90', 0) * 15 + 
        scorer.get('Int_per_90', 0) * 20
    )
    
    top_10 = scorer.sort_values('AI_Score', ascending=False).head(10)
    
    return {
        "labels": top_10['Player'].tolist(),
        "teams": top_10['Squad'].tolist(), 
        "scores": top_10['AI_Score'].round(1).tolist()
    }

# ✅ API 4: Team of the Season (แก้ให้ส่ง object {name, team})
@app.get("/api/best_xi")
async def get_best_xi():
    if df.empty: return {}
    
    # ... (ส่วนเตรียมข้อมูล elite_players และ scores เหมือนเดิม) ...
    if 'Min' in df.columns:
        elite_players = df[df['Min'] > 900].copy()
    else:
        elite_players = df.copy()

    cols = ['Gls_per_90', 'Ast_per_90', 'SCA_per_90', 'PrgP_per_90', 'PrgC_per_90', 'Tkl_per_90', 'Int_per_90', 'Def_Workrate']
    for col in cols:
        if col in elite_players.columns:
            max_val = elite_players[col].max()
            min_val = elite_players[col].min()
            elite_players[col] = (elite_players[col] - min_val) / (max_val - min_val) if max_val > min_val else 0

    elite_players['Att_Score'] = (elite_players.get('Gls_per_90', 0) * 40 + elite_players.get('Ast_per_90', 0) * 30 + elite_players.get('SCA_per_90', 0) * 30)
    elite_players['Def_Score'] = (elite_players.get('Tkl_per_90', 0) * 40 + elite_players.get('Int_per_90', 0) * 40 + elite_players.get('Def_Workrate', 0) * 20)
    elite_players['Play_Score'] = (elite_players.get('PrgP_per_90', 0) * 40 + elite_players.get('PrgC_per_90', 0) * 30 + elite_players.get('SCA_per_90', 0) * 30)

    team_xi = {}
    used_players = set()

    # แก้ไข Helper ให้ส่งกลับเป็น Dict {name, team}
    def get_player(allowed_roles, score_col, count=1):
        candidates = elite_players[
            elite_players['Archetype'].isin(allowed_roles) & 
            (~elite_players['Player'].isin(used_players))
        ]
        candidates = candidates.sort_values(score_col, ascending=False)
        
        selected = []
        for _, row in candidates.iterrows():
            # ✅ เก็บทั้งชื่อและทีม
            selected.append({"name": row['Player'], "team": row['Squad']})
            used_players.add(row['Player'])
            if len(selected) == count: break
        
        # ถ้าคนไม่ครบ ใส่ Dummy
        while len(selected) < count: selected.append({"name": "-", "team": ""})
        return selected

    # 1. STARTING XI
    team_xi['GK'] = get_player(['Shot Stopper'], 'Play_Score')[0]
    cbs = get_player(['Ball-Playing Defender', 'Stopper Defender'], 'Def_Score', count=2)
    team_xi['CB1'], team_xi['CB2'] = cbs[0], cbs[1]
    fbs = get_player(['Inverted Fullback', 'Attacking Fullback', 'Defensive Fullback'], 'Play_Score', count=2)
    team_xi['LB'], team_xi['RB'] = fbs[0], fbs[1]
    team_xi['CDM'] = get_player(['Defensive Midfielder'], 'Def_Score')[0]
    cms = get_player(['Central Midfielder', 'Deep-Lying Playmaker'], 'Play_Score', count=2)
    team_xi['CM1'], team_xi['CM2'] = cms[0], cms[1]
    wingers = get_player(['Scoring Winger', 'Wide Playmaker', 'Attacking Midfielder'], 'Att_Score', count=2)
    team_xi['LW'], team_xi['RW'] = wingers[0], wingers[1]
    team_xi['ST'] = get_player(['Complete Forward', 'Target Man', 'Poacher'], 'Att_Score')[0]

    # 2. SUBSTITUTES (เพิ่มมาให้แล้ว)
    team_xi['SUB_GK'] = get_player(['Shot Stopper'], 'Play_Score')[0]
    team_xi['SUB_DF1'] = get_player(['Ball-Playing Defender', 'Stopper Defender'], 'Def_Score')[0]
    team_xi['SUB_DF2'] = get_player(['Inverted Fullback', 'Attacking Fullback', 'Defensive Fullback'], 'Play_Score')[0]
    team_xi['SUB_MF1'] = get_player(['Defensive Midfielder'], 'Def_Score')[0]
    team_xi['SUB_MF2'] = get_player(['Attacking Midfielder', 'Wide Playmaker', 'Central Midfielder'], 'Play_Score')[0]
    team_xi['SUB_FW1'] = get_player(['Scoring Winger', 'Wide Playmaker'], 'Att_Score')[0]
    team_xi['SUB_FW2'] = get_player(['Complete Forward', 'Target Man', 'Poacher'], 'Att_Score')[0]

    return team_xi

# --- [NEW] API: Suggest Players (Autocomplete) ---
# ✅ API 5: Suggest Players (Autocomplete) - แก้ให้ส่งชื่อทีมด้วย
@app.get("/api/suggest")
async def suggest_players(q: str = ""):
    if not q or df.empty: return []
    
    # 1. ค้นหาชื่อที่มีคำที่พิมพ์
    matches = df[df['Player'].str.lower().str.contains(q.lower(), na=False)]
    
    # 2. เรียงลำดับตามนาทีที่ลงเล่น
    if 'Min' in df.columns:
        matches = matches.sort_values('Min', ascending=False)
    
    # 3. เลือกมา 8 คน (เอาทั้ง Player และ Squad)
    results = matches[['Player', 'Squad']].head(8).to_dict(orient='records')
    
    # 4. ส่งกลับเป็น List ของ Object
    return [{"name": r['Player'], "team": r['Squad']} for r in results]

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