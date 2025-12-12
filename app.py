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

# เตรียม Features (เพิ่ม GK Stats และ New Stats)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
features = [c for c in numeric_cols if 'per_90' in c or 'Workrate' in c or 'Ratio' in c or 'Aerial' in c or 'GK' in c or 'Save' in c]

if not df.empty and features:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])
else:
    X_scaled = np.array([])

def get_detailed_role_v57(row):
    if pd.isna(row['Pos']): return "General Player"
    pos = str(row['Pos']).split(',')[0].strip()

    # ... (GK & DF Logic คงเดิม) ...
    # ========== 0. GOALKEEPERS ==========
    if pos == 'GK':
        if row.get('GK_Sweeper_Ability', 0) > 1.2: return 'Sweeper Keeper'
        return 'Shot Stopper'

    # ========== DEFENDERS (DF) ==========
    if pos == 'DF':
        is_crosser = row.get('Crs_per_90', 0) > 1.5
        is_strong_air = (row.get('Aerial_Dominance', 0) > 1.5) and (not is_crosser)
        
        if (row['PrgP_per_90'] > 5.0) and (row['Def_Workrate'] > 3.6) and not is_strong_air: return "Inverted Fullback"
        if (row['PrgP_per_90'] > 5.5) and not is_crosser: return "Ball-Playing Defender"
        if (row['Def_Workrate'] > 5.0) and not is_strong_air: return "Defensive Fullback"

        is_creator = (row['SCA_per_90'] > 2.0)
        is_carrier = (row['PrgC_per_90'] > 2.2)
        if (is_creator or is_carrier or is_crosser) and not is_strong_air: return "Attacking Fullback"

        is_modern_bpd = (row['PrgP_per_90'] > 3.0) and (row['PrgC_per_90'] > 1.0)
        if is_modern_bpd and not is_crosser: return "Ball-Playing Defender"

        if (row['PrgP_per_90'] > 4.5): return "Ball-Playing Defender"
        
        is_workhorse_fb = (row['Def_Workrate'] > 4.0)
        is_std_fb = (row['PrgC_per_90'] > 1.0)
        if (is_workhorse_fb or is_std_fb) and not is_strong_air: return "Defensive Fullback"

        return "Stopper Defender"

    # ========== MIDFIELDERS (MF) ==========
    if pos == 'MF':
        # 1. 🟢 [FIX] Defensive Midfielder (The Destroyer)
        # เพิ่มเงื่อนไข: ต้องไม่ใช่ตัวสร้างสรรค์เกม (SCA < 3.2)
        if (row['Def_Workrate'] > 4.5) and (row['SCA_per_90'] < 3.2): 
            return "Defensive Midfielder"

        # 2. Central Midfielder (The Engine)
        is_engine = (row['Def_Workrate'] > 3.6) and (row['PrgC_per_90'] < 2.0)
        if is_engine: return "Central Midfielder"

        # 3. Central Midfielder (Deep Controller)
        is_deep_controller = (row['Gls_per_90'] < 0.15) and \
                             (row['PrgP_per_90'] > 5.5) and \
                             (row['SCA_per_90'] < 3.6)
        if is_deep_controller: return "Central Midfielder"

        is_controller = (row['Gls_per_90'] < 0.15) and (row['PrgP_per_90'] > 8.0)
        if is_controller: return "Central Midfielder"

        # 4. Attacking Midfielder Check
        is_god_tier = (row['SCA_per_90'] > 4.5)
        if is_god_tier: return "Attacking Midfielder"

        # Damsgaard (SCA 3.7, PrgP 7.2) จะมาตกที่นี่
        is_creative_passer = (row['SCA_per_90'] > 3.5) and (row['PrgP_per_90'] > 5.0)
        if is_creative_passer: return "Attacking Midfielder"

        is_carrier_am = (row['PrgC_per_90'] > 3.2) and (row['PrgP_per_90'] > 6.0)
        if is_carrier_am: return "Attacking Midfielder"
        
        is_extreme_carry = (row['PrgC_per_90'] > 3.5)
        is_high_creator = (row['SCA_per_90'] > 3.2)
        if is_extreme_carry and is_high_creator: return "Wide Playmaker"

        if row['PrgC_per_90'] > 4.0: return "Scoring Winger"

        is_high_passer = row['PrgP_per_90'] > 7.0
        is_static = row['PrgC_per_90'] < 2.0
        if is_high_passer and is_static: return "Deep-Lying Playmaker"

        if row['Def_Workrate'] > 3.8: return "Defensive Midfielder" 
        return "Central Midfielder"

    # ========== FORWARDS (FW) ==========
    if pos == 'FW':
        is_aerial_monster = row.get('Aerial_Dominance', 0) > 3.5
        if is_aerial_monster: return "Target Man"

        is_carry = row['PrgC_per_90'] > 2.0
        is_crosser = row.get('Crs_per_90', 0) > 1.2
        is_scorer = (row['Gls_per_90'] > 0.32) or (row['Sh_per_90'] > 2.4)

        if is_carry and (is_crosser or is_scorer): 
            if is_scorer: return "Scoring Winger"
            return "Wide Playmaker"

        is_playmaker_fwd = (row['PrgP_per_90'] > 3.2) and (row['Gls_per_90'] < 0.45)
        if is_playmaker_fwd: return "Attacking Midfielder" 

        if row['Gls_per_90'] > 0.68: return "Complete Forward"
        
        is_pure_target = (row['PrgP_per_90'] < 1.8) and (row['PrgC_per_90'] < 2.0) and (row.get('Aerial_Dominance', 0) > 2.1)
        if is_pure_target: return "Target Man"

        is_high_volume = (row['Sh_per_90'] > 2.4) and (row['PrgC_per_90'] < 2.2)
        is_clinical = (row['Gls_per_90'] > 0.45) and (row['PrgC_per_90'] < 1.8)
        if is_high_volume or is_clinical: return "Poacher"

        if row['PrgC_per_90'] <= 1.5: return "Poacher"
        
        return "Complete Forward"

    return "General Player"
# คำนวณ Role ใหม่ทุกครั้งที่เริ่ม App
if not df.empty:
    df['Archetype'] = df.apply(get_detailed_role_v57, axis=1)

# --- 2. API MODELS ---
class SearchRequest(BaseModel):
    name: str
    position: str = "All"
    team: str = ""

class PlayerDetailRequest(BaseModel):
    name: str
    team: str = ""

# --- 3. API LOGIC ---

@app.post("/api/search")
async def search_player(req: SearchRequest):
    if df.empty: return {"results": []}
    
    search_name = req.name.lower()
    search_team = req.team.lower()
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

    # เลือกสถิติโชว์ตาม Role (New Logic)
    role_lower = target_role.lower()
    stat1_col, stat1_label = 'Gls_per_90', 'Gls/90'
    stat2_col, stat2_label = 'Ast_per_90', 'Ast/90'

    if 'keeper' in role_lower:
        stat1_col, stat1_label = 'Save%', 'Save%'
        stat2_col, stat2_label = 'PSxG+/-', 'PSxG+/-'
    elif 'winger' in role_lower:
        stat1_col, stat1_label = 'Succ_per_90', 'Dribbles'
        stat2_col, stat2_label = 'Crs_per_90', 'Crosses'
    elif any(x in role_lower for x in ['striker', 'forward', 'poacher', 'target']):
        stat1_col, stat1_label = 'Gls_per_90', 'Goals'
        stat2_col, stat2_label = 'xG_per_90', 'xG'
    elif any(x in role_lower for x in ['playmaker', 'attacking mid', 'creative']):
        stat1_col, stat1_label = 'Ast_per_90', 'Assists'
        stat2_col, stat2_label = 'SCA_per_90', 'SCA'
    elif any(x in role_lower for x in ['central mid', 'deep-lying', 'ball-playing']):
        stat1_col, stat1_label = 'PrgP_per_90', 'Prog.Pass'
        stat2_col, stat2_label = 'PrgC_per_90', 'Prog.Carry'
    elif any(x in role_lower for x in ['defender', 'defensive', 'stopper', 'back']):
        stat1_col, stat1_label = 'Tkl_per_90', 'Tackles'
        stat2_col, stat2_label = 'Int_per_90', 'Intercepts'

    dynamic_headers = {"stat1": stat1_label, "stat2": stat2_label}

    target_vector = X_scaled[target_idx].reshape(1, -1)
    sim_scores = cosine_similarity(target_vector, X_scaled)[0]
    
    results_df = df.copy()
    results_df['Similarity'] = sim_scores * 100
    results_df = results_df[results_df['Archetype'] == target_role]

    if req.position != "All":
        results_df = results_df[results_df['Pos'].astype(str).str.contains(req.position, case=False, na=False)]
    
    base_results = results_df.sort_values('Similarity', ascending=False)
    similar_df = base_results[base_results['Player'] != target_row['Player']].head(5)
    
    wonder_df = base_results[
        (base_results['Age'] <= 23) & 
        (base_results['Player'] != target_row['Player'])
    ].head(5)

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
        "similar": format_results(similar_df)[:5], 
        "wonderkids": format_results(wonder_df)[:5] 
    }

# ✅ API 2: ดึงรายละเอียดนักเตะ (เพิ่ม Percentiles สำหรับ Radar)
@app.post("/api/player_details")
async def get_player_details(req: PlayerDetailRequest):
    if df.empty: return {}
    target = df[(df['Player'] == req.name) & (df['Squad'] == req.team)]
    if target.empty: target = df[df['Player'] == req.name]
    if target.empty: return {}

    row = target.iloc[0]
    
    # ฟังก์ชันคำนวณ Percentile (เทียบกับนักเตะทั้งหมดใน DB)
    def get_pct(col, val):
        if col not in df.columns: return 0
        return int((df[col] < val).mean() * 100)

    # เตรียมข้อมูลดิบ
    details = {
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
        "succ_drib": round(row.get('Succ_per_90', 0), 2),
        "touches": round(row.get('Touches_per_90', 0), 0),
        "tkl": round(row.get('Tkl_per_90', 0), 2),
        "int": round(row.get('Int_per_90', 0), 2),
        "blocks": round(row.get('Blocks_per_90', 0), 2),
        "aer_won": round(row.get('Aerial_Dominance', 0), 2),
        "gk_save_pct": round(row.get('Save%', 0), 1),
        "gk_psxg": round(row.get('PSxG+/-', 0), 2),
        "gk_cs": int(row.get('CS', 0)),
        "gk_opa": round(row.get('GK_Sweeper_Ability', 0), 2),
    }

    # ✅ เพิ่ม Percentile Data (0-100) สำหรับวาดกราฟ
    # แบ่งตามกลุ่มตำแหน่งเพื่อให้กราฟแฟร์ขึ้น (Optional: เทียบกับ All ก็ได้ถ้าง่ายกว่า)
    # ในที่นี้เทียบกับ All เพื่อความรวดเร็วและเห็นภาพรวม
    details["radar"] = {
        "Attacking": get_pct('Gls_per_90', row.get('Gls_per_90', 0)),
        "xG": get_pct('xG_per_90', row.get('xG_per_90', 0)),
        "Shooting": get_pct('Sh_per_90', row.get('Sh_per_90', 0)),
        "Creativity": get_pct('SCA_per_90', row.get('SCA_per_90', 0)),
        "Passing": get_pct('PrgP_per_90', row.get('PrgP_per_90', 0)),
        "Carrying": get_pct('PrgC_per_90', row.get('PrgC_per_90', 0)),
        "Dribbling": get_pct('Succ_per_90', row.get('Succ_per_90', 0)),
        "Defending": get_pct('Tkl_per_90', row.get('Tkl_per_90', 0)),
        "Physical": get_pct('Aerial_Dominance', row.get('Aerial_Dominance', 0)),
        
        # GK Specific
        "ShotStopping": get_pct('PSxG+/-', row.get('PSxG+/-', 0)),
        "Sweeping": get_pct('GK_Sweeper_Ability', row.get('GK_Sweeper_Ability', 0)),
        "Distribution": get_pct('PrgP_per_90', row.get('PrgP_per_90', 0)) # GK Use Pass
    }

    return details
    

@app.get("/api/rankings")
async def get_rankings(position: str = "All"):
    if df.empty: return {"labels": [], "teams": [], "scores": []}
    scorer = df.copy()
    if position != "All":
        scorer = scorer[scorer['Pos'].astype(str).str.contains(position, case=False, na=False)]
    if scorer.empty: return {"labels": [], "teams": [], "scores": []}

    cols = ['Gls_per_90', 'Ast_per_90', 'SCA_per_90', 'PrgP_per_90', 'Tkl_per_90', 'Int_per_90', 'Save%', 'PSxG+/-']
    for col in cols:
        if col in scorer.columns:
            max_val = scorer[col].max()
            min_val = scorer[col].min()
            scorer[col] = (scorer[col] - min_val) / (max_val - min_val) if max_val > min_val else 0

    # AI Score Formula (Updated for GK)
    scorer['AI_Score'] = (
        scorer.get('Gls_per_90', 0) * 20 + 
        scorer.get('Ast_per_90', 0) * 15 + 
        scorer.get('SCA_per_90', 0) * 15 + 
        scorer.get('PrgP_per_90', 0) * 15 + 
        scorer.get('Tkl_per_90', 0) * 15 + 
        scorer.get('Int_per_90', 0) * 20 +
        scorer.get('Save%', 0) * 20 +      # New for GK
        scorer.get('PSxG+/-', 0) * 30      # New for GK
    )
    
    top_10 = scorer.sort_values('AI_Score', ascending=False).head(10)
    return {"labels": top_10['Player'].tolist(), "teams": top_10['Squad'].tolist(), "scores": top_10['AI_Score'].round(1).tolist()}

@app.get("/api/best_xi")
async def get_best_xi():
    if df.empty: return {}
    elite_players = df[df['Min'] > 900].copy() if 'Min' in df.columns else df.copy()

    # Normalize
    cols = ['Gls_per_90', 'Ast_per_90', 'SCA_per_90', 'PrgP_per_90', 'PrgC_per_90', 'Tkl_per_90', 'Int_per_90', 'Def_Workrate', 'Aerial_Dominance', 'PSxG+/-', 'Save%', 'Succ_per_90', 'Crs_per_90']
    for col in cols:
        if col in elite_players.columns:
            max_val = elite_players[col].max()
            min_val = elite_players[col].min()
            elite_players[col] = (elite_players[col] - min_val) / (max_val - min_val) if max_val > min_val else 0

    # Create Specific Scores
    elite_players['Att_Score'] = (elite_players.get('Gls_per_90', 0) * 40 + elite_players.get('Ast_per_90', 0) * 30 + elite_players.get('Succ_per_90', 0) * 30)
    elite_players['Def_Score'] = (elite_players.get('Tkl_per_90', 0) * 30 + elite_players.get('Int_per_90', 0) * 30 + elite_players.get('Aerial_Dominance', 0) * 40)
    elite_players['Play_Score'] = (elite_players.get('PrgP_per_90', 0) * 40 + elite_players.get('PrgC_per_90', 0) * 30 + elite_players.get('SCA_per_90', 0) * 30)
    elite_players['Save_Score'] = (elite_players.get('PSxG+/-', 0) * 50 + elite_players.get('Save%', 0) * 30 + elite_players.get('PrgP_per_90', 0) * 20)

    team_xi = {}
    used_players = set()

    def get_player(allowed_roles, score_col, count=1):
        candidates = elite_players[elite_players['Archetype'].isin(allowed_roles) & (~elite_players['Player'].isin(used_players))]
        candidates = candidates.sort_values(score_col, ascending=False)
        selected = []
        for _, row in candidates.iterrows():
            selected.append({"name": row['Player'], "team": row['Squad']})
            used_players.add(row['Player'])
            if len(selected) == count: break
        while len(selected) < count: selected.append({"name": "-", "team": ""})
        return selected

    # XI Selection (Updated Logic)
    team_xi['GK'] = get_player(['Shot Stopper', 'Sweeper Keeper'], 'Save_Score')[0]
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

    # Substitutes
    team_xi['SUB_GK'] = get_player(['Shot Stopper', 'Sweeper Keeper'], 'Save_Score')[0]
    team_xi['SUB_DF1'] = get_player(['Ball-Playing Defender', 'Stopper Defender'], 'Def_Score')[0]
    team_xi['SUB_DF2'] = get_player(['Inverted Fullback', 'Attacking Fullback'], 'Play_Score')[0]
    team_xi['SUB_MF1'] = get_player(['Defensive Midfielder'], 'Def_Score')[0]
    team_xi['SUB_MF2'] = get_player(['Attacking Midfielder', 'Wide Playmaker'], 'Play_Score')[0]
    team_xi['SUB_FW1'] = get_player(['Scoring Winger', 'Wide Playmaker'], 'Att_Score')[0]
    team_xi['SUB_FW2'] = get_player(['Complete Forward', 'Target Man'], 'Att_Score')[0]

    return team_xi

@app.get("/api/suggest")
async def suggest_players(q: str = ""):
    if not q or df.empty: return []
    matches = df[df['Player'].str.lower().str.contains(q.lower(), na=False)]
    if 'Min' in df.columns: matches = matches.sort_values('Min', ascending=False)
    results = matches[['Player', 'Squad']].head(8).to_dict(orient='records')
    return [{"name": r['Player'], "team": r['Squad']} for r in results]

@app.get("/", response_class=HTMLResponse)
async def read_root():
    html_path = os.path.join(base_dir, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return f"Error: index.html not found at {html_path}"

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)