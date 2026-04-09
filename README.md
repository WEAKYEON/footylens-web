# AI Football Scouting System
**Advanced Player Analysis & Recommender Engine**

โปรเจกต์ Data Science ด้านฟุตบอลที่ผสมผสานระหว่าง **Machine Learning (Unsupervised Learning)** และ **Expert System (Rule-based Logic)** เพื่อจัดกลุ่มนักเตะ ระบุบทบาท (Role) ที่แท้จริงบนสนาม และสร้างระบบแมวมอง (Scouting) สำหรับค้นหานักเตะที่มีสไตล์การเล่นคล้ายคลึงกันและค้นหาดาวรุ่ง (Wonderkids)

---

## Features (ความสามารถหลัก)

* **Data Engineering:** ทำความสะอาดข้อมูล แปลงสถิติเป็นแบบต่อ 90 นาที (Per 90) และสร้าง Features พิเศษ เช่น `Def_Workrate` (พลังงานเกมรับ) และ `Carry_Pass_Ratio` (สัดส่วนการเลี้ยงเทียบกับการจ่าย)
* **K-Means Clustering:** แบ่งกลุ่มนักเตะตามสถิติการเล่นจริง (Data-driven) ลดปัญหาความลำเอียงจากการระบุตำแหน่งบนหน้ากระดาษ
* **Expert System (Archetype Mapping V30):** อัลกอริทึมวิเคราะห์สไตล์นักเตะและระบุ Role เจาะลึกกว่า 10 ตำแหน่ง (เช่น *Poacher, Deep-Lying Playmaker, Ball-Playing Defender, Attacking Fullback*) พร้อมระบบแก้ Bug ตำแหน่งทับซ้อน
* **Player Recommender (Scouting Engine):** ระบบค้นหานักเตะที่มีสไตล์คล้ายคลึงกัน โดยใช้ **Cosine Similarity**
* **Wonderkid Hunter:** ค้นหาดาวรุ่งอายุไม่เกิน 23 ปี ที่มีสถิติและสไตล์การเล่นถอดแบบมาจากซุปตาร์รุ่นพี่
* **Interactive Visualization:** * กราฟ Interactive Scatter Plot (PCA 2D) ด้วย `Plotly` ดูการกระจายตัวของ Role นักเตะทั้งลีก
  * กราฟ Radar Chart เปรียบเทียบสถิตินักเตะด้วย `Matplotlib`
* **AI Best XI:** ระบบคัดเลือก 11 ผู้เล่นตัวจริงยอดเยี่ยมตามตำแหน่งที่สมดุล (4-3-3 Formation)

---

## Tech Stack (เครื่องมือที่ใช้)

* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (KMeans, PCA, StandardScaler, Cosine Similarity)
* **Visualization:** `matplotlib`, `seaborn`, `plotly`

---

## Pipeline (ขั้นตอนการทำงาน)

1. **Data Preparation:** โหลดไฟล์ CSV กรองนักเตะที่ลงเล่นมากกว่า 900 นาที และคำนวณสถิติ Per 90 
2. **Feature Scaling & Clustering:** ทำ Standardize ข้อมูลและใช้ K-Means (K=7) ในการหา Base Cluster
3. **Role Classification:** ประยุกต์ใช้ Logic ทางฟุตบอลเพื่อระบุ `Archetype` ให้กับนักเตะทุกคน (เช่น กรองแบ็คที่บุกเก่งๆ ออกจากเซ็นเตอร์ฮาล์ฟ)
4. **Similarity Matrix:** สร้าง Vector Space สำหรับนักเตะทุกคนเพื่อเปรียบเทียบความเหมือน
5. **Execution & Visualization:** ค้นหาตัวแทน, สร้างกราฟ Radar และสรุปผล

---

## Examples (ตัวอย่างการใช้งาน)

**1. หาตัวแทนของ Yoane Wissa (Poacher)**
ระบบแนะนำนักเตะสไตล์ฉกฉวยโอกาสที่คล้ายกัน:
* *Best Match:* Danny Welbeck (94.8% Similarity)
* *Wonderkid:* Arnaud Kalimuendo (94.6% Similarity, Age 22)

**2. Radar Chart Comparison**
เปรียบเทียบสถิติเกมรุก (Gls, xG, Sh, SoT, PrgC) ระหว่างนักเตะต้นแบบและดาวรุ่งเพื่อประกอบการตัดสินใจ

**3. Interactive Scatter Plot**
นำข้อมูลสถิติ 15+ มิติ มาลดรูปด้วย PCA เหลือ 2 มิติ เพื่อแสดงจุดยืนของนักเตะแต่ละ Role บนระนาบเดียวกันแบบ Interactive

---

## Note for Academics (หมายเหตุสำหรับโปรเจกต์)
โปรเจกต์นี้ออกแบบมาเพื่อสาธิตการนำ AI มาใช้แก้ปัญหาในโลกจริง (Real-world Application) ในอุตสาหกรรมกีฬา โดยเน้นที่ความแม่นยำของ Data Pipeline และความสามารถในการอธิบายผลลัพธ์ (Explainability) ของโมเดล

## Live Demo
Check out the live demo here: [https://huggingface.co/spaces/downloadlovedy/footylens-web](https://huggingface.co/spaces/downloadlovedy/footylens-web)

---
