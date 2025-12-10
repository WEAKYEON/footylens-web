# ใช้ Python เวอร์ชันเดียวกับที่คุณเคยใช้
FROM python:3.9-slim

# ตั้งค่าโฟลเดอร์ทำงาน
WORKDIR /app

# ลงโปรแกรมพื้นฐานที่จำเป็น
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ก๊อปปี้ไฟล์ requirements และติดตั้ง
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ก๊อปปี้โค้ดทั้งหมด (รวมถึงโฟลเดอร์ templates) ไปที่ Image
COPY . .

# เปิด Port 8080 (Cloud ส่วนใหญ่ชอบ Port นี้)
EXPOSE 8080

# คำสั่งรัน Server
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]