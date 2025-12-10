# ใช้ Python 3.9
FROM python:3.9

# ตั้ง Working Directory
WORKDIR /code

# Copy ไฟล์ requirements ไปลง
COPY ./requirements.txt /code/requirements.txt

# สั่งลง Library
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy ไฟล์ทั้งหมด (app.py, index.html, csv) ไปที่ Server
COPY . /code

# เปิด port 7860 (Port มาตรฐานของ HF Spaces)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]