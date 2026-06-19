# SS-Noise-Reducer

ตัดและลดเสียงรบกวน (Noise Reduction) จากไฟล์เสียง WAV, MP3, FLAC, OGG, และ M4A

## คุณสมบัติ

- ✨ ลดเสียงรบกวนจากไฟล์เสียงหลายรูปแบบ
- 🎵 รองรับไฟล์ WAV, MP3, FLAC, OGG, M4A
- 🔧 ปรับแต่งระดับการลดเสียงได้
- 📁 บันทึกไฟล์ output ไปยังโฟลเดอร์ `output/`
- 🎙️ รองรับไฟล์เสียงแบบ mono และ stereo

## การติดตั้ง

### ข้อกำหนด
- Python 3.8+
- pip

### ขั้นตอน

1. Clone repository
```bash
git clone https://github.com/nongsang12345/SS-Noise-Reducer.git
cd SS-Noise-Reducer
```

2. ติดตั้ง dependencies
```bash
pip install -r requirements.txt
```

## วิธีใช้งาน

### ใช้งานผ่าน Command Line

```bash
python noise_reducer.py input_file.wav
```

### ตัวอย่างการใช้งาน

```bash
# ลดเสียงรบกวนจากไฟล์ WAV
python noise_reducer.py audio.wav

# บันทึกไปยังไฟล์ที่ระบุ
python noise_reducer.py audio.wav -o output_file.wav

# ลดเสียงจากไฟล์ MP3
python noise_reducer.py podcast.mp3
```

### ตัวเลือก Command Line

```
-o, --output      กำหนดเส้นทางไฟล์ output (ถ้าไม่ระบุจะบันทึกใน output/ directory)
-s, --stationary  ใช้ stationary noise reduction (default: True)
-p, --prop        ระดับการลดเสียง 0.0-1.0 (default: 0.8)
```

## โครงสร้างไฟล์

```
SS-Noise-Reducer/
├── noise_reducer.py      # โปรแกรมหลัก
├── requirements.txt      # Python dependencies
├── run.bat              # Script สำหรับ Windows
├── output/              # โฟลเดอร์สำหรับบันทึก output
└── README.md            # ไฟล์นี้
```

## Requirements

- **noisereduce** >= 3.0.0 - ไลบรารี่สำหรับลดเสียง
- **librosa** >= 0.10.0 - การประมวลผลเสียง
- **soundfile** >= 0.12.0 - อ่านและเขียนไฟล์เสียง
- **numpy** >= 1.24.0 - การคำนวณเชิงตัวเลข
- **scipy** >= 1.10.0 - โปรแกรมทางวิทยาศาสตร์
- **pydub** >= 0.25.0 - การประมวลผลเสียง

## ตัวอย่างการใช้งาน

### ตัวอย่าง 1: ลดเสียงรบกวนจากไฟล์ WAV

```bash
python noise_reducer.py test_noisy.wav
```

ผลลัพธ์จะบันทึกเป็น `test_noisy_cleaned.wav` ในโฟลเดอร์ output

### ตัวอย่าง 2: กำหนด output path

```bash
python noise_reducer.py input.mp3 -o my_cleaned_audio.wav
```

## ประสิทธิภาพ

โปรแกรมจะใช้เวลาขึ้นอยู่กับ:
- ความยาวของไฟล์เสียง
- ขนาด sample rate
- ประสิทธิภาพของเครื่องคอมพิวเตอร์

## สิทธิ์การใช้งาน

MIT License

## ผู้พัฒนา

nongsang12345

## การสนับสนุน

หากมีปัญหาหรือข้อแนะนำ กรุณาสร้าง issue ใน GitHub repository
