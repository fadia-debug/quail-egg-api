from fastapi import FastAPI
import joblib
import numpy as np

# 1. إنشاء بوابة الـ API
app = FastAPI()

# تحميل ملفات الموديل والـ Encoder
model = joblib.load('quail_egg_model.pkl')
le = joblib.load('label_encoder.pkl')

@app.post("/predict")
def predict_quality_api(
    weight: float,
    length: float,
    width: float,
    age: float,
    storage_temp: float
):
    # --- 🛑 زون الأمان ضد احتمالات وأسئلة لجنة المناقشة (Validation Rules) ---

    # 1. التأكد من منطقية الأرقام (مفيش أوزان أو أبعاد بالسالب أو أصفار)
    if weight <= 0 or length <= 0 or width <= 0 or age < 0:
        return {
            "predicted_quality": "Invalid Inputs",
            "message": "Please enter realistic and positive physical measurements."
        }

    # 2. تعديل العمر بناءً على رأي آية: لو العمر من 30 يوم وأنتِ طالعة ⬅️ رفض فوراً
    if age >= 30:
        return {
            "predicted_quality": "Bad",
            "message": "Scientific Rule: Quail eggs completely lose quality after 30 days (1 month) of storage, even under refrigeration."
        }

    # 3. لو درجة الحرارة عالية جداً (أكبر من 35°C) ⬅️ رفض فوراً
    if storage_temp > 35:
        return {
            "predicted_quality": "Bad",
            "message": "Scientific Rule: High storage temperature (above 35°C) causes rapid spoilage within hours."
        }


    # --- 🧠 زون الـ AI (لو البيانات طبيعية وفي الحدود المنطقية، الموديل يشتغل) ---
    
    input_data = np.array([[weight, length, width, age, storage_temp]])
    numeric_prediction = model.predict(input_data)
    predicted_label = le.inverse_transform(numeric_prediction)[0]
    
    # الرد النهائي اللي بيروح لتطبيق فلاتر
    return {
        "predicted_quality": predicted_label,
        "message": "Prediction calculated successfully by the AI Model."
    }