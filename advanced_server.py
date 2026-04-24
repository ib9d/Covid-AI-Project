from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import os
import uuid
from datetime import datetime
from cnn_model import covid_model

app = FastAPI(title='COVID-19 AI Diagnosis Service')

# إعداد CORS - هذا السطر ضروري جداً حتى صفحة التاريخ تشتغل عندك
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# إنشاء مجلدات الملفات
os.makedirs("uploads", exist_ok=True)
os.makedirs("reports", exist_ok=True)

@app.get('/health')
def health():
    return {'ok': True, 'service': 'COVID-19 AI Diagnosis', 'version': '2.0'}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    """التنبؤ بالتشخيص باستخدام نموذج CNN"""
    try:
        # قراءة محتوى الملف
        content = await file.read()
        
        # حفظ الملف مؤقتاً
        filename = f"{uuid.uuid4()}_{file.filename}"
        file_path = f"uploads/{filename}"
        with open(file_path, "wb") as f:
            f.write(content)
        
        # التنبؤ باستخدام النموذج
        result = covid_model.predict(content)
        
        if result['ok']:
            # حفظ التشخيص في قاعدة البيانات
            covid_model.save_diagnosis(
                filename=file.filename,
                diagnosis=result['diagnosis'],
                confidence=result['confidence'],
                image_path=file_path
            )
            
            # إضافة معلومات إضافية
            result.update({
                'filename': file.filename,
                'timestamp': datetime.now().isoformat(),
                'model_version': 'CNN v2.0'
            })
        
        return JSONResponse(result)
        
    except Exception as e:
        return JSONResponse({
            'ok': False,
            'error': str(e),
            'diagnosis': 'Error',
            'confidence': 0.0
        })

@app.get('/history')
def get_history():
    """جلب تاريخ التشخيصات"""
    try:
        history = covid_model.get_diagnosis_history()
        return JSONResponse({
            'ok': True,
            'history': history,
            'total': len(history)
        })
    except Exception as e:
        return JSONResponse({
            'ok': False,
            'error': str(e)
        })

@app.get('/report/{diagnosis_id}')
def generate_report(diagnosis_id: int):
    """إنشاء تقرير PDF للتشخيص"""
    try:
        # جلب بيانات التشخيص
        history = covid_model.get_diagnosis_history(limit=1000)
        diagnosis_data = None
        
        for item in history:
            if item['id'] == diagnosis_id:
                diagnosis_data = item
                break
        
        if not diagnosis_data:
            raise HTTPException(status_code=404, detail="التشخيص غير موجود")
        
        # إنشاء التقرير
        report_filename = f"report_{diagnosis_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        report_path = f"reports/{report_filename}"
        
        covid_model.generate_pdf_report(diagnosis_data, report_path)
        
        return FileResponse(
            report_path,
            media_type='application/pdf',
            filename=report_filename
        )
        
    except Exception as e:
        return JSONResponse({
            'ok': False,
            'error': str(e)
        })

@app.get('/stats')
def get_statistics():
    """إحصائيات التشخيصات"""
    try:
        history = covid_model.get_diagnosis_history(limit=1000)
        
        total = len(history)
        positive = len([h for h in history if h['diagnosis'] == 'Positive'])
        negative = len([h for h in history if h['diagnosis'] == 'Negative'])
        
        avg_confidence = sum([h['confidence'] for h in history]) / total if total > 0 else 0
        
        return JSONResponse({
            'ok': True,
            'statistics': {
                'total_diagnoses': total,
                'positive_cases': positive,
                'negative_cases': negative,
                'positive_rate': round(positive / total * 100, 2) if total > 0 else 0,
                'average_confidence': round(avg_confidence, 3)
            }
        })
    except Exception as e:
        return JSONResponse({
            'ok': False,
            'error': str(e)
        })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)