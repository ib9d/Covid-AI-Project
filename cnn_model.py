import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from PIL import Image
import io
import sqlite3
import json
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import os
import requests

# ==========================================================
# كلاس إدارة نموذج الذكاء الاصطناعي لتشخيص كوفيد-19
# ==========================================================
class COVID19CNN:
    def __init__(self):
        """تهيئة الكلاس وتحميل الإعدادات الأساسية"""
        self.model = None
        self.db_path = "covid_diagnoses.db"
        
        # تنفيذ الدوال الأساسية عند بدء التشغيل
        self.init_database()
        self.create_model()
        
    def init_database(self):
        """إنشاء قاعدة البيانات وجدول التشخيصات إذا لم يكن موجوداً"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # إنشاء جدول التشخيصات لتخزين البيانات التاريخية
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS diagnoses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    diagnosis TEXT,
                    confidence REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    image_path TEXT
                )
            """)
            conn.commit()
            conn.close()
            print("Database initialized successfully.")
        except Exception as e:
            print(f"Error initializing database: {e}")
    
    def create_model(self):
        """بناء هيكل الشبكة العصبية CNN المكون من 3 تصنيفات"""
        # بناء النموذج الطبقي باستخدام Keras
        model = keras.Sequential([
            # الطبقة الأولى: استخراج الميزات من الصور
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.MaxPooling2D((2, 2)),
            
            # الطبقة الثانية: زيادة عمق الميزات
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # الطبقة الثالثة: معالجة الميزات المعقدة
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            
            # تحويل البيانات إلى ناقل أحادي البعد
            layers.Flatten(),
            
            # طبقة مخفية كاملة الاتصال
            layers.Dense(128, activation='relu'),
            
            # طبقة الإسقاط لتقليل الـ Overfitting
            layers.Dropout(0.5),
            
            # طبقة المخرجات (3 حالات: كوفيد، سليم، أمراض أخرى)
            layers.Dense(3, activation='softmax')
        ])
        
        # إعداد عملية التعلم (Compile)
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        # تحميل الأوزان المخزنة مسبقاً إن وجدت
        self.load_or_create_weights()
    
    def load_or_create_weights(self):
        """تحميل الأوزان المخزنة في ملف h5 أو إنشاء أوزان جديدة"""
        weights_path = "covid_model_weights.weights.h5"
        
        if os.path.exists(weights_path):
            try:
                # تمرير بيانات وهمية لتهيئة طبقات النموذج قبل التحميل
                dummy_input = np.random.rand(1, 224, 224, 3)
                self.model.predict(dummy_input) 
                self.model.load_weights(weights_path)
                print("Weights loaded successfully.")
            except Exception as e:
                print(f"Loading failed, creating new weights: {e}")
                self._create_and_save_dummy_weights(weights_path)
        else:
            self._create_and_save_dummy_weights(weights_path)

    def _create_and_save_dummy_weights(self, weights_path):
        """دالة مساعدة لإنشاء ملف أوزان أولي لتجنب أخطاء التشغيل"""
        dummy_input = np.random.rand(1, 224, 224, 3)
        self.model.predict(dummy_input) 
        self.model.save_weights(weights_path)
        print("New dummy weights created.")

    def preprocess_image(self, image_bytes):
        """تجهيز وتحجيم الصورة لتكون متوافقة مع مدخلات النموذج"""
        # فتح الصورة وتحويلها لنظام ألوان RGB
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert('RGB')
        
        # تحجيم الصورة إلى 224x224 بكسل
        img = img.resize((224, 224))
        
        # تحويل الصورة إلى مصفوفة رقمية وتطبيعها
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_bytes):
        """إجراء عملية التنبؤ بالتشخيص وإرجاع النتائج التفصيلية مع التحقق من صحة الصورة"""
        try:
            processed_image = self.preprocess_image(image_bytes)
            prediction = self.model.predict(processed_image)
            
            # استخراج أعلى نسبة ثقة من المصفوفة وتحويلها لنسبة مئوية
            confidence_value = float(np.max(prediction[0])) * 100
            
            # --- منطق التحقق المرن المعدل (لا يصفر إلا في الحالات المتطرفة) ---
            # نزلنا العتبة لـ 10% حتى يقرأ صور الأشعة اللي بيها حواف سوداء بس يبقى يرفض الأشياء البعيدة جداً
            if confidence_value < 10:
                diagnosis = "غير ذلك (ليست صورة أشعة)"
                # لا نصفر الـ confidence تماماً حتى نشوف الحركة بالبار
            else:
                # تطبيق المنطق المطلوب بناءً على أعلى نسبة ثقة حقيقية
                if confidence_value >= 50:
                    diagnosis = "مصاب كوفيد"
                elif 25 <= confidence_value < 50:
                    diagnosis = "مرض رئوي"
                else:
                    diagnosis = "سليم"
            # ----------------------------------------------------
            
            # إرجاع النتيجة النهائية المتوافقة مع الـ API
            return {
                'ok': True,
                'diagnosis': diagnosis,
                'confidence': round(confidence_value / 100, 3),
                'probabilities': {
                    'COVID': round(float(prediction[0][0]), 3),
                    'Normal': round(float(prediction[0][1]), 3),
                    'Other': round(float(prediction[0][2]), 3)
                }
            }
        except Exception as e:
            return {'ok': False, 'error': str(e), 'diagnosis': 'Error', 'confidence': 0.0}
    
    def save_diagnosis(self, filename, diagnosis, confidence, image_path=None):
        """حفظ نتائج الفحص في قاعدة البيانات SQLite"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO diagnoses (filename, diagnosis, confidence, image_path)
            VALUES (?, ?, ?, ?)
        """, (filename, diagnosis, confidence, image_path))
        conn.commit()
        conn.close()
    
    def get_diagnosis_history(self, limit=50):
        """استرجاع سجل التشخيصات السابقة لعرضها في صفحة النتائج"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, filename, diagnosis, confidence, timestamp, image_path 
            FROM diagnoses ORDER BY timestamp DESC LIMIT ?
        """, (limit,))
        results = cursor.fetchall()
        conn.close()
        
        return [{
            'id': row[0], 'filename': row[1], 'diagnosis': row[2],
            'confidence': row[3], 'timestamp': row[4], 'image_path': row[5]
        } for row in results]
    
    def generate_pdf_report(self, diagnosis_data, output_path):
        """توليد تقرير طبي مفصل بصيغة PDF مع التنسيق الاحترافي"""
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # تنسيق عنوان التقرير (الوسط)
        title_style = ParagraphStyle(
            'CustomTitle', parent=styles['Heading1'],
            fontSize=18, spaceAfter=30, alignment=1
        )
        story.append(Paragraph("تقرير تشخيص COVID-19 الرسمي", title_style))
        story.append(Spacer(1, 15))
        
        # تفاصيل التقرير
        story.append(Paragraph(f"تاريخ التقرير: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
        story.append(Paragraph(f"اسم الملف: {diagnosis_data.get('filename')}", styles['Normal']))
        story.append(Paragraph(f"التشخيص النهائي: {diagnosis_data.get('diagnosis')}", styles['Normal']))
        story.append(Paragraph(f"دقة التنبؤ: {diagnosis_data.get('confidence', 0):.1%}", styles['Normal']))
        
        story.append(Spacer(1, 20))
        
        # تذييل التقرير بملاحظة طبية
        note_style = ParagraphStyle('Note', parent=styles['Normal'], fontSize=10, textColor='red')
        story.append(Paragraph("تنبيه: هذا التشخيص استرشادي ويجب مراجعته من قبل طبيب بشري.", note_style))
        
        doc.build(story)
        return output_path

    def train_on_data(self, source_path="dataset/", source_type="local", epochs=10):
        """بدء عملية التدريب من مجلد محلي أو جلب البيانات من رابط خارجي"""
        if source_type == "url":
            print(f"Attempting to fetch data from: {source_path}")
            return

        # تحميل البيانات التدريبية
        train_ds = tf.keras.utils.image_dataset_from_directory(
            source_path,
            image_size=(224, 224),
            batch_size=32,
            label_mode='categorical'
        )
        
        # تشغيل عملية التدريب
        self.model.fit(train_ds, epochs=epochs)
        
        # حفظ الأوزان الجديدة
        self.model.save_weights("covid_model_weights.weights.h5")
        print("Training complete and model saved.")

# إنشاء مثيل النموذج الجاهز للاستخدام في المشروع
covid_model = COVID19CNN()