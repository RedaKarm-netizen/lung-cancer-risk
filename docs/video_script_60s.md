# 60-second demo video — script & shot list

Record with Windows Game Bar (`Win + G`, or `Win + Alt + R`) while the app runs
(`py -3.13 -m streamlit run app.py`). Target length: 55–60 seconds.

| Time | On screen | Voice-over (English) | العربية |
|---|---|---|---|
| 0–6 s | Prediction tab, default patient (no symptoms) | "This is a lung cancer risk demo trained on a 276-patient survey and evaluated with a leakage-free pipeline." | "دي تجربة لتوقع مخاطر سرطان الرئة، موديل متدرب على استبيان 276 مريض واتقيّم بطريقة من غير تسريب بيانات." |
| 6–16 s | Toggle Smoking ON, slide Age, tick 4–5 symptoms → gauge turns red live | "The result updates live: risk gauge, colour and probability react to age, smoking and symptoms." | "النتيجة بتتحدث لحظياً: المؤشر واللون والاحتمالية بيتغيروا مع العمر والتدخين والأعراض." |
| 16–25 s | Scroll to factor pills + push chart | "SHAP explains why: symptom count pushes risk up, and each factor's direction is shown." | "تفسير SHAP بيوضح السبب: عدد الأعراض بيرفع الخطر، وكل عامل اتجاهه ظاهر." |
| 25–33 s | Click "Download PDF report" once; show button and WhatsApp button | "One click downloads a PDF case report or prepares a WhatsApp message — clearly marked as educational only." | "بضغطة واحدة تحمّل تقرير PDF للحالة أو تجهّز رسالة واتساب — ومكتوب بوضوح إنه تعليمي فقط." |
| 33–43 s | Case log tab → Load 4 demo cases → compare two cases and show aggregate stats | "The case log compares two patients side by side and aggregates risk across saved cases." | "سجل الحالات يقارن مريضين جنب بعض ويجمع إحصائيات الخطر." |
| 43–52 s | Performance tab → Hold-out test / Cost analysis sub-tab | "On the untouched test set: 95% accuracy, 100% recall, AUC 1.000, with confidence intervals and a medical-cost threshold analysis." | "على مجموعة الاختبار: دقة 95% واستدعاء 100% وAUC 1.000، مع فترات ثقة وتحليل تكلفة طبية." |
| 52–60 s | "When the model fails" tab; switch language to العربية briefly | "And mistakes are shown openly: two false positives, plus an Arabic interface and known blind spots." | "والأخطاء معروضة بصراحة: إنذاران كاذبان، مع واجهة عربية ونقاط ضعف معروفة." |

Tips:
- Zoom the browser to 100–110% and keep the sidebar visible for the live demo.
- Click slowly; one action per sentence.
- Do not claim clinical use — say "educational demo" once, clearly.
