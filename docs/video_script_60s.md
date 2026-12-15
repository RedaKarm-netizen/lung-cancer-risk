# 60-second demo video — script & shot list

Record with Windows Game Bar (`Win + G`, or `Win + Alt + R`) while the app runs
(`py -3.13 -m streamlit run app.py`). Target length: 55–60 seconds.

| Time | On screen | Voice-over (English) | العربية |
|---|---|---|---|
| 0–6 s | Prediction tab, hidden-result placeholder | "This is a lung cancer risk demo trained on a 276-patient survey and evaluated with a leakage-free pipeline." | "دي تجربة لتوقع مخاطر سرطان الرئة، موديل متدرب على استبيان 276 مريض واتقيّم بطريقة من غير تسريب بيانات." |
| 6–16 s | Enter name and age, answer Smoking and 4–5 symptoms Yes, press Submit → gauge turns red | "Fill in the answers and press Submit: the saved result shows the risk gauge, colour and probability." | "املأ الإجابات واضغط إرسال: النتيجة المحفوظة بتعرض المؤشر واللون والاحتمالية." |
| 16–25 s | Scroll through gauge + push chart | "SHAP explains why: symptom count pushes risk up, and each factor's direction is shown." | "تفسير SHAP بيوضح السبب: عدد الأعراض بيرفع الخطر، وكل عامل اتجاهه ظاهر." |
| 25–33 s | Show saved note and PDF/WhatsApp buttons | "Every Submit saves the answer and a PDF report locally; the PDF can be downloaded or sent to WhatsApp — clearly marked as educational only." | "كل إرسال بيحفظ الإجابة وتقرير PDF عندك؛ والتقرير يتحمّل أو يتبعت على واتساب — ومكتوب بوضوح إنه تعليمي فقط." |
| 33–43 s | Case log tab → Load 4 demo cases → compare two cases and show aggregate stats | "The case log compares two patients side by side and aggregates risk across saved cases." | "سجل الحالات يقارن مريضين جنب بعض ويجمع إحصائيات الخطر." |
| 43–52 s | Performance tab → Hold-out test / Cost analysis sub-tab | "On the untouched test set: 95% accuracy, 100% recall, AUC 1.000, with confidence intervals and a medical-cost threshold analysis." | "على مجموعة الاختبار: دقة 95% واستدعاء 100% وAUC 1.000، مع فترات ثقة وتحليل تكلفة طبية." |
| 52–60 s | "When the model fails" tab; switch language to العربية briefly | "And mistakes are shown openly: two false positives, plus an Arabic interface and known blind spots." | "والأخطاء معروضة بصراحة: إنذاران كاذبان، مع واجهة عربية ونقاط ضعف معروفة." |

Tips:
- Zoom the browser to 100–110% and keep the sidebar visible while filling the form.
- Click slowly; one action per sentence.
- Do not claim clinical use — say "educational demo" once, clearly.
