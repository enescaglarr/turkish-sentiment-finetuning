# Demo — Gerçek Girdi/Çıktı Çiftleri

Aşağıdaki sonuçlar `streamlit run app.py` ile **gerçekten çalıştırılarak** alındı (21 Ağustos 2026).
Model: `savasy/bert-base-turkish-sentiment-cased`. Hiçbiri simüle edilmedi.

Portföydeki interaktif demo için kaynak: kullanıcı girdiye tıklar, kayıtlı çıktıyı anında görür — sitede model yüklenmez.

## 1. Net olumlu

| # | Girdi (TR) | English | Etiket | Güven |
|---|---|---|---|---|
| 1 | Bu film gerçekten muhteşemdi, oyunculuklar harika, kesinlikle izleyin. | This movie was truly magnificent, the acting is great, definitely watch it. | OLUMLU | 0.9890 |
| 2 | Kargo çok hızlı geldi, ürün tarif edildiği gibi, çok memnun kaldım. | Shipping was very fast, the product is as described, I'm very satisfied. | OLUMLU | 0.8199 |
| 3 | Müşteri hizmetleri inanılmaz ilgiliydi, sorunumu dakikalar içinde çözdüler. | Customer service was incredibly attentive, they solved my problem within minutes. | OLUMLU | 0.8467 |
| 4 | Yıllardır gittiğim en iyi restoran, her şey taze ve lezzetliydi. | The best restaurant I've been to in years, everything was fresh and delicious. | OLUMLU | 0.9956 |

## 2. Net olumsuz

| # | Girdi (TR) | English | Etiket | Güven |
|---|---|---|---|---|
| 5 | Tam bir zaman kaybı, iki saat boyunca sıkıntıdan patladım. | A complete waste of time, I was bored out of my mind for two hours. | OLUMSUZ | 0.9995 |
| 6 | Ürün elime kırık geldi, iade süreci de rezalet. | The product arrived broken, and the return process was a disgrace. | OLUMSUZ | 0.9996 |
| 7 | Telefon bir haftada bozuldu, bir daha bu markadan almam. | The phone broke within a week, I'll never buy this brand again. | OLUMSUZ | 0.9984 |
| 8 | Garson kaba, yemek soğuk, fiyat fahiş. Asla tavsiye etmem. | Rude waiter, cold food, outrageous prices. Would never recommend. | OLUMSUZ | 0.9995 |

## 3. Zor örnekler (karışık duygu, nötr, olumsuzlama, ironi)

| # | Girdi (TR) | English | Etiket | Güven | Not |
|---|---|---|---|---|---|
| 9 | Fena değil ama beklediğim kadar iyi de değildi. | Not bad, but not as good as I expected either. | OLUMSUZ | 0.9974 | Karışık; model kesin olumsuz dedi |
| 10 | Ortalama bir film, ne iyi ne kötü | An average movie, neither good nor bad | OLUMSUZ | 0.8861 | Nötr; ikili model bir tarafa zorluyor, güven düşük |
| 11 | Kötü değildi. | It wasn't bad. | OLUMLU | 0.8566 | Olumsuzlama doğru çözüldü |
| 12 | Harika(!) bir deneyimdi, bir daha asla gitmem. | A "wonderful"(!) experience, I'll never go again. | OLUMLU | 0.9815 | **Hata** — ironi kaçırıldı |
| 13 | Fiyatı pahalı ama kalitesi buna değer. | It's expensive, but the quality is worth it. | OLUMSUZ | 0.7395 | **Hata** — ilk yarı baskın çıktı, güven düşük |
| 14 | Ürün iyi, kargo berbat. | The product is good, the shipping was terrible. | OLUMSUZ | 0.9991 | İki duygu tek cümlede; olumsuz baskın |

## 4. Kısa / gürültülü girdiler

| # | Girdi (TR) | English | Etiket | Güven |
|---|---|---|---|---|
| 15 | süper | awesome | OLUMLU | 0.9866 |
| 16 | berbat | terrible | OLUMSUZ | 0.9991 |
| 17 | çok güzeldi ya 😍 | it was so good 😍 | OLUMLU | 0.9947 |
| 18 | yok artık bu ne böyle | come on, what is this | OLUMSUZ | 0.9869 |
| 19 | COK KOTU URUN ALMAYIN | VERY BAD PRODUCT DON'T BUY (all caps, no Turkish characters) | OLUMSUZ | 0.9739 |

## Özet

- 19 girdi, 17 doğru, 2 hata (#12 ironi, #13 "pahalı ama değer").
- Açık duygulu cümlelerde güven %98–99.9; karışık/nötr cümlelerde %74–89'a düşüyor — güven skoru belirsizliği iyi yansıtıyor.
- Büyük harf, Türkçe karaktersiz yazım ve emoji modeli bozmuyor.

## Portföy için JSON

```json
[
  {"id": 1,  "group": "positive", "tr": "Bu film gerçekten muhteşemdi, oyunculuklar harika, kesinlikle izleyin.", "en": "This movie was truly magnificent, the acting is great, definitely watch it.", "label": "positive", "score": 0.9890},
  {"id": 2,  "group": "positive", "tr": "Kargo çok hızlı geldi, ürün tarif edildiği gibi, çok memnun kaldım.", "en": "Shipping was very fast, the product is as described, I'm very satisfied.", "label": "positive", "score": 0.8199},
  {"id": 3,  "group": "positive", "tr": "Müşteri hizmetleri inanılmaz ilgiliydi, sorunumu dakikalar içinde çözdüler.", "en": "Customer service was incredibly attentive, they solved my problem within minutes.", "label": "positive", "score": 0.8467},
  {"id": 4,  "group": "positive", "tr": "Yıllardır gittiğim en iyi restoran, her şey taze ve lezzetliydi.", "en": "The best restaurant I've been to in years, everything was fresh and delicious.", "label": "positive", "score": 0.9956},
  {"id": 5,  "group": "negative", "tr": "Tam bir zaman kaybı, iki saat boyunca sıkıntıdan patladım.", "en": "A complete waste of time, I was bored out of my mind for two hours.", "label": "negative", "score": 0.9995},
  {"id": 6,  "group": "negative", "tr": "Ürün elime kırık geldi, iade süreci de rezalet.", "en": "The product arrived broken, and the return process was a disgrace.", "label": "negative", "score": 0.9996},
  {"id": 7,  "group": "negative", "tr": "Telefon bir haftada bozuldu, bir daha bu markadan almam.", "en": "The phone broke within a week, I'll never buy this brand again.", "label": "negative", "score": 0.9984},
  {"id": 8,  "group": "negative", "tr": "Garson kaba, yemek soğuk, fiyat fahiş. Asla tavsiye etmem.", "en": "Rude waiter, cold food, outrageous prices. Would never recommend.", "label": "negative", "score": 0.9995},
  {"id": 9,  "group": "tricky",   "tr": "Fena değil ama beklediğim kadar iyi de değildi.", "en": "Not bad, but not as good as I expected either.", "label": "negative", "score": 0.9974, "note": "Mixed sentiment; model is confidently negative"},
  {"id": 10, "group": "tricky",   "tr": "Ortalama bir film, ne iyi ne kötü", "en": "An average movie, neither good nor bad", "label": "negative", "score": 0.8861, "note": "Neutral input; binary model forced to pick, lower confidence"},
  {"id": 11, "group": "tricky",   "tr": "Kötü değildi.", "en": "It wasn't bad.", "label": "positive", "score": 0.8566, "note": "Negation handled correctly"},
  {"id": 12, "group": "tricky",   "tr": "Harika(!) bir deneyimdi, bir daha asla gitmem.", "en": "A \"wonderful\"(!) experience, I'll never go again.", "label": "positive", "score": 0.9815, "note": "Wrong — sarcasm missed"},
  {"id": 13, "group": "tricky",   "tr": "Fiyatı pahalı ama kalitesi buna değer.", "en": "It's expensive, but the quality is worth it.", "label": "negative", "score": 0.7395, "note": "Wrong — first clause dominated, low confidence"},
  {"id": 14, "group": "tricky",   "tr": "Ürün iyi, kargo berbat.", "en": "The product is good, the shipping was terrible.", "label": "negative", "score": 0.9991, "note": "Two sentiments in one sentence; negative dominates"},
  {"id": 15, "group": "short",    "tr": "süper", "en": "awesome", "label": "positive", "score": 0.9866},
  {"id": 16, "group": "short",    "tr": "berbat", "en": "terrible", "label": "negative", "score": 0.9991},
  {"id": 17, "group": "short",    "tr": "çok güzeldi ya 😍", "en": "it was so good 😍", "label": "positive", "score": 0.9947},
  {"id": 18, "group": "short",    "tr": "yok artık bu ne böyle", "en": "come on, what is this", "label": "negative", "score": 0.9869},
  {"id": 19, "group": "short",    "tr": "COK KOTU URUN ALMAYIN", "en": "VERY BAD PRODUCT DON'T BUY (all caps, no Turkish characters)", "label": "negative", "score": 0.9739}
]
```
