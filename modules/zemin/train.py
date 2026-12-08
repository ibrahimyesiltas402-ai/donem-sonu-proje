# -*- coding: utf-8 -*-
"""
ZEMIN MODÜLÜ — Sıvılaşma Riski Tahmini (Sınıflandırma).

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretmesi gereken dosyalar:        modules/zemin/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py zemin
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 1.0,                     # Düzenlileştirme tersi (büyük değer = daha az düzenlileştirme)
        "class_weight": "balanced",   # Sınıf dengesizliği için ağırlıklandırma ("balanced" veya None)
        "max_iter": 1000,             # Yakınsama için en fazla iterasyon sayısı
    },
    "rastgele_orman": {
        "n_estimators": 250,          # Ağaç sayısı
        "max_depth": 10,              # Azami ağaç derinliği
        "min_samples_leaf": 2,        # Yaprak düğümdeki en az örnek sayısı
        "max_features": "sqrt",       # Her bölünmede bakılacak özellik sayısı
        "class_weight": "balanced",   # Sınıf dengesizliği için ağırlıklandırma
    },
    "gradient_boosting": {
        "n_estimators": 200,          # Ardışık ağaç sayısı
        "learning_rate": 0.05,        # Öğrenme hızı
        "max_depth": 3,               # Her zayıf öğrenicinin azami derinliği
        "subsample": 0.8,             # Her adımda kullanılacak örnek oranı
    },
    "random_state": 42,               # Tekrarlanabilirlik için sabit tohum değeri
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

# Girdi sütunları sözleşmedeki sırayla doğrulanır:
# PGA_g, derinlik_m, gwt_m, N1_60, ince_dane_yuzde, sigma_v_eff_kPa
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

# 1) Ön işleme: kategorik sütunlara OneHotEncoder, sayısal sütunlara StandardScaler uygula.
#    Pipeline içinde olduğu için model ham X DataFrame'ini doğrudan alabilir.
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit/doğrusal model (Lojistik regresyon) ve esnek ağaç modelleri
#    (Rastgele orman, Gradient boosting).
adaylar = {
    "Lojistik regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(
            C=PARAMETRELER["lojistik_regresyon"]["C"],
            class_weight=PARAMETRELER["lojistik_regresyon"]["class_weight"],
            max_iter=PARAMETRELER["lojistik_regresyon"]["max_iter"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(
            n_estimators=PARAMETRELER["rastgele_orman"]["n_estimators"],
            max_depth=PARAMETRELER["rastgele_orman"]["max_depth"],
            min_samples_leaf=PARAMETRELER["rastgele_orman"]["min_samples_leaf"],
            max_features=PARAMETRELER["rastgele_orman"]["max_features"],
            class_weight=PARAMETRELER["rastgele_orman"]["class_weight"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
    "Gradient boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(
            n_estimators=PARAMETRELER["gradient_boosting"]["n_estimators"],
            learning_rate=PARAMETRELER["gradient_boosting"]["learning_rate"],
            max_depth=PARAMETRELER["gradient_boosting"]["max_depth"],
            subsample=PARAMETRELER["gradient_boosting"]["subsample"],
            random_state=PARAMETRELER["random_state"],
        )),
    ]),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama puanına göre en iyi adayı seç, TÜM veriyle eğit ve kaydet.
#    Sıvılaşma riskinde pozitif sınıfı yakalama (recall_pozitif) ve genel doğruluk (accuracy) dikkate alınır.
def aday_skoru(metrik):
    return metrik.get("accuracy", 0.0) + 0.5 * metrik.get("recall_pozitif", 0.0)

secilen = max(sonuclar, key=lambda a: aday_skoru(sonuclar[a]))
print(f"\nSeçilen model: {secilen}")
final_model = adaylar[secilen].fit(X, y)

if secilen == "Lojistik regresyon":
    secilen_parametreler = PARAMETRELER["lojistik_regresyon"]
elif secilen == "Rastgele orman":
    secilen_parametreler = PARAMETRELER["rastgele_orman"]
else:
    secilen_parametreler = PARAMETRELER["gradient_boosting"]

model_kaydet(
    MODUL,
    final_model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "OneHotEncoder + StandardScaler",
        "cv": "GroupKFold(5) (sondaj_no)",
        **secilen_parametreler,
    },
    sinirlar=[
        "Eğitim verisi yaklaşık 300 SPT/sondaj kaydından oluşur; PGA_g, derinlik, yeraltı su seviyesi (gwt_m), N1_60, ince dane yüzdesi veya efektif gerilmenin eğitim aralığı dışındaki değerlerde sıvılaşma tahmininde sapma görülebilir.",
        "Model yalnızca verilen altı temel parametreyi kullanır; deprem magnitüdü (Mw) etkisi, tabakalar arası drenaj/geçirgenlik koşulları veya ince danelerin plastisite özellikleri (PI) doğrudan modele girmez.",
        "Sıvılaşma riskinde sıvılaşan tabakayı kaçırmak (yanlış negatif) mühendislik açısından kritik olduğundan, düşük olasılık eşiği veya farklı zemin davranışlarında ek geoteknik değerlendirme gerekir.",
    ],
)
