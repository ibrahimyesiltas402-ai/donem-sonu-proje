# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — Bina Hasar Seviyesi Tahmini (Sınıflandırma).

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretmesi gereken dosyalar:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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
        "C": 1.0,             # Düzenlileştirme ters katsayısı (büyük değer = daha az düzenlileştirme)
        "max_iter": 1000,     # Yakınsama için azami iterasyon sayısı
        "class_weight": None, # Sınıf ağırlıkları (ör. "balanced" veya None)
    },
    "rastgele_orman": {
        "n_estimators": 200,      # Ağaç sayısı
        "max_depth": 10,          # Azami ağaç derinliği (ezberlemeyi sınırlamak için)
        "min_samples_leaf": 2,    # Yaprak düğümdeki en az örnek sayısı
        "max_features": "sqrt",   # Her bölünmede bakılacak özellik sayısı
        "class_weight": None,     # Sınıf ağırlıkları (ör. "balanced" veya None)
    },
    "random_state": 42,           # Tekrarlanabilirlik için sabit tohum değeri
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

# Yasaklı sütunların (bina_no, hasar_etiketi) X içinde olmadığından emin olalım;
# veri_yukle zaten yalnızca TALIMAT.md sözleşmesindeki girdi sütunlarını getirir.
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

# 1) Ön işleme: kategorik sütunları OneHotEncoder ile, sayısal sütunları StandardScaler ile dönüştür.
#    Pipeline içinde yer aldığı için model ham X tablosunu doğrudan alabilir.
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit doğrusal model (Lojistik Regresyon) ve daha esnek model (Rastgele Orman).
adaylar = {
    "Lojistik regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=PARAMETRELER["random_state"])),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=PARAMETRELER["random_state"])),
    ]),
}

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama accuracy değerine göre en iyi adayı seç, TÜM veriyle eğit ve kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen}")
secilen_parametreler = (
    PARAMETRELER["lojistik_regresyon"]
    if secilen == "Lojistik regresyon"
    else PARAMETRELER["rastgele_orman"]
)

final_model = adaylar[secilen].fit(X, y)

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
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        **secilen_parametreler,
    },
    sinirlar=[
        "Eğitim verisi 400 yapay bina kaydından oluşur; ara hasar seviyelerinde (örneğin 1 ile 2 veya 2 ile 3 arası) sınıflar birbirine yakın olduğunda tahmin hata yapabilir.",
        "Eğitim veri setindeki kat sayısı, yer ivmesi (pga_g), çatlak yoğunluğu veya deformasyon aralıklarının dışındaki uç değerlerde model güvenilirliği düşer.",
        "Yalnızca tabloda yer alan yapısal ve deprem girdilerini kullanır; zemin sıvılaşması, işçilik kalitesi veya önceki onarımlar gibi etkenleri hesaba katmaz.",
    ],
)
