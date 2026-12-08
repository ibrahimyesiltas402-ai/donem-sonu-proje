# -*- coding: utf-8 -*-
"""
SEHIM MODÜLÜ — Kiriş Sehim Tahmini (Regresyon).

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretmesi gereken dosyalar:        modules/sehim/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sehim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "ridge": {
        "alpha": 1.0,                 # Düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 250,          # Ağaç sayısı
        "max_depth": 14,              # Azami ağaç derinliği
        "min_samples_leaf": 2,        # Yaprak düğümdeki en az örnek sayısı
        "max_features": "sqrt",       # Her bölünmede bakılacak özellik sayısı
    },
    "gradient_boosting": {
        "n_estimators": 250,          # Ardışık ağaç sayısı
        "learning_rate": 0.05,        # Öğrenme hızı
        "max_depth": 4,               # Her zayıf öğrenicinin azami derinliği
        "subsample": 0.85,            # Her adımda kullanılacak örnek oranı
        "min_samples_leaf": 2,        # Yaprak düğümdeki en az örnek sayısı
    },
    "log_hedef_kullan": True,         # Log hedef dönüşümlü aday da karşılaştırmaya eklensin mi?
    "random_state": 42,               # Tekrarlanabilirlik için sabit tohum değeri
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

# Girdi sütunları sözleşmedeki sırayla doğrulanır:
# malzeme, kesit_tipi, aciklik_m, yayili_yuk_kNm, noktasal_yuk_kN, kesit_genislik_m, kesit_yukseklik_m
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

# 1) Ön işleme: kategorik sütunlara OneHotEncoder, sayısal sütunlara StandardScaler uygula.
#    Pipeline içinde olduğu için model ham X DataFrame'ini doğrudan alabilir.
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit model (Ridge), esnek modeller (Rastgele orman, Gradient boosting)
#    ve logaritmik hedef dönüşümlü model (TransformedTargetRegressor).
adaylar = {
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(alpha=PARAMETRELER["ridge"]["alpha"], random_state=PARAMETRELER["random_state"])),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=PARAMETRELER["random_state"])),
    ]),
    "Gradient boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=PARAMETRELER["random_state"])),
    ]),
}

if PARAMETRELER["log_hedef_kullan"]:
    adaylar["Gradient boosting + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([
            ("on", on_isleme),
            ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=PARAMETRELER["random_state"])),
        ]),
        func=np.log,
        inverse_func=np.exp,
    )

print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 3) Çapraz doğrulama R² puanına göre en iyi adayı seç, TÜM veriyle eğit ve kaydet.
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen}")
final_model = adaylar[secilen].fit(X, y)

if secilen == "Ridge":
    secilen_parametreler = PARAMETRELER["ridge"]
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
        "hedef_donusumu": "log" if "log" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **secilen_parametreler,
    },
    sinirlar=[
        "Eğitim verisi 400 kiriş kaydından oluşur; açıklık, yük veya kesit boyutlarının eğitim aralığı dışındaki değerlerde sehim tahmininde sapma görülebilir.",
        "Yalnızca verilen malzeme, kesit tipi, geometrik boyutlar ve yük değerlerini kullanır; mesnet koşulları (sürekli/ankastre/basit mesnet), noktasal yük konumu veya çatlaklı kesit etkileri modelde yer almaz.",
        "Çok küçük veya sıfıra yakın sehim değerlerinde logaritmik hedef dönüşümü veya sayısal hassasiyet nedeniyle göreceli hata artabilir.",
    ],
)
