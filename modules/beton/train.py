# -*- coding: utf-8 -*-
"""
BETON DAYANIMI TAHMİNİ — EĞİTİM BETİĞİ

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretir:                          modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — değiştirebileceğiniz tüm ayarlar burada toplanmıştır.
# Sayıları değiştirip dosyayı yeniden çalıştırın; kodun geri kalanına dokunmanız gerekmez.
# ============================================================================
PARAMETRELER = {
    "secilen_model": "otomatik",  # "otomatik", "Ridge", "GradientBoosting" veya "MLPRegressor"
    "ridge": {
        "alpha": 10.0,  # L2 düzenlileştirme katsayısı
    },
    "gradient_boosting": {
        "n_estimators": 200,      # Ağaç sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 4,           # Maksimum ağaç derinliği
        "subsample": 0.8,         # Her ağaç için satır örnekleme oranı
        "min_samples_leaf": 5,    # Yaprak düğümdeki minimum örnek sayısı
        "random_state": 42,
    },
    "mlp": {
        "hidden_layer_sizes": (64, 32),  # Gizli katman düğüm sayıları
        "alpha": 1e-3,                   # L2 ağırlık cezası
        "learning_rate_init": 1e-3,      # Başlangıç öğrenme hızı
        "max_iter": 1000,                # Maksimum iterasyon sayısı
        "early_stopping": True,          # Doğrulama kaybına göre erken durdurma
        "random_state": 42,
    },
    "mlp_hedef_olcekle": True,  # MLP için TransformedTargetRegressor + StandardScaler kullan
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: sayısal girdileri standartlaştır (gerekirse kategorik sütunları da one-hot yap).
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()

on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller: basit doğrusal (Ridge) ve esnek modeller (Gradient Boosting, MLPRegressor).
adaylar = {
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(**PARAMETRELER["ridge"])),
    ]),
    "GradientBoosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"])),
    ]),
}

mlp_regresor = MLPRegressor(**PARAMETRELER["mlp"])
if PARAMETRELER["mlp_hedef_olcekle"]:
    mlp_model = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", mlp_regresor)]),
        transformer=StandardScaler(),
    )
else:
    mlp_model = Pipeline([("on", on_isleme), ("model", mlp_regresor)])

adaylar["MLPRegressor"] = mlp_model

# 3) Taban model ve çapraz doğrulama karşılaştırması.
print("--- Taban ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, model, X, y, gruplar)

# 4) En iyi adayı seç, TÜM veriyle eğit ve model.joblib + meta.json olarak kaydet.
if PARAMETRELER["secilen_model"] == "otomatik":
    secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
else:
    secilen = PARAMETRELER["secilen_model"]

print(f"\nSeçilen model: {secilen}")
final_model = adaylar[secilen].fit(X, y)

if secilen == "Ridge":
    aktif_parametreler = PARAMETRELER["ridge"]
elif secilen == "GradientBoosting":
    aktif_parametreler = PARAMETRELER["gradient_boosting"]
else:
    aktif_parametreler = {
        **PARAMETRELER["mlp"],
        "hedef_olcekleme": "StandardScaler" if PARAMETRELER["mlp_hedef_olcekle"] else "yok",
    }

sinirlar = [
    "Eğitim veri seti yalnızca 400 numunelik karışım kaydı içerir; alışılmadık mineral katkılar veya ekstrem kür koşullarında dayanım tahmininde sapma görülebilir.",
    "Eğitim verisindeki karışım bileşenleri, numune yaşı veya su/bağlayıcı dengesi aralığının dışındaki girdilerde model tahmini güvenilir olmayabilir.",
    "Model yalnızca girdi formundaki karışım miktarları ve yaşına bakar; şantiye sıkıştırma kalitesi, hava sürüklenme oranı, agrega gradasyonu ve ortam sıcaklığı gibi saha etkenlerini dikkate almaz.",
]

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
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **aktif_parametreler,
    },
    sinirlar=sinirlar,
)
