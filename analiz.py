"""Oyuncu bağlılığı (EngagementLevel) tahmini: üç sınıflandırma modelini karşılaştırır.

Çalıştırma: python analiz.py
Çıktılar:   sonuclar/ klasörü
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekran olmadan da grafik kaydedebilmek için
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

KLASOR = Path(__file__).parent
CIKTI = KLASOR / "sonuclar"
HEDEF = "EngagementLevel"
SINIFLAR = ["Low", "Medium", "High"]
KATEGORIK = ["Gender", "Location", "GameGenre", "GameDifficulty"]
TOHUM = 42  # sonuçlar her çalıştırmada aynı çıksın


def veriyi_yukle():
    veri = pd.read_csv(KLASOR / "online_gaming_behavior_dataset.csv")
    if veri.isna().any().any():
        raise ValueError("Veri setinde eksik değer var.")
    # PlayerID her satırda benzersiz; model onu ezberlemesin diye çıkarılır
    return veri.drop(columns=["PlayerID", HEDEF]), veri[HEDEF]


def model_kur(siniflandirici):
    """Metin sütunlarını sayıya çevirip sınıflandırıcıya veren işlem hattı."""
    donusum = make_column_transformer(
        (OneHotEncoder(sparse_output=False), KATEGORIK), remainder="passthrough"
    )
    return make_pipeline(donusum, siniflandirici)


MODELLER = {
    "Temel çizgi": DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": GaussianNB(),
    # Yaprak başına en az 20 kayıt: ağacın ezberlemesini sınırlar
    "Karar ağacı": DecisionTreeClassifier(min_samples_leaf=20, random_state=TOHUM),
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=TOHUM),
}


def modelleri_karsilastir(X, y):
    katlar = StratifiedKFold(n_splits=10, shuffle=True, random_state=TOHUM)
    satirlar, tahminler = [], {}
    for ad, siniflandirici in MODELLER.items():
        # Her kayıt, eğitimde görülmediği kattaki modelle tahmin edilir
        tahmin = cross_val_predict(model_kur(siniflandirici), X, y, cv=katlar)
        tahminler[ad] = tahmin
        satirlar.append(
            {
                "Model": ad,
                "Doğruluk": accuracy_score(y, tahmin),
                "Kappa": cohen_kappa_score(y, tahmin),
                "Ağırlıklı F1": f1_score(y, tahmin, average="weighted"),
                "Low recall": recall_score(y, tahmin, labels=["Low"], average=None)[0],
            }
        )
        print(f"{ad}: tamamlandı")
    return pd.DataFrame(satirlar).set_index("Model"), tahminler


def onem_hesapla(X, y, ad):
    """Bir değişken karıştırılınca doğruluk ne kadar düşüyor? (ayrı test verisinde)"""
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=TOHUM
    )
    model = model_kur(MODELLER[ad]).fit(X_egitim, y_egitim)
    sonuc = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=TOHUM)
    # Yuvarla; "+ 0.0" grafikte "-0.0" görünmesini önler
    return (pd.Series(sonuc.importances_mean, index=X.columns).round(4) + 0.0).sort_values()


def grafikleri_kaydet(y, tahmin, onem, ad):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y, tahmin, labels=SINIFLAR, normalize="true", values_format=".1%",
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set(title=f"{ad}: karışıklık matrisi", xlabel="Tahmin", ylabel="Gerçek")
    fig.tight_layout()
    fig.savefig(CIKTI / "karisiklik_matrisi.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cubuklar = ax.barh(onem.index, onem * 100, color="#2b6cb0")
    ax.bar_label(cubuklar, fmt="%.1f", padding=3)
    ax.set(title=f"{ad}: değişken önemi", xlabel="Karıştırılınca doğruluktaki düşüş (yüzde puan)")
    ax.margins(x=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CIKTI / "degisken_onemi.png", dpi=150)
    plt.close(fig)


def main():
    CIKTI.mkdir(exist_ok=True)
    X, y = veriyi_yukle()
    print(f"{len(X)} kayıt, {X.shape[1]} girdi değişkeni\n")

    tablo, tahminler = modelleri_karsilastir(X, y)
    tablo.round(4).to_csv(CIKTI / "karsilastirma.csv", encoding="utf-8")
    print("\n" + tablo.round(4).to_string())

    en_iyi = tablo["Doğruluk"].idxmax()
    onem = onem_hesapla(X, y, en_iyi)
    grafikleri_kaydet(y, tahminler[en_iyi], onem, en_iyi)
    print(f"\nEn yüksek doğruluk: {en_iyi}")
    print(onem.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
