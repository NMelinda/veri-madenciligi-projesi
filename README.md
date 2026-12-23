# Veri Madenciliği Dersi Projesi

**Konu:** Çevrimiçi oyun davranışlarından oyuncu bağlılığı (engagement) tahmini

40.034 oyuncu kaydını kullanarak oyuncunun bağlılık seviyesini (High / Medium / Low) tahmin eden sınıflandırma modellerini karşılaştırır. Ders projesi WEKA ile yapıldı; analiz sonradan Python ve scikit-learn ile yeniden kuruldu ve Random Forest eklendi. Beykent Üniversitesi Bilgisayar Programcılığı, Veri Madenciliği dersi final projesi (Haziran 2026).

**Araçlar:** Python, pandas, scikit-learn, matplotlib, WEKA 3.8

## WEKA sonuçları (ders projesi)

| Ölçüt | J48 | Naive Bayes |
|---|---|---|
| Doğruluk | **%90,93** | %84,14 |
| Kappa | **0,856** | 0,740 |
| Ağırlıklı F-Measure | **0,909** | 0,838 |
| ROC alanı | **0,931** | 0,914 |
| Low sınıfında recall | **0,875** | 0,683 |

En kalabalık sınıfı (Medium) her zaman tahmin eden bir model %48,39 doğruluk verir.

- **Seçilen model J48:** Bağlılığı düşük (Low) oyuncuların %87,5'ini yakalıyor, Naive Bayes %68,3'ünü.
- **En ayırt edici değişkenler:** Haftalık oturum sayısı (`SessionsPerWeek`) ve ortalama oturum süresi (`AvgSessionDurationMinutes`).

![Sadeleştirilmiş J48 karar ağacı](gorseller/karar-agaci.png)

## Python sonuçları

Aynı veri, 10 katlı çapraz doğrulama:

| Model | Doğruluk | Kappa | Ağırlıklı F1 | Low recall |
|---|---|---|---|---|
| Temel çizgi (hep Medium) | %48,39 | 0,000 | 0,316 | 0,000 |
| Naive Bayes | %83,79 | 0,734 | 0,835 | 0,677 |
| **Karar ağacı** | **%90,37** | **0,847** | **0,904** | **0,869** |
| Random Forest | %90,06 | 0,841 | 0,900 | 0,859 |

- **Random Forest doğruluğu artırmadı.** Aradaki fark çok küçük (0,3 puan), ama 200 ağaçlık model tek ağaçtan daha iyi sonuç vermedi. Ayar araması yapılmadı.
- **İki değişken sonucu belirliyor.** Oturum sayısı veya süresi karıştırıldığında doğruluk 41 ve 34 puan düşüyor; yaş, cinsiyet ve konumun etkisi sıfıra yakın.
- **WEKA ile küçük farklar normal.** scikit-learn'ün karar ağacı C4.5 değil CART kullanır, Naive Bayes da kategorik değişkenleri farklı işler.

![Değişken önemi](sonuclar/degisken_onemi.png)

![Karar ağacının karışıklık matrisi](sonuclar/karisiklik_matrisi.png)

### Python ile çalıştırma

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analiz.py
```

Python 3.12 veya üstü gerekir. Tablo ve grafikler `sonuclar/` klasörüne yazılır.

## WEKA yöntemi

1. `PlayerID` her satırda benzersiz olduğu için çıkarıldı; 12 değişken kaldı.
2. Eksik veri kontrol edildi, eksik değer bulunmadı.
3. J48 (`-C 0.25 -M 2`) ve Naive Bayes, 10 katlı çapraz doğrulama ile çalıştırıldı.

WEKA çıktıları: [ön işleme](gorseller/on-isleme.png), [J48](gorseller/j48.png), [Naive Bayes](gorseller/naive-bayes.png)

### WEKA ile yeniden çalıştırma

1. WEKA Explorer'da `online_gaming_behavior_dataset.csv` dosyasını açın.
2. **Preprocess** sekmesinde `PlayerID` değişkenini seçip **Remove** düğmesine basın.
3. **Classify** sekmesinde hedef olarak `EngagementLevel`, test seçeneği olarak **Cross-validation (10)** seçin.
4. `trees > J48` ve `bayes > NaiveBayes` modellerini varsayılan ayarlarla çalıştırın.

## Sınırlılıklar

- Veri seti sentetiktir; sonuçlar gerçek oyuncu davranışını temsil etmeyebilir.
- Ayar (hiperparametre) araması yapılmadı.

## Rapor

[Veri_Madenciligi_Final_Projesi.pdf](Veri_Madenciligi_Final_Projesi.pdf)

Rapordaki iki ifadenin düzeltmesi:

- 9.2: J48'in High sınıfındaki precision değeri 0,901 değil **0,917**'dir (0,901, Low sınıfının değeridir).
- 8.3: 7.524 oyuncunun düştüğü High yaprağının koşulu `SessionsPerWeek > 12` ve `AvgSessionDurationMinutes > 87`'dir.

## Veri seti

Rabie El Kharoua (2024), [Predict Online Gaming Behavior Dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-online-gaming-behavior-dataset), Kaggle. Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dosya değiştirilmeden eklenmiştir.
