# Veri Madenciliği Dersi Projesi

**Konu:** Çevrimiçi oyun davranışlarından oyuncu bağlılığı (engagement) tahmini

40.034 oyuncu kaydını kullanarak oyuncunun bağlılık seviyesini (High / Medium / Low) tahmin eden iki sınıflandırma modelini WEKA ile karşılaştırır. Beykent Üniversitesi Bilgisayar Programcılığı, Veri Madenciliği dersi final projesi (Haziran 2026).

**Araçlar:** WEKA 3.8, J48 (C4.5 karar ağacı), Naive Bayes, 10 katlı çapraz doğrulama

## Sonuçlar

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

## Yöntem

1. `PlayerID` her satırda benzersiz olduğu için çıkarıldı; 12 değişken kaldı.
2. Eksik veri kontrol edildi, eksik değer bulunmadı.
3. J48 (`-C 0.25 -M 2`) ve Naive Bayes, 10 katlı çapraz doğrulama ile çalıştırıldı.

WEKA çıktıları: [ön işleme](gorseller/on-isleme.png), [J48](gorseller/j48.png), [Naive Bayes](gorseller/naive-bayes.png)

## Yeniden çalıştırma

1. WEKA Explorer'da `online_gaming_behavior_dataset.csv` dosyasını açın.
2. **Preprocess** sekmesinde `PlayerID` değişkenini seçip **Remove** düğmesine basın.
3. **Classify** sekmesinde hedef olarak `EngagementLevel`, test seçeneği olarak **Cross-validation (10)** seçin.
4. `trees > J48` ve `bayes > NaiveBayes` modellerini varsayılan ayarlarla çalıştırın.

## Sınırlılıklar

- Veri seti sentetiktir; sonuçlar gerçek oyuncu davranışını temsil etmeyebilir.
- Yalnızca iki model denendi, ayar (hiperparametre) araması yapılmadı.

## Rapor

[Veri_Madenciligi_Final_Projesi.pdf](Veri_Madenciligi_Final_Projesi.pdf)

Rapordaki iki ifadenin düzeltmesi:

- 9.2: J48'in High sınıfındaki precision değeri 0,901 değil **0,917**'dir (0,901, Low sınıfının değeridir).
- 8.3: 7.524 oyuncunun düştüğü High yaprağının koşulu `SessionsPerWeek > 12` ve `AvgSessionDurationMinutes > 87`'dir.

## Veri seti

Rabie El Kharoua (2024), [Predict Online Gaming Behavior Dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-online-gaming-behavior-dataset), Kaggle. Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dosya değiştirilmeden eklenmiştir.
