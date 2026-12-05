# İçme Suyu Kalitesi ve İçilebilirlik Tahmini (ML & XAI)

Bu çalışmada, su numunelerine ait 9 farklı fizikokimyasal parametre üzerinden suyun insan tüketimine uygun olup olmadığını (`Potability`) sınıflandıran bir makine öğrenmesi modeli geliştirilmiştir. Projenin temel odağı yalnızca yüksek tahmin başarısı elde etmek değil; veri sızıntısını (data leakage) önleyen temiz bir önişleme kurgusu oluşturmak, 10 farklı algoritmayı adil koşullarda kıyaslamak ve final modelinin karar mekanizmasını açıklanabilir yapay zekâ (XAI) yöntemleriyle şeffaf biçimde ortaya koymaktır.

## Kullanılan Teknolojiler ve Kütüphaneler

* **Veri Manipülasyonu ve Analiz:** `Python`, `Pandas`, `NumPy`
* **İstatistiksel Testler & Önişleme:** `SciPy`, `Statsmodels` (VIF analizi), `Scikit-learn` (`StandardScaler`, `GridSearchCV`)
* **Makine Öğrenmesi Modelleri:** `Scikit-learn`, `XGBoost`
* **Açıklanabilir Yapay Zekâ (XAI):** `SHAP`, `LIME`
* **Görselleştirme:** `Matplotlib`, `Seaborn`

## Veri Seti Hakkında

Analizlerde Kaggle platformunda yer alan **Water Quality (`water_potability.csv`)** veri seti kullanılmıştır. Toplam 3.276 su örneğinden oluşan veri setinde 9 sayısal giriş değişkeni (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`) ve hedef değişken (`0`: İçilemez, `1`: İçilebilir) bulunmaktadır. Veri setinin **%60,99'u içilemez (1.998)**, **%39,01'i ise içilebilir (1.278)** sınıfındadır.

## Neyi, Neden ve Nasıl Yaptık? (Metodoloji)

### 1. Veri Sızıntısını Önleyen Önişleme ve Temizlik
* **Eksik Veri Yönetimi:** `ph`, `Sulfate` ve `Trihalomethanes` değişkenlerinde ciddi oranda eksik gözlem tespit edilmiştir. Tüm veri setinin genel ortalamasıyla doldurma yapmak sınıflar arası ayrımı bozacağı ve veri sızıntısına yol açacağı için, eksik değerler **hedef sınıf kırılımına (0 ve 1 gruplarına) özel ortalamalarla** tamamlanmıştır.
* **Aykırı Değer ve Ölçeklendirme:** Kimyasal ölçümlerdeki uç değerlerin özellikle mesafe ve gradyan tabanlı modelleri yanıltmasını engellemek amacıyla **IQR (Çeyrekler Açıklığı)** yöntemiyle baskılama uygulanmış, ardından tüm değişkenler `StandardScaler` ile aynı ölçeğe getirilmiştir.

### 2. Bağımsızlık Kontrolü ve Özellik Seçimi
* **Çoklu Doğrusal Bağlantı (Multicollinearity) Testi:** Değişkenlerin birbirini tekrar edip etmediğini görmek için Korelasyon Matrisi ve **VIF (Varyans Şişirme Faktörü)** hesaplanmıştır. En yüksek korelasyon `-0,14`, en yüksek VIF değeri ise `1,036` (`< 10`) çıktığı için hiçbir değişkenin modelden çıkarılmasına gerek duyulmamış, veri kaybı önlenmiştir.
* **Değişken Önem Analizi:** Hem ağaç tabanlı **Random Forest Feature Importance** hem de doğrusal olmayan ilişkileri yakalayan **Mutual Information (MI)** skorları incelendiğinde `Sulfate`, `ph` ve `Hardness` parametrelerinin içilebilirlik kararında en belirleyici üç unsur olduğu görülmüştür.

### 3. Model Kıyaslama ve Hiperparametre Optimizasyonu
* **Veri Bölümleme:** Modelin ezber yapmasını engellemek ve hiperparametre ayarlarını test verisinden izole tutmak için veri **%70 Eğitim / %15 Doğrulama (Validation) / %15 Test** olarak üçe ayrılmıştır.
* **Algoritma Seçimi:** Logistic Regression, Naive Bayes, KNN, SVM, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting ve **XGBoost** olmak üzere **10 farklı algoritma** aynı veri bölünmesi üzerinde eğitilmiştir. Dengesiz sınıf dağılımı nedeniyle temel kıyaslama metriği olarak **F1-Score** seçilmiş ve doğrulama setinde `0.6927` F1-Skoru ile birinci olan **XGBoost** final adayı olarak belirlenmiştir.
* **GridSearchCV Ayarı:** Seçilen XGBoost modelinin genelleme kapasitesini artırmak için **3-Katlı Çapraz Doğrulama (3-Fold CV)** ile hiperparametre taraması yapılmış; en iyi kombinasyon `learning_rate=0.05`, `max_depth=5`, `n_estimators=200` ve `subsample=0.8` olarak bulunmuştur.

## Deneysel Bulgular (XGBoost Performansı)

Optimizasyon sonrasında model hiç görmediği **%15'lik Test Seti** üzerinde değerlendirilmiş ve tüm metriklerde belirgin bir artış sağlanmıştır:

| Değerlendirme Metriği | Doğrulama Seti (Varsayılan) | Final Test Seti (GridSearchCV) |
| :--- | :---: | :---: |
| **Accuracy (Doğruluk)** | %77,60 | **%80,69** |
| **Precision (Kesinlik)** | %74,25 | **%81,29** |
| **Recall (Duyarlılık)** | %64,92 | **%65,62** |
| **F1-Score** | 0.6927 | **0.7262** |

## Model Kararlarının Yorumlanması (XAI)

* **SHAP (Küresel Açıklanabilirlik):** Modelin tüm veri seti genelindeki karar mantığı incelendiğinde, `Sulfate` ve `ph` değerlerindeki değişimlerin tahmin olasılığını hem pozitif hem negatif yönde en güçlü iten faktörler olduğu doğrulanmıştır.
* **LIME (Yerel Açıklanabilirlik):** Tekil su örnekleri bazında inceleme yapılarak, bir numunenin neden "içilebilir" veya "içilemez" sınıfına atandığı ilgili örneğin kimyasal eşik değerleri üzerinden somutlaştırılmıştır.

## Depo Yapısı

* `icme_suyu_kalitesi_analiz.ipynb` — Veri önişleme, istatistiksel testler, 10 modelin eğitimi, optimizasyon ve SHAP/LIME grafiklerini içeren Jupyter/Colab çalışma dosyası.
* `icme_suyu_kalitesi_sunum.pdf` — Bulguların ve görsel analizlerin derlendiği sunum raporu.
* `water_potability.csv` — Çalışmada kullanılan ham veri seti.
