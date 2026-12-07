# Sonuçlar

[English](RESULTS.md) | Türkçe

Bu belgede çalışmanın final sonuçlarını sunuyoruz. Aşağıdaki tüm değerler, modeller ve hiperparametreler
dondurulduktan sonra hiç kullanılmamış test setlerinde (seed 2026) yaptığımız tek seferlik değerlendirmeden elde edilmiştir.

## Deney düzeni

| Veri seti | Seed | Kullanım |
|---|---|---|
| `sessions.csv` (960 oturum), `streams.csv` (48 akış, 60'ar oturum) | 42, 7 | Eğitim ve 5 katlı çapraz doğrulama |
| `sessions_tune.csv` (480 oturum), `streams_tune.csv` (16 akış) | 999 | Hiperparametre ayarı ve özellik seçimi |
| `sessions_test.csv` (960 oturum), `streams_test.csv` (48 akış) | 2026 | Final test |

BB84 protokolünü Qiskit Aer ile, oturum başına 512 qubit kullanarak simüle ettik. Kanal parametreleri her oturumda
değişmektedir: depolarizing p ≤ 0,06, amplitude damping γ ≤ 0,06, okuma hatası ε ≤ 0,02. Akışlarda kanal yavaşça
sürüklenmekte, Eve 15. ile 45. oturumlar arasında devreye girmektedir. Saldırı türleri Z/X intercept-resend,
Breidbart ve taraflı intercept-resend, saldırı oranları 0,05, 0,1, 0,2 ve 0,5'tir.

Güven aralıklarını 1000 tekrarlı bootstrap ile hesapladık. Akışlarda yeniden örneklemeyi akış düzeyinde yaptık.
Yüzde 5 yanlış pozitif oranına karşılık gelen eşikleri eğitim verisinin çapraz doğrulama skorlarından seçtik.
Test verisini eşik seçiminde kullanmadık.

## 1. Ana sonuçlar

### Bağımsız oturumlar

| Model | ROC-AUC [%95 GA] | Dengeli doğruluk | FPR = %5'te TPR |
|---|---|---|---|
| QBER eşiği | 0,793 [0,767; 0,820] | 0,705 | 0,442 |
| Lojistik regresyon (v2) | 0,838 [0,812; 0,861] | 0,755 | 0,471 |
| Random forest (v2) | 0,835 [0,809; 0,858] | 0,754 | 0,479 |
| Gradient boosting (v2) | 0,811 [0,784; 0,837] | 0,732 | 0,385 |
| Lojistik regresyon (PCA-4) | 0,838 [0,813; 0,862] | 0,756 | 0,462 |
| QSVC (PCA-4, 4 qubit) | 0,836 [0,810; 0,859] | 0,752 | 0,462 |

### Oturum akışları

| Model | ROC-AUC [%95 GA] | Dengeli doğruluk | FPR = %5'te TPR |
|---|---|---|---|
| QBER eşiği | 0,727 [0,664; 0,791] | 0,630 | 0,284 |
| Lojistik regresyon (v2, bağlamsız) | 0,773 [0,706; 0,840] | 0,671 | 0,316 |
| Lojistik regresyon (v2 ve bağlam) | 0,883 [0,807; 0,944] | 0,807 | 0,676 |
| Random forest (v2 ve bağlam) | 0,891 [0,819; 0,949] | 0,814 | 0,684 |
| QSVC (seçilmiş 4 özellik, 4 qubit) | 0,889 [0,819; 0,949] | 0,798 | 0,713 |
| CUSUM (etiketsiz, h = 8) | 0,889 [0,818; 0,951] | 0,801 | 0,616 |

Test sonuçları çapraz doğrulama sonuçlarıyla tutarlıdır. Örneğin bağımsız oturumlarda lojistik regresyon için
çapraz doğrulamada 0,841, testte 0,838; akışlarda bağlam özellikleriyle çapraz doğrulamada 0,887, testte 0,883 elde ettik.

## 2. İstatistiksel karşılaştırmalar

Eşleştirilmiş bootstrap ile hesapladığımız ROC-AUC farkları aşağıdadır.

| Karşılaştırma | Fark | %95 GA | Sonuç |
|---|---|---|---|
| Lojistik regresyon (v2) ile QBER eşiği | +0,044 | [+0,026; +0,064] | Anlamlı |
| Bağlamlı ile bağlamsız lojistik regresyon | +0,110 | [+0,051; +0,165] | Anlamlı |
| Bağlamlı lojistik regresyon ile QBER eşiği | +0,156 | [+0,097; +0,211] | Anlamlı |
| QSVC (PCA-4) ile lojistik regresyon (PCA-4) | -0,002 | [-0,006; +0,001] | Anlamlı değil |
| QSVC (seçilmiş 4) ile bağlamlı lojistik regresyon | +0,007 | [-0,008; +0,025] | Anlamlı değil |
| CUSUM ile bağlamlı lojistik regresyon | +0,007 | [-0,014; +0,030] | Anlamlı değil |

## 3. Tespit sınırı

Yüzde 5 yanlış pozitif oranında, test akışlarındaki tespit oranları:

| Model ve saldırı | r = 0,05 | r = 0,10 | r = 0,20 |
|---|---|---|---|
| QBER eşiği, Z/X intercept-resend | 0,11 | 0,29 | 0,67 |
| Bağlamlı lojistik regresyon, Z/X intercept-resend | 0,32 | 0,97 | 1,00 |
| Bağlamlı lojistik regresyon, Breidbart | 0,58 | 0,95 | 0,99 |
| CUSUM, Z/X intercept-resend | 0,26 | 0,89 | 0,93 |

Donmuş eşikle (h = 8) çalışan etiketsiz CUSUM, test akışlarının yüzde 8'inde Eve devreye girmeden alarm verdi.
Saldırı oranı 0,2 ve 0,1 olan akışların tamamını sırasıyla ortanca 2 ve 3,5 oturumda, 0,05 olan akışların ise
yüzde 60'ını ortanca 5 oturumda yakaladı. Zaman bağlamı kullanılmadığında, bağımsız oturumlarda oranı 0,1 ve altında
olan saldırılar yalnızca yüzde 7 ile 30 arasında bir oranla tespit edilebildi.

## 4. Başlıca bulgular

1. Tek bir oturumun istatistiklerinde Eve ile depolarizing gürültü ayırt edilemez, çünkü ikisi de Z ve X durumlarına
   simetrik hata ekler. Oturum içi özelliklerle elde edilen AUC, blok büyüse de 0,81 civarında kalmaktadır.
   Kanal parametreleri bilindiğinde 4096 qubitte 0,99'a ulaşmaktadır.
2. Eksik bilgi kanalın taban çizgisidir ve geçmiş oturumlar bu bilgiyi sağlamaktadır. Bağlam özellikleri AUC'yi
   anlamlı biçimde 0,110 artırmıştır. En güçlü tek sinyal birikimli kanıttır.
3. Etiket gerektirmeyen CUSUM, denetimli modellerle aynı başarımı göstermektedir. Pratik bir sistemde etiketli
   saldırı verisine gerek yoktur.
4. Kuantum üstünlüğü gözlemlemedik. QSVC aynı bilgiyle klasik modellere istatistiksel olarak eşittir, VQC geride kalmaktadır.
   Ayar sırasında seçilen kuantum kernel klasik bir kernel'e indirgenen bölgededir ve gürültüsüz simülatörde seçilen
   ayar shot gürültüsü altında belirgin biçimde kötüleşmektedir.
5. Saldırı türü ayırt edilememektedir (dengeli doğruluk 0,44, şans düzeyi 0,25). Z/X intercept-resend ve Breidbart
   birbirine karışmaktadır.
6. Eve'in bildiği anahtar oranı R² = 0,74 ile tahmin edilebilmektedir. Ancak tek başına QBER de aynı değeri vermektedir.
   Breidbart saldırısının aynı QBER ile elde ettiği ek bilgi gözlemlenebilir verilerde görünmemektedir.

## 5. Hesaplama maliyeti

| Model | Eğitim süresi (s) | Çıkarım süresi (ms/oturum) |
|---|---|---|
| Lojistik regresyon | 0,01 - 0,04 | 0,001 - 0,002 |
| Random forest | 0,6 - 1,2 | 0,03 - 0,08 |
| QSVC (statevector simülasyonu) | 3,7 - 26,8 | 3,4 - 10,2 |
| CUSUM | 0 | ihmal edilebilir |

Gerçek donanımda QSVC her yeni oturum için eğitim setindeki her örnekle bir kernel devresi çalıştırmak zorundadır.
Bu da oturum başına yaklaşık 2880 devre ve her devre için çok sayıda ölçüm anlamına gelir.

## 6. Sınırlamalar

- Tüm sonuçlar simülasyona dayanmaktadır. Kapı gürültüsünü yaklaşık bir global depolarizing modeliyle temsil ettik.
- Saldırı ailesi intercept-resend türevleriyle sınırlıdır. Foton sayısı ayırma, Truva atı ve dedektör kör etme
  saldırıları kapsam dışında kalmıştır.
- Oturum başına 512 qubit, gerçek sistemlerdeki blok boyutlarının çok altındadır.
- 48 test akışı, akış sonuçlarındaki güven aralıklarını geniş tutmaktadır.
