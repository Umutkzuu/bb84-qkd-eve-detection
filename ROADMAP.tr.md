# Çalışmanın Aşamaları

[English](ROADMAP.md) | Türkçe

Bu belgede, çalışmayı oluşturan altı aşamanın her birinde neyi amaçladığımızı, bu amaçla neler yaptığımızı ve
hangi bulgulara ulaştığımızı özetliyoruz.

**Araştırma sorusu:** Kanal gürültüsü ile düşük oranlı bir dinleme saldırısını birbirinden ayırt etmede,
klasik QBER eşiğinin ötesine makine öğrenmesiyle, özellikle de kuantum makine öğrenmesiyle geçilebilir mi?

---

## Aşama 0. Altyapı

**Amaç.** BB84 protokolünü ve dinleme saldırısını simüle edebilen, sonraki aşamalara temel oluşturacak bir yazılım
altyapısı kurmak.

**Yaptıklarımız.**
- Alice, Eve, kanal ve Bob adımlarını içeren BB84 simülatörünü Qiskit ve Aer ile yazdık. Eve'in ölç ve yeniden gönder
  saldırısını, ara ölçümün ardından baz dönüşümü uygulayarak klasik geri besleme gerektirmeden modelledik.
- Tam, kısmi ve baz açısından taraflı intercept-resend saldırılarını ve depolarizing kanal gürültüsünü ekledik.
- QBER, baz bazında QBER ve Shor-Preskill güvenli anahtar oranı hesaplarını yazdık.
- İlk veri setini üretip QBER eşiği, lojistik regresyon ve random forest ile ön sonuçlar aldık.

**Bulgular.** Sabit gürültü düzeylerinde QBER eşiği yaklaşık yüzde 90 doğruluk sağladı. Ancak saldırı oranının
yüzde 10 ve altında olduğu durumlarda doğruluk yüzde 78'e düştü. Çalışmanın odaklanacağı zor bölge burasıdır.

## Aşama 1. Simülatörün doğrulanması

**Amaç.** Simülatörün teorik beklentilerle uyumlu sonuç ürettiğini göstermek.

**Yaptıklarımız.**
- Saldırı oranına göre QBER'in teorik değerini (r/4) ve depolarizing gürültüye göre teorik değerini (p/2) türettik,
  simülasyon sonuçlarıyla karşılaştırdık.
- QBER ile güvenli anahtar oranı ilişkisini ve yüzde 11 güvenlik eşiğini inceledik.
- Saldırı oranı ve gürültü düzeyine göre QBER haritasını çıkararak saldırının gürültüden ayırt edilemediği bölgeyi belirledik.

**Bulgular.** Simülasyon ile teori arasındaki ortalama sapma 0,004 oldu. Yalnızca gürültü içeren bir oturum (p = 0,05)
ile daha düşük gürültü ve yüzde 4 oranında saldırı içeren bir oturum aynı QBER değerini (yaklaşık 0,026) verdi.
Bu durum, tek başına QBER eşiğinin bu iki durumu ayıramayacağını gösterdi.

## Aşama 2. Gerçekçi saldırı ve kanal modelleri

**Amaç.** Modeli gerçek sistemlere yaklaştırmak ve QBER eşiğinin bu koşullardaki başarımını ölçmek.

**Yaptıklarımız.**
- Z ve X bazlarının ortasında ölçüm yapan Breidbart saldırısını ekledik. Eve'in elde ettiği bilgiyi ölçen bir metrik tanımladık.
- Amplitude damping ve dedektör okuma hatası modellerini ekledik. Okuma hatasını yalnızca Bob'un ölçümüne uyguladık.
- Kanal parametrelerinin her oturumda rastgele değiştiği bir kanal örnekleyici yazdık.
- Clifford dışı işlemler içeren devrelerde simülasyonun yavaşlamasını önlemek için matrix product state yöntemini kullandık.
- Sınıfları dengeleyerek 960 oturumluk yeni bir veri seti ürettik.

**Bulgular.**
- Breidbart saldırısı Z/X saldırısıyla aynı QBER'i (yüzde 25) üretirken Eve'in bit tahmin doğruluğunu yüzde 75'ten
  yüzde 85'e çıkardı. QBER, sızan bilginin bir ölçüsü değildir.
- Amplitude damping de baz asimetrisi üretti. Asimetrinin büyüklüğünün değil, yönünün bilgi taşıdığını gördük.
- Rastgele kanal altında QBER eşiğinin doğruluğu yüzde 90'dan yüzde 73'e düştü.

## Aşama 3. Özellik mühendisliği, değerlendirme ve zaman bağlamı

**Amaç.** Oturum içi özelliklerle ne kadar kazanç elde edilebileceğini belirlemek, başarımı sınırlayan etkeni bulmak
ve bu sınırın nasıl aşılabileceğini test etmek.

**Yaptıklarımız.**
- Baz ve Alice biti koşullu hata oranları, Bob'un bit eğilimi ve kayan pencere istatistikleri gibi yeni özellikler tanımladık.
- 5 katlı çapraz doğrulama, dengeli doğruluk, ROC-AUC ve zor alt küme metriklerini içeren bir değerlendirme altyapısı kurduk.
- Kanal parametrelerinin bilindiği varsayımıyla bir üst sınır (oracle) deneyi yaptık.
- Oturum başına qubit sayısını 256'dan 4096'ya artırarak blok boyutunun etkisini ölçtük.
- Kanalın yavaşça değiştiği ve Eve'in belirli bir noktada devreye girdiği oturum akışları ürettik. Yalnızca geçmiş
  oturumları kullanan nedensel bağlam özellikleri ve CUSUM istatistiği tanımladık.
- Etiket kullanmayan CUSUM alarmı için yanlış alarm oranı ile tespit gecikmesi arasındaki dengeyi inceledik.

**Bulgular.**
- Z/X intercept-resend saldırısı ile depolarizing gürültü, tek oturumun istatistiklerinde birbirinin aynısıdır.
  Blok büyüse de oturum içi özelliklerle elde edilen AUC 0,81 civarında kaldı.
- Kanal parametreleri bilindiğinde AUC 4096 qubitte 0,99'a ulaştı. Eksik olan bilgi kanalın taban çizgisidir.
- Geçmiş oturumlardan kestirilen taban çizgisi ve CUSUM, akışlarda AUC'yi 0,78'den 0,89'a çıkardı.
  En önemli tek özellik birikimli kanıt oldu.

## Aşama 4. Kuantum sınıflandırıcılar

**Amaç.** Kuantum makine öğrenmesinin klasik yöntemlere göre üstünlük sağlayıp sağlamadığını adil bir protokolle test etmek.

**Yaptıklarımız.**
- ZZ feature map tabanlı fidelity kernel ile QSVC ve RealAmplitudes ansatz'ı ile VQC modellerini scikit-learn uyumlu biçimde yazdık.
- Karşılaştırmayı adil kılmak için klasik modelleri de aynı dört boyutlu girdiyle eğittik. Hiperparametreleri ayrı bir
  ayar veri setinde, iki taraf için aynı genişlikte ızgaralarla seçtik. VQC'nin 300 örnekle eğitildiği durumda
  klasik eşleri de aynı veri bütçesiyle raporladık.
- Qubit sayısı, feature map derinliği ve açı ölçeği üzerinde ablasyon yaptık, kernel değerlerinin yoğunlaşmasını ölçtük.
- Shot gürültüsü ve yaklaşık bir kapı gürültüsü modeli altında QSVC'nin dayanıklılığını inceledik.
- Temel bileşen analizi yerine ayar setinde seçilen dört özelliği doğrudan qubitlere vermeyi denedik.

**Bulgular.**
- QSVC aynı bilgiyle klasik modellere eşit başarım gösterdi (oturumlarda 0,839 ile 0,838, akışlarda 0,892 ile 0,891).
  VQC geride kaldı (0,77 ile 0,80).
- Ayar sırasında seçilen en iyi kuantum kernel, küçük açı ölçeğinde klasik bir kernel'e indirgenen bölgede bulundu.
- Büyük açı ölçeğinde ve çok qubitte kernel değerleri sıfırda yoğunlaştı ve başarım düştü.
- Dört qubitlik girdi bütçesi asıl darboğazdı. Temel bileşen analizi akışlarda AUC'yi 0,887'den 0,806'ya düşürdü,
  seçilen dört özellik bu kaybı tamamen giderdi.
- Gürültüsüz simülatörde seçilen kernel, 4096 shot ile AUC 0,839'dan 0,734'e düştü. Daha büyük açı ölçeği gürültüye
  daha dayanıklıydı (yaklaşık 0,81), ancak klasik modelin altında kaldı.

## Aşama 5. Final değerlendirme

**Amaç.** Önceki aşamalarda seçilen modellerin ve ayarların genelleştiğini, hiç kullanılmamış verilerde doğrulamak.

**Yaptıklarımız.**
- Farklı bir seed ile 960 oturumluk ve 48 akışlık ayrı test setleri ürettik.
- Modelleri, hiperparametreleri ve yüzde 5 yanlış pozitif oranına karşılık gelen eşikleri dondurduk.
  Eşikleri eğitim verisinin çapraz doğrulama skorlarından seçtik.
- Her modeli test setinde bir kez değerlendirdik. Bootstrap ile yüzde 95 güven aralıkları ve eşleştirilmiş farklar hesapladık.
- Saldırı türüne ve oranına göre tespit oranlarını, saldırı türü sınıflandırmasını ve Eve'in bildiği anahtar oranının
  regresyonunu inceledik.

**Bulgular.**
- Test sonuçları çapraz doğrulama sonuçlarıyla tutarlı çıktı (örneğin 0,887 ile 0,883).
- Zaman bağlamının katkısı (+0,110 AUC) istatistiksel olarak anlamlıydı.
- Etiketsiz CUSUM (AUC 0,889) denetimli modellerle aynı düzeydeydi. Yüzde 10 oranındaki saldırıların tamamını,
  ortanca 3,5 oturumda yakaladı.
- QSVC ile klasik modeller arasındaki fark anlamlı değildi.
- Saldırı türü ayırt edilemedi (dengeli doğruluk 0,44). Sızan bilgi büyük ölçüde QBER'in bir fonksiyonu olarak kaldı.

## Aşama 6. Raporlama

**Amaç.** Çalışmayı yayımlanabilir bir biçimde belgelemek.

**Yaptıklarımız.**
- Çalışmayı IEEE konferans formatında, İngilizce ve Türkçe olarak iki makale halinde yazdık (`paper/`).
- Sonuçları [RESULTS.tr.md](RESULTS.tr.md) dosyasında, yeniden üretim adımlarını [README.tr.md](README.tr.md) dosyasında, her ikisini de İngilizce ve Türkçe olarak topladık.

## Açık kalan çalışmalar

- Yaklaşık kapı gürültüsü modelinin Aer gürültü modeliyle doğrulanması
- Küçük bir kernel matrisinin gerçek kuantum donanımında hesaplanması
- Foton sayısı ayırma (PNS) ve dedektör kör etme gibi saldırıların modele eklenmesi
- Daha büyük blok boyutları ve daha fazla akışla güven aralıklarının daraltılması
