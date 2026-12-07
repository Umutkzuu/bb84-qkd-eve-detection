# BB84 Kuantum Anahtar Dağıtımında Dinleyici Tespiti: Klasik ve Kuantum Makine Öğrenmesi

[English](README.md) | Türkçe

Bu depoda, BB84 kuantum anahtar dağıtımı protokolünde dinleme saldırılarının makine öğrenmesi yöntemleriyle
tespit edilip edilemeyeceğini incelediğimiz çalışmanın kaynak kodları, deney betikleri ve sonuçları yer almaktadır.
Protokolü Qiskit ile simüle ettik, gerçekçi ve zamanla değişen kanal gürültüsü altında klasik ve kuantum
sınıflandırıcıları aynı koşullarda karşılaştırdık.

## Özet

Klasik yaklaşımda dinleme, kuantum bit hata oranının (QBER) sabit bir eşiği aşıp aşmadığına bakılarak tespit edilir.
Ancak düşük oranlı bir saldırının eklediği hata, kanal gürültüsünden ayırt edilemeyecek kadar küçük kalabilir.
Bu çalışmada şu sorulara yanıt aradık:

1. QBER eşiğinin ötesindeki özelliklerle düşük oranlı saldırılar daha iyi tespit edilebilir mi?
2. Tespit başarımını sınırlayan temel etken nedir?
3. Kuantum makine öğrenmesi (QSVC, VQC) klasik yöntemlere göre üstünlük sağlar mı?

Ayrı bir test setinde elde ettiğimiz başlıca sonuçlar şunlardır:

- Tek bir oturumun verisine bakıldığında, Z/X intercept-resend saldırısı depolarizing gürültüden ayırt edilemez.
  Oturum içi özelliklerle elde edilebilecek başarımın bilgi kuramsal bir üst sınırı vardır.
- Geçmiş oturumlardan kestirilen kanal taban çizgisi ve birikimli kanıt (CUSUM) kullanıldığında ROC-AUC değeri
  0,727'den (QBER eşiği) 0,891'e yükselmektedir.
- Etiket gerektirmeyen CUSUM dedektörü (AUC 0,889), denetimli modellerle istatistiksel olarak aynı başarımı göstermektedir.
- Aynı bilgi ve aynı ayar bütçesiyle eğitildiğinde QSVC klasik modellerle eşit başarım göstermekte, VQC ise geride kalmaktadır.
  Bu problemde kuantum üstünlüğü gözlemlemedik.

Ayrıntılı sonuçlar [RESULTS.tr.md](RESULTS.tr.md) dosyasında, çalışmanın aşamaları ise [ROADMAP.tr.md](ROADMAP.tr.md) dosyasında yer almaktadır.
Makalenin İngilizce ve Türkçe sürümleri `paper/` klasöründedir.

## Kurulum

Python 3.11 veya üzeri gereklidir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Kullanım

Veri setlerinin üretilmesi:

```bash
python scripts/generate_dataset.py
python scripts/generate_stream_dataset.py
python scripts/generate_dataset.py --sessions 30 --seed 999 --output data/processed/sessions_tune.csv
python scripts/generate_stream_dataset.py --streams 16 --seed 999 --output data/processed/streams_tune.csv
python scripts/generate_dataset.py --seed 2026 --output data/processed/sessions_test.csv
python scripts/generate_stream_dataset.py --seed 2026 --output data/processed/streams_test.csv
```

Deneylerin çalıştırılması:

```bash
python scripts/make_phase1_figures.py      # simülatör doğrulaması
python scripts/make_phase2_figures.py      # saldırı ve kanal modelleri
python scripts/run_phase3.py               # özellik mühendisliği ve zaman bağlamı
python scripts/run_phase4.py               # kuantum sınıflandırıcılar (yaklaşık 1 saat)
python scripts/run_phase5.py               # ayrı test setinde final değerlendirme
```

Tek bir oturumun simülasyonu:

```python
import sys; sys.path.insert(0, "src")
from qkd import run_bb84, InterceptResend, Channel, qber

r = run_bb84(n_qubits=1000, attack=InterceptResend(rate=0.5),
             channel=Channel(depolarizing=0.02, amp_damping=0.02, readout=0.01), seed=0)
print(qber(r))
```

## Klasör yapısı

```
bb84-qkd-eve-detection/
├── src/
│   ├── qkd/          BB84 simülasyonu, saldırı ve kanal modelleri, teorik QBER, metrikler
│   ├── detection/    özellik çıkarımı, klasik ve kuantum modeller, değerlendirme, oturum akışları
│   └── analysis/     her aşamanın deneyleri ve grafikleri
├── scripts/          veri üretimi ve deney betikleri
├── configs/          deney ayarları
├── tests/            birim testleri
├── notebooks/        aşama aşama analiz defterleri (01-05, Türkçe)
├── results/          sonuç tabloları ve grafikler
├── paper/            makale (İngilizce ve Türkçe, IEEE formatı)
├── data/             üretilen veri setleri (depoya eklenmez)
├── README.md         İngilizce açıklama (README.tr.md: Türkçe)
├── ROADMAP.md        çalışmanın aşamaları, İngilizce (ROADMAP.tr.md: Türkçe)
└── RESULTS.md        final sonuçlar, İngilizce (RESULTS.tr.md: Türkçe)
```

## Yöntemin ana hatları

| Bileşen | Açıklama |
|---|---|
| Simülasyon | Qiskit Aer, oturum başına 512 qubit. Clifford dışı devrelerde matrix product state yöntemi |
| Saldırılar | Z/X intercept-resend, Breidbart, taraflı intercept-resend |
| Kanal | Depolarizing, amplitude damping, dedektör okuma hatası. Parametreler oturumdan oturuma değişir |
| Özellikler | QBER, baz ve bit koşullu hata oranları, hata dizisi istatistikleri, geçmiş oturumlara dayalı bağlam özellikleri |
| Modeller | QBER eşiği, lojistik regresyon, random forest, gradient boosting, CUSUM, QSVC, VQC |
| Değerlendirme | 5 katlı (akışlarda gruplu) çapraz doğrulama, ayrı ayar seti, ayrı test seti, bootstrap güven aralıkları |

## Proje sonrası temizlik

Tüm bağımlılıklar proje klasöründeki `.venv` dizinine kurulur. Çalışma tamamlandığında `deactivate` komutunun ardından
`.venv` klasörünü silmek yeterlidir. İndirme önbelleği `pip cache purge` komutuyla temizlenebilir.

## Yazar

Umut Kuzu
