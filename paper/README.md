# Paper

English | Türkçe aşağıda

This folder contains the English and Turkish versions of the paper, prepared in IEEE conference format (two columns).

| File | Content |
|---|---|
| `BB84_Eve_Detection_EN.pdf` | English paper |
| `BB84_Dinleyici_Tespiti_TR.pdf` | Turkish paper |
| `en/main.tex`, `tr/main.tex` | LaTeX sources (IEEEtran) |
| `figures/` | Figures of the paper (PDF and PNG, in both languages) |
| `make_figures.py` | Script that generates the figures from the results in `results/` |

Building:

```bash
python paper/make_figures.py
cd paper/en && pdflatex main.tex && pdflatex main.tex
cd ../tr && pdflatex main.tex && pdflatex main.tex
```

The Turkish version requires the `babel-turkish` package.

---

# Makale

Bu klasörde çalışmanın IEEE konferans formatında (iki sütun) hazırladığımız İngilizce ve Türkçe makaleleri yer almaktadır.
Dosyalar ve derleme adımları yukarıdaki tabloda verilmiştir. Türkçe sürüm için `babel-turkish` paketi gereklidir.
