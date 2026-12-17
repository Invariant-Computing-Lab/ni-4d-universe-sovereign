# Egemen 4B fiziksel operatör — Türkçe özet

**Emirhan Yıldırım · Invariant Computing Lab · ORCID 0009-0002-5884-3660**

Bu bağımsız makale, dinamik yasayı öğrenilen modelin ana dönüşümü olarak kuruyor. Sonlu Weil metriği (M2), ortogonal bağlantı (V43), ters-simetrik doğrusal olmayan tensör (M4) ve Cayley–Midpoint zaman adımı aynı matematiksel yapı içinde çalışıyor. Gerçek OLMoE iç katman yörüngeleriyle eğitilen 64 modluk operatör, dışarıdan durum kırpması veya küre-retraksiyonu olmadan kendi durumunu ilerletiyor.

## Ana bulgular

- V1.2.2 A100 deneyi 10/10; daha kapsamlı V1.3 deneyi 9/10 kapı geçti.
- Beş Cayley modeli, 4.096 gerçek başlangıcın tamamında FP32 ve FP64 ile 1.000 adım enerji sınırını korudu. Canonical FP64 son-adım maksimum enerji oranı 0,125843.
- V43 bağlantısı görülmemiş derinlikte geometrik eylemi %44,318 azalttı. Enerji yakalamada PCA daha güçlü bir taban oldu.
- B0-only 2.082 öğrenilebilir parametreyle tam Canonical'ın 131.106 parametresine yakın modal doğruluk ve daha düşük derinlik-OOD hatası verdi.
- Standart ve PCA-MLP uzun ufukta sonlu enerjiye sahip yörüngelerini kaybetti; spectral-norm rakip FP64'te %93,066 sonluluk gösterse de aşırı enerji büyümesi yaşadı.

## Bilimsel konum

Enerji kararlılığı ile tahmin doğruluğu ayrı ölçülür. PCA-Cayley de kararlı olduğundan cebirsel garantinin temel nedeni integratör ve dinamik kısıtlardır. V43'ün bağımsız rolü bağlantı geometrisi ve taşınan ayar kovaryansıdır. V1.3 A3'te rastgele %5 pertürbasyon %20 büyüme eşiğine ulaşmadı; sonuç makbuzda FAIL olarak kalır. Çalışma, sonlu 8.192 boyutlu çekirdekten çıkarılan 64 modlu dinamiğin deneyidir; tam dil modeli ikamesi veya sürekli Milenyum problemlerinin ispatı değildir.

## Yayın ve sunum sırası

1. GitHub: Invariant-Computing-Lab altında yeni bağımsız `ni-4d-universe-sovereign` deposu. `verify_release.py` ile kontrol edilen arşivi yükle; girişim depolarına yazma.
2. GitHub commit SHA ve public URL'yi doğrula. Preprint ve Zenodo metadata ilişkilerini bu gerçek URL ile güncelle; yeniden derle ve manifesti yenile.
3. Zenodo: bağımsız İngilizce `main.pdf` ve kaynak arşivi ile preprint kaydı; yazara ORCID, CC BY 4.0, GitHub ilişkisi. Yazılım kaydı ayrı olacaksa Apache-2.0 kullan. DOI atanmadıkça DOI yazma.
4. OSF: aynı makale ve denetim arşivini, gerçek GitHub ve Zenodo adreslerini bağlayarak kaydet. arXiv için `arxiv_source.tar.gz` kullan; ilgili alan ve kabul koşullarını gönderimden önce doğrula.

Paylaşım cümlesi: “A gauge-covariant, energy-controlled autonomous neural operator built from a finite physical core, evaluated on real transformer trajectories with matched baselines, physical ablations and an open reproducibility ledger.”
