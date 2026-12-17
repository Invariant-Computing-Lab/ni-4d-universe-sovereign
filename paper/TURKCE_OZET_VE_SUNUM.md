# Egemen 4B fiziksel operatör — V1.0.1 Türkçe özet

**Emirhan Yıldırım — Invariant Computing Lab**  
ORCID: [0009-0002-5884-3660](https://orcid.org/0009-0002-5884-3660)  
Resmi depo: https://github.com/Invariant-Computing-Lab/ni-4d-universe-sovereign  
Doğrulanan revizyon tabanı: `7739846ee867f6b05c59cb8fe39088d3d284056c`

## Mimari tez

Sonlu derinlikte eğitilmiş residual operatörün özerk evrimi, bileşen ağırlıklarını normalize etmekle kendiliğinden kararlı hâle gelmez. Bu bağımsız ana makale, fiziksel değişmezleri dışarıdan onarım yerine doğrudan dinamik yasaya gömer. Üç yapısal ilke aynı yanlışlanabilir hesaplama motorunda birleşir: Riemann/Weil spektral pozitifliği (M2), dört boyutlu düzgün Poincaré hattından esinlenen O(4) lif, bağlantı ve holonomi tutarlılığı (V43), Navier–Stokes esinli ters-simetrik enerji korunumu (M4). NATURA ve NI önceki kuramsal temeli oluşturur; çalışma onların sürüm güncellemesi değildir.

## Ana bulgular

- V1.2.2 (`NVIDIA A100 80GB PCIe`): 10/10 PASS; genişletilmiş V1.3 (`NVIDIA A100-SXM4-80GB`): 9/10 PASS.
- V43, gerçek OLMoE test durumlarında düz bağlantıya göre **159,10×** enerji yakalar (%58,225 ve %0,366; oran yuvarlanmamış makbuz değerlerinden). Eğitimde görülmemiş L10–L14 derinliğinde geometrik eylemi %44,318 azaltır.
- Beş yapı-koruyan model, 4.096 gerçek başlangıcın tamamında FP32 ve FP64 ile 1.000 adım boyunca %100 sonluluk ve ≤1,0 enerji oranı korur; Canonical FP64 son-adım maksimumu 0,125843. MLP ve PCA-MLP %0,000 sonluluk / INF maksimumla çöker; spectral normalization + weight decay MLP, FP64'te %93,066 sonluluğa rağmen INF maksimum ve sonlu sağ kalanlarda 3,8348e+39 medyan enerji oranı verir.
- **B0-only fiziksel çekirdek ekonomisi:** 2.082 parametreyle 131.106 parametreli Canonical'a göre 62,97× daha küçük; dört-adım in-range L2 hatası %51,783 ve %51,803. L10–L14 OOD'de B0-only %45,559 L2 / 0,98729 kosinüs ile Canonical'ın %58,947 / 0,86246 sonucunu geçer.
- Dinamik yasa ve geometri ayrışır: dört fiziksel model O(4) ayar kovaryansını 9,44e-16–1,71e-15 düzeyinde korurken PCA-Cayley 0,8565 ve Öklidyen modeller 0,8714–0,9759 hata verir. Cayley enerji kararlılığı sağlar; V43 fiziksel ayar geometrisini ve görülmemiş derinlikteki bağlantı eylemini belirler.

## Kapsam, yanlışlama dürüstlüğü ve sonraki adımlar

V1.3 A3 Random 5% sonucu 1,160817 < 1,20 olduğundan FAIL'dir; eşik değiştirilmedi. PCA enerji yakalama kriterinde üstündür; geometrik eylem azalması sinyal yeniden kurma garantisi değildir. Kısa vadede bazı MLP tahmin hataları daha düşüktür ve doğruluk bayrakları geçmemiştir. Kararlılık öğretmen ekstrapolasyonu veya zaman doğruluğu garantisi değildir. Ölçüm 8.192 boyutlu sonlu çekirdekten çıkarılan 64 modlu iç-durum dinamiğine aittir; token logiti, tam dil modeli ikamesi veya sürekli Milenyum problemlerinin ispatı değildir. W-only kontrolü ve tek tohumlu deney, sabit tensörün zorunluluğu hakkında daha fazla ablasyon gerektirir. Yeni GPU harcaması $0.00; yeni CPU inşası tarihsel mühürlü 8.192-boyutlu artefaktın byte-byte yeniden üretimi değildir.

## Yayın ve sunum

Zenodo: `main.pdf`, `arxiv_source.tar.gz` ve tam V1.0.1 ZIP; makale CC BY 4.0, kod Apache-2.0. ORCID ve resmi depo bağlantısı metadata'ya işlendi. DOI henüz atanmadı. OSF metadata aynı makale ve açık denetim paketini bağlar.

Paylaşım cümlesi: “A gauge-covariant, energy-controlled autonomous neural operator built from a finite physical core, evaluated on real transformer trajectories with matched baselines, physical ablations and an open reproducibility ledger.”
