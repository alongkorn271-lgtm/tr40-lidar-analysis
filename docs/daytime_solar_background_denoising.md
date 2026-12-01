# ลด noise จากแสงอาทิตย์ด้วยการประมวลผลข้อมูล — สภาพจริงของ TR40 และสิ่งที่ paper บอก

บันทึกการศึกษาวิธีลด noise จากแสงอาทิตย์ (sky background) ด้วยการประมวลผลข้อมูล เพื่อหาวิธีที่นำมาใช้กับ TR40 ได้

เขียนเมื่อ 2026-09-30 · สถานะ: **หยุดไว้ก่อน ยังไม่ได้ลงมือทำ** (บันทึกตามที่ค้นเจอ)

การค้นเอกสารทำโดยตรวจรายการอ้างอิงทุกเรื่องกับ Crossref, หน้า publisher, PubMed หรือ arXiv
เรื่องที่ติดป้าย [FT] คือได้อ่านฉบับเต็มแล้ว ที่เหลืออ่านแค่ abstract ส่วนข้อความที่ติดป้าย
"(ความเห็นเรา)" เป็นการตีความสำหรับ TR40 เอง ไม่ได้มาจาก paper

---

## 1. สภาพกลางวันของ TR40 (วัดจริง 2026-09-15, HV 750/750, 3.75 m, 2400 shots)

| สิ่งที่วัด | กลางวัน | กลางคืน |
|---|---|---|
| photon background (raw) | 75–144 MHz (07:00–17:30) | 1.5–1.8 MHz |
| N·τ ของ dead time | 0.35–0.70 → SNR เหลือ 30–65 % | ≈ 0.01 |
| กระแส PMT | 25–194 µA เกินลิมิต 100 µA ช่วง ~09:30–16:00 | ≈ 0 |
| ความสูงที่ใช้ได้ ⊥ (SNR ≥ 3 ต่อ 30 m) | มัธยฐาน 2.5 km (ต่ำสุด 1.7 km) | 3.6 km |

- ช่วงเที่ยง ~1.5–2×10⁴ background counts ต่อ bin ต่อไฟล์ (bin 3.75 m = 25 ns, 6000 shots)
  ระดับนี้ใช้ Gaussian แทน Poisson ได้ ตัวที่สำคัญคือ variance จริง ซึ่งรวมการขยาย noise ของ
  dead time σ/(1−Nτ)² ที่ pipeline ใช้อยู่แล้ว (ความเห็นเรา)
- **สิ่งที่ software แก้ได้:** background shot noise (เฉลี่ย/denoise) และการประมาณ background/dead time
- **สิ่งที่ software แก้ไม่ได้:** กระแส PMT เกิน (analog ใช้ไม่ได้), analog ∥ ชนเพดาน, และ
  bias ของการลบ background (smoothing ทำให้ ramp ที่ bias ดู "สะอาด" ได้แต่ไม่หาย)
- ทางแก้ที่ใหญ่ที่สุดยังเป็น optics: sky background ∝ มุมรับแสง (FOV 3.9 mrad กว้าง) × ความกว้าง filter
  → filter แคบ (Alluxa) + field stop เล็ก + ND ช่อง ∥ ([analog_range_and_hv.md](analog_range_and_hv.md))
- ไฟล์ละ 10 นาทีทุก 30 นาที แกนเวลาห่างเกินไปสำหรับวิธี 2D (time–height) → วิธีตามระยะทีละโปรไฟล์
  เหมาะกว่า จนกว่าจะเก็บไฟล์ถี่ขึ้นหรือแบ่ง sub-accumulation (ความเห็นเรา)
- เครื่องนี้มีแค่ `scipy` (ยังไม่มี PyWavelets, PyEMD, scikit-image, bm3d, torch)

---

## 2. วิธีลด noise โดยตรง (ผลการค้นสายที่ 1)

### 2.1 Wavelet thresholding
1. **Fang & Huang (2004)** Optics Communications 233, 67–76 · doi:10.1016/j.optcom.2004.01.017 —
   DWT thresholding ทีละโปรไฟล์ เทียบ Butterworth · สมมติ white noise · รายงานผลเชิงคุณภาพ ·
   เลือก basis/level ยาก · ใช้เป็น baseline ราคาถูก
2. **Zhou et al. (2013)** Optics and Lasers in Engineering 51(8), 961–966 · doi:10.1016/j.optlaseng.2013.02.011 —
   soft-threshold wavelet สำหรับ "strong background light" กลางวันโดยตรง · ผลเชิงคุณภาพ
3. **Yorks et al. (2021)** Atmosphere 12(5), 606 · doi:10.3390/atmos12050606 [FT] — เทียบ PCA / wavelet /
   Butterworth / Gaussian กับข้อมูลกลางวันของ CATS · เลือก wavelet ของ scikit-image ("rbio1.3", 3 levels,
   σ = ส่วนเบี่ยงเบนของ background ใต้พื้นดิน) · SNR +75 % ที่ 1064 nm, ตรวจเจอชั้นมากขึ้น 30 % ·
   **สูตรที่เอาไปใช้ได้ทันที** โดยเอา σ จาก pretrigger 1024 bin และทำ 1D

### 2.2 EMD / EEMD / VMD
4. **Wu, Liu & Liu (2006)** Optics Communications 267, 137–144 · doi:10.1016/j.optcom.2006.05.069 — EMD ตัด IMF ที่เป็น noise · ผลเชิงคุณภาพ
5. **Tian et al. (2014)** Optics Communications 325, 54–59 · doi:10.1016/j.optcom.2014.03.083 — เลือกจำนวน IMF อัตโนมัติ
   (เกณฑ์ TR/LFF ตามสภาพอากาศ) · ล้มเหลวเชิงตัวเลข 3.9 % (ฟ้าใส) / 8.5 % (มีเมฆ) · ต้อง tune ใหม่ต่อเครื่อง
6. **Chang et al. (2018)** Optics Communications 407, 290–295 · doi:10.1016/j.optcom.2017.09.063 — EMD แยกด้วย correlation +
   soft threshold + roughness penalty · SNR +22 dB, ระยะ +11 km (ไม่มี ground truth)
7. **Li et al. (2019)** Remote Sensing 11(2), 126 · doi:10.3390/rs11020126 [FT] — VMD + whale optimization · ระยะ 6 → 10 km
   (532 nm, 30 m) · พารามิเตอร์เยอะ, ไม่มี ground truth
8. **Wang et al. (2022)** Sensors 22(16), 5978 · doi:10.3390/s22165978 [FT] — **เทียบทั้งตระกูล**ด้วย Poisson noise จำลอง:
   WT เหลือ noise ไกล, EMD ทำรายละเอียด aerosol/เมฆหาย, VMD มีปัญหาปลาย · WT-VMD ได้ SNR +24 ถึง +139 %
   (จำลองเท่านั้น)
- อื่น ๆ (อ่านแค่ abstract): Cheng et al. 2021 Measurement 168, 108405; Ma et al. 2021 JQSRT 272, 107766;
  Sarvani et al. 2015 J. Optics 44(2), 164–171
- **สรุป:** ตระกูลนี้สมมติ Gaussian, ต้อง tune/optimizer เยอะ, มี mode aliasing/ปลายเพี้ยน → ไม่แนะนำเป็นวิธีหลัก

### 2.3 Kalman / EnKF / particle filter
9. **Rocadenbosch et al. (1999)** Applied Optics 38(15), 3175–3189 · doi:10.1364/AO.38.003175 (ต้นเรื่อง: 1998, AO 37(30), 7019) —
   EKF หา backscatter + lidar ratio ตามเวลา–ระยะ · ขึ้นกับ a priori และแบบจำลอง
10. **Mao, Gong & Li (2013)** Optics Express 21(7), 8286–8297 · doi:10.1364/OE.21.008286 — EnKF + Fernald ได้สัญญาณ denoise
    เป็นผลพลอยได้ · ต่อยอด: **Li et al. (2015)** OE 23(20), 26509 · doi:10.1364/OE.23.026509 พบว่า EnKF มี bias
    ช่วงใกล้ 5.72 % → particle filter เหลือ 2.15 %; **Mao et al. (2019)** Opt. Commun. 433, 137 (dual EnKF)
    · **เสียบเข้าขั้น Fernald ของเราได้ตรง ๆ** แต่ต้องระวัง bias ช่วงใกล้
11. **Lange et al. (2014)** IEEE TGRS 52(8), 4717–4728 · doi:10.1109/TGRS.2013.2284110 — EKF ติดตามยอดชั้น
    (แบบจำลอง erf) ในสภาพ SNR ต่ำ · เกี่ยวกับขั้น ALT แต่ต้องการข้อมูลถี่ในเวลา

### 2.4 Poisson / penalized likelihood (TV)
12. **Marais et al. (2016)** Applied Optics 55(29), 8316–8334 · doi:10.1364/AO.55.008316 [FT arXiv:1603.02075] —
    Poisson likelihood + total variation (SPIRAL) บนภาพ 2D, λ เลือกด้วย cross-validation จาก Poisson thinning ·
    MSE ต่ำกว่า block averaging ที่ความละเอียดสูงกว่า · ปัญหา staircase, คำนวณหนัก, **ไม่ได้รวม dead time**
13. **Hayman, Stillwell & Spuler (2020)** Optics Letters 45(18), 5213–5216 · doi:10.1364/OL.396498 [FT] —
    แบ่ง counts เป็น 2 ชุดอิสระ, smooth ชุดหนึ่ง, ให้คะแนนกับอีกชุดด้วย Poisson NLL → **เลือกความกว้างของ
    smoothing อย่างเป็นกลาง** · โค้ด: github.com/NCAR/PoissonLinearProcessing (GPL-3.0) ·
    ข้อควรระวัง: thinning ต้องใช้ counts ที่เป็น Poisson จริง ซึ่งที่ N·τ ≈ 0.7 ไม่ใช่ → ใช้ sub-accumulation แทน
14. **Marais & Hayman (2022)** AMT 15, 5159–5180 · doi:10.5194/amt-15-5159-2022 — PTV + forward model บน
    micropulse DIAL · ระยะสูงสุด 6 → 8 km (เทียบ radiosonde 130 ลูก)
15. **Hayman et al. (2024)** Scientific Reports 14, 10325 · doi:10.1038/s41598-024-60464-1 [FT] — PTV 2D แบบ anisotropic ·
    โค้ด github.com/NCAR/Signal-Estimation-Sparse-Data · ต่อยอด **Hayman et al. (2026)** AMT 19(2), 405–420 ·
    doi:10.5194/amt-19-405-2026 รวมข้อมูล 2 แบบด้วย forward model · **โค้ดที่ใช้ได้จริงที่สุด:
    github.com/NCAR/SpiralTorch** (PyTorch: SPIRAL-TAP, SpaRSA, FISTA สำหรับ TV)
16. **Kirchhoff et al. (2025)** Applied Optics 64(16), 4568–4581 · doi:10.1364/AO.543305 [FT arXiv:2506.09253] —
    noise model ที่รวม dead time ทำ maximum likelihood ใกล้จุดอิ่มตัวได้ · **paper ระบุเองว่าไม่ใช้กับ PMT**
    (ต้องใช้ SPAD แบบ time-tagged) → ใช้ตรง ๆ ไม่ได้ แต่ยืนยันว่า counts ที่ N·τ สูงต้องใช้ likelihood ที่ไม่ใช่ Poisson
- อ้างอิงเสริม: **Liu et al. (2006)** Applied Optics 45(18), 4437–4447 · doi:10.1364/AO.45.004437 — ประมาณ random error
  จาก shot noise ทั้ง photon และ analog (noise scale factor) · ใช้กับ SNR gate ได้

### 2.5 Smoothing ที่ปรับตามระยะ / วิธี 2D แบบภาพ
17. **Iarlori et al. (2015)** AMT 8, 5157–5176 · doi:10.5194/amt-8-5157-2015 [FT] — มอง smoothing เป็น digital filter,
    คำนวณ effective resolution ของ Savitzky–Golay / sliding average / Gaussian · แนะนำ filter ที่เปลี่ยนตามระยะ ·
    ระวัง side lobe ของ SG · **ใช้วัดว่า FFT low-pass + HWCT ของเราทำให้ความละเอียดเหลือเท่าไร**
18. **Leblanc et al. (2016)** AMT 9(8), 4029–4049 · doi:10.5194/amt-9-4029-2016 — นิยามมาตรฐานของ vertical resolution
    (NDACC) พร้อมวิธีรวมผลของ smoothing หลายขั้น
19. **Mattis et al. (2016)** AMT 9(7), 3009–3029 · doi:10.5194/amt-9-3009-2016 [FT] — **smoothing อัตโนมัติของ
    EARLINET (ELDA):** เริ่มจาก smoothing มากสุด แล้วหดหน้าต่างทีละ bin ตราบที่ relative uncertainty ยังต่ำกว่า
    เกณฑ์ (ตัวอย่าง 10 % ใต้ 2 km, 20 % เหนือ 2 km) · หน้าต่างข้างเคียงต่างกันไม่เกิน 3 bin เพื่อไม่ให้เกิด gradient ปลอม ·
    **คุ้มค่าที่สุดเมื่อเทียบกับความเสี่ยง ทำด้วย numpy ได้เลย**
20. **Vaughan et al. (2009)** JTECH 26(10), 2034–2050 · doi:10.1175/2009JTECHA1228.1 — CALIPSO: หาชั้นแบบหลายความละเอียด
    (ชั้นแรงหาที่ละเอียด ชั้นอ่อนหาหลังเฉลี่ยหยาบขึ้น) · แนวคิดนี้ใช้กับ ALT/หาเมฆได้
21. **Zheng et al. (2020)** Applied Optics 59(9), 2820–2828 · doi:10.1364/AO.385469 — BM3D บนภาพ lidar (จำลอง) ·
    ยังไม่เหมาะจนกว่าข้อมูลจะถี่ในเวลา
22. **van Zadelhoff et al. (2023)** AMT 16, 3631–3651 · doi:10.5194/amt-16-3631-2023 — EarthCARE ATLID: ทำ feature mask
    ก่อน แล้ว smooth ตาม mask ไม่ให้ smooth ข้ามยอดชั้น/ฐานเมฆ · แนวคิด "mask-guided smoothing" ใช้แบบ 1D ได้

### 2.6 Deep learning
23. **Selmer et al. (2024)** Remote Sensing 16(15), 2735 · doi:10.3390/rs16152735 [FT] — Dense-Dense U-Net ฝึกด้วย
    ข้อมูลกลางคืนของ CATS + Poisson noise จำลอง · SNR ×2.5, false positive ลด 60 % · ยังพลาดชั้นจาง ~39 % ·
    ฝึก 3–4 วันบน 4 GPU · ไม่เปิดโค้ด
24. **Gomes et al. (2025)** Remote Sensing 17(24), 4060 · doi:10.3390/rs17244060 [FT] — U-Net บน ICESat-2 532 nm
    photon counting · สร้างข้อมูลกลางวันจำลองด้วย Poisson(λ = s + b) โดย b จากสถิติ background จริง ·
    PSNR ดีขึ้นมากกว่า 3 เท่า · **ใกล้กรณีเราที่สุด** ถ้าเพิ่ม dead time ในตัวจำลอง
25. **Hu et al. (2021)** Atmosphere 12(11), 1403 · doi:10.3390/atmos12111403 [FT] — convolutional autoencoder บน Mie lidar
    ภาคพื้น 532 nm · ทดสอบด้วย Gaussian noise เท่านั้น
- อื่น ๆ: **Lu et al. (2025)** Applied Optics 64(28), 8488–8497 · doi:10.1364/AO.566140 — UNNP-TV ไม่ต้องใช้ข้อมูลฝึก (ใหม่ ยังไม่มีคนทำซ้ำ)
- ที่ตรวจแล้วแต่ไม่ได้ลงรายละเอียด: Fang, Huang & Wu 2005 AO 44(6), 1077; Gerrard et al. 2001 AO 40(9), 1488
  (สถิติที่ไม่ใช่ Poisson); Mei et al. 2022 OE 30(10), 16297 (CNN + wavelet covariance หา PBL);
  Hayman et al. 2024 OE 32(8), 14442; Jiao et al. 2015 Sensors 15(10), 26085 (FFT low-pass แบบ parabolic ใกล้วิธีเรา)

---

## 3. การประมาณ background, dead time และวิธีของเครือข่ายจริง (ผลการค้นสายที่ 2)

เรื่องที่ติดป้าย [FT] อ่านฉบับเต็มแล้ว (บางเรื่องเป็นฉบับ preprint/author manuscript จาก NASA NTRS)
ตัวเลขที่ติดป้าย [คำนวณ] คำนวณเองสำหรับ TR40 ไม่ได้มาจาก paper

### 3.1 การประมาณและลบ background
1. **Kovalev (2004)** Applied Optics 43(15), 3191–3198 · doi:10.1364/AO.43.003191 — offset ที่ค้างหลังลบ background
   ผิด ร่วมกับจุดอ้างอิงไกล เป็นกรณีที่แย่ที่สุดของ inversion (ตรงกับความเสี่ยงของ Step 5 กลางวัน)
2. **Kovalev et al. (2009)** Applied Optics 48(13), 2559–2565 · doi:10.1364/AO.48.002559 [FT] —
   - pretrigger มี ringing จากการยิงเลเซอร์ ส่วนค่าเฉลี่ยช่วงไกลมี molecular ค้าง bias สูง → ไม่มีวิธีไหนสมบูรณ์
   - วิธีใหม่: Y(h) = P·h²/(β_m·T_m²) = A + B·x, x = h²/(β_m·T_m²) ในช่วงไกลที่ไม่มี aerosol → offset = ความชัน B
   - offset ค้าง **0.08 %** ทำให้ extinction แบบ far-end Klett ผิด **≥ 50 %**
   - สองวิธี bias คนละทาง → ใช้คู่กันเป็นขอบบน–ล่าง แล้วเฉลี่ย · ใช้ได้เมื่อ offset ไม่เปลี่ยนตามเวลา
   - **ตรงกับตัวเลือก `rayleigh_fit` ของเรา → ควรรันคู่กับ pretrigger/far-range แล้วใช้ส่วนต่างเป็น systematic error**
3. **Kovalev & Eichinger (2004)** Elastic Lidar, Wiley · doi:10.1002/0471643173 — อ้างเป็นตำราทั่วไป (ยังไม่ได้อ่านเนื้อหาบท)
4. **D'Amico et al. (2016)** AMT 9, 491–507 · doi:10.5194/amt-9-491-2016 [FT] — **EARLINET SCC ขั้น pre-processing**
   - background = ค่าคงที่จากช่วงไกลหรือ pretrigger + ส่วนที่ขึ้นกับระยะ (ลบด้วย dark run ปิดหน้ากล้อง)
   - ลำดับ: dead time → background → trigger delay → รวมเวลา → glue → smoothing → overlap → R²
   - dead time: non-paralyzable ใช้ได้เมื่อ c_m < 1/τ, paralyzable เมื่อ c_m ≤ 1/(eτ); bin ที่เกินให้ทิ้ง ·
     ทั้งสองแบบ "มักล้มเหลวที่ count rate สูง" → ช่วงที่ใช้ควรต่ำกว่า **10–30 MHz** (N·τ ≈ 0.05–0.14 ที่ τ 4.8 ns [คำนวณ])
   - glue: ≥ 15 bin, r ≥ 0.9, ทดสอบ slope/curvature/stability · **กลางวันไม่มี bin ใดต่ำกว่า 10–30 MHz → SCC จะไม่ยอม glue**
5. **Freudenthaler et al. (2018)** AMT Discuss. · doi:10.5194/amt-2017-395 [FT, ไม่ได้ตีพิมพ์จริง] — QA ของ EARLINET:
   zero-bin/trigger delay, Rayleigh fit (จับ background ผิดและ "hyper-counting"), dark run (ปิดหน้ากล้อง ยิงเลเซอร์)
   ลบ dark เฉพาะเมื่อนิ่ง และต้องตรวจซ้ำบ่อย
6. **Iikura et al. (1987)** Applied Optics 26(24), 5299–5306 · doi:10.1364/AO.26.005299 — signal-induced noise ของ PMT
   หางยาวราว 200 µs (ครอบระยะ ~30 km) · pretrigger มองไม่เห็น → pretrigger ที่แม่นทางสถิติก็ยังต่ำเกินได้ แล้ว R² ขยายเป็น ramp
7. **Zhao (1999)** Applied Optics 38(21), 4639–4648 · doi:10.1364/AO.38.004639 — bias ที่ปลายสัญญาณจากการเรืองแสงของผนัง PMT ·
   แก้ด้วยการ fit ค่าคงที่ + exponential ที่ปลาย
8. **Licel TR40-16bit-3U Manual** [FT] licel.com/manuals/TR40-16bit3U_Manual.pdf — pretrigger = 1/16 ของ trace (1024 bin = 25.6 µs) ·
   analog 0…−500 mV, DC–20 MHz ที่ 40 MS/s → **bin analog 3.75 m ที่อยู่ติดกัน correlate กัน** (เฉลี่ยแล้ว noise ลดช้ากว่า N^-½) ·
   squared memory เก็บเฉพาะ 4000 bin แรก · photon สูงสุด 800 MHz, "16-bit summation memory"

### 3.2 photon counting ที่ background สูง และการต่อ analog–photon
9. **Donovan, Whiteway & Carswell (1993)** Applied Optics 32(33), 6742–6753 · doi:10.1364/AO.32.006742 — แบบจำลองการนับที่รวม
   pulse-height distribution + ระดับ discriminator ทั้งนับขาดและนับเกิน · ขยาย dynamic range ได้ 10 เท่า ·
   ที่ N·τ ≈ 0.7 แบบจำลอง τ เดียวอยู่นอกช่วงใช้งาน
10. **Engelmann et al. (2016)** AMT 9, 1767–1784 · doi:10.5194/amt-9-1767-2016 [FT] — PollyXT วัด dead time รายหลอด PMT ด้วย
    LED ramp แล้ว fit polynomial อันดับ 5 · ผลของ dead time เริ่มสำคัญเหนือ 10 Mcps, คลุมเครือเหนือ 100 Mcps ·
    τ = 3.2 ± 0.6 ns (paralyzable) กับ 3.4 ± 0.5 ns (non-paralyzable) → **แค่เลือกแบบจำลองต่างกัน τ ก็ขยับ ~6 %**
11. **Newsom et al. (2009)** Applied Optics 48(20), 3903–3914 · doi:10.1364/AO.48.003903 — ใช้ค่าสัมประสิทธิ์ glue เฉลี่ยจากกลางคืน
    ทั้งวัน ลด dry bias กลางวันจาก 3 % เหลือไม่เกิน 1 % · **สนับสนุนหลัก "glue gain เป็นค่าคงที่ของเครื่อง + ใช้ gain กลางคืน" ของเรา**
    (τ ของเขา 4.7–5.7 ns ใกล้ของเรา — อ่านผ่านสรุปหน้าเว็บ)
12. **Walker, Venable & Whiteman (2014)** Applied Optics 53(36), 8535–8543 · doi:10.1364/AO.53.008535 — หา glue coefficient ในห้องแล็บ
    ด้วยการสแกนหลอด halogen ("virtual photon counting") ตรงกับค่าจากบรรยากาศ 1.2–2.5 % · **วิธีตั้ง glue ∥/⊥ ต่อ HV โดยไม่ขึ้นกับอากาศ**
13. **Zhang et al. (2014)** Applied Optics 53(31), 7312–7320 · doi:10.1364/AO.53.007312 — slope ของ glue ขึ้นกับ gain ของ PMT เท่านั้น
    (เมื่อ PMT เชิงเส้นและ discriminator คงที่) → อธิบายว่าทำไม gain ต่างกันระหว่าง HV 750 กับ 680 V
14. **Veberič (2012)** Applied Optics 51(2), 139–147 · doi:10.1364/AO.51.000139 — maximum likelihood ประมาณจำนวน photon ต่อ bin
    จากทั้งสองช่องพร้อมกัน ไม่ต้องมีช่วง glue · เหมาะกับช่วงเช้า–เย็น
15. **Kirchhoff et al. (2025)** (ดู 2.4 ข้อ 16) — สำหรับ SPAD เท่านั้น

### 3.3 วิธีของเครือข่ายจริง
16. **Campbell et al. (2002)** JTECH 19(4), 431–442 · doi:10.1175/1520-0426(2002)019<0431:FTESCA>2.0.CO;2 [FT preprint] — MPL ของ ARM:
    NRB = {[n·D(n)] − n_ap − n_b}·r²/(O·E) · afterpulse วัดแบบปิดฝาทุกเดือน · background เฉลี่ย 45–55 km ·
    FOV ~100 µrad · ที่เขตร้อนปิด shutter ~1 ชม. ช่วงเที่ยงกันหัววัดเสีย · afterpulse ขึ้นกับ background →
    A(R) ที่วัดกลางคืนอาจใช้กลางวันไม่ได้ · **FOV 3.9 mrad ของเรารับฟ้ามากกว่า MPL ~1500 เท่า [คำนวณ] = ต้นเหตุหลัก**
17. **Welton & Campbell (2002)** JTECH 19(12), 2089–2094 · doi:10.1175/1520-0426(2002)019<2089:MLSUA>2.0.CO;2 [FT preprint] —
    propagate error ของ counts, background, afterpulse, energy, overlap · กลางวัน error ของ NRB ฟ้าใสถึง ~100 % ที่ ~6 km
    (ความละเอียด 1 นาที) · แนวทาง: เฉลี่ยหลายนาที
18. **Lewis et al. (2016)** JTECH 33(10), 2113–2134 · doi:10.1175/JTECH-D-15-0190.1 [FT] — MPLNET V3: "noise altitude" = ความสูงที่
    δNRB เกินครึ่งหนึ่งของ NRB (≈ SNR 2) · หาชั้นแบบหลายความละเอียด 1/5/20 นาที แล้วรายงานที่ความละเอียดละเอียดสุดที่เจอ
19. **MPLNET NRB product page** mplnet.gsfc.nasa.gov/product-info/product_nrb.html — เก็บ background rate เป็นผลิตภัณฑ์ด้วย
20. **CALIOP ATBD PC-SCI-201** (NASA NTRS 20250006623) [FT] — ลบ DC background จาก 97–112 km, ใส่ offset คงที่กันตัด noise ลบ ·
    noise scale factor จาก RMS ของ background · คาลิเบรต 532 nm เฉพาะกลางคืนแล้วใช้ต่อกลางวัน ·
    ตรวจ gain ของช่อง polarization ด้วยอัตราส่วน background จากเมฆน้ำแข็ง (แสงไม่โพลาไรซ์)
21. **Vaughan et al. (2005 ATBD; 2009 JTECH 26(10), 2034)** doi:10.1175/2009JTECHA1228.1 — threshold = background term + signal term ·
    ชั้นจางต้องเฉลี่ยนานขึ้น ไม่ใช่ลด threshold · เฉลี่ย 5/20/80 km
22. **Mattis et al. (2016)** (ดู 2.5 ข้อ 19) + **D'Amico et al. (2015)** AMT 8, 4891–4916 · doi:10.5194/amt-8-4891-2015 [FT] —
    effective resolution จำกัดที่ 500 m ใต้ 2 km และ 2 km เหนือขึ้นไป · เฉลี่ยเวลา 30 นาที–2 ชม.
23. **CATS ATBD (2015)** + **Yorks et al. (2016)** GRL 43(9), 4632 · doi:10.1002/2016GL068006 — background จาก 2 km ใต้พื้น
    หลังตัดสัญญาณที่พับมาจาก 28–30 km · ตัวคูณ dead time < 1.10 ใน 99 % ของ bin
24. **Palm et al. (2021)** Earth and Space Science 8(8), e2020EA001470 · doi:10.1029/2020EA001470 [FT] — ICESat-2: วิธีลบ background
    เปลี่ยนตามมุมดวงอาทิตย์ · ตรวจด้วยความชันของ molecular ในฟ้าใส (ชันเกิน/น้อยเกิน = ลบ background น้อย/มากเกิน)

### 3.4 SNR จากข้อมูล และเทคนิคเฉพาะกลางวัน
25. **Liu et al. (2006)** (ดู 2.4) [FT] — ΔV = [NSF²·V̄_s + ΔV_b²]^½ · analog หา NSF จาก background แดดได้ ·
    **bin ที่ correlate กันทำให้เฉลี่ยแล้ว noise ลดน้อยกว่า N^-½ อย่างน้อย 1.5 เท่า**
26. **Hassebo et al. (2006)** Applied Optics 45(22), 5521–5531 · doi:10.1364/AO.45.005521 — แสงฟ้าโพลาไรซ์บางส่วน →
    ∥ กับ ⊥ เห็น background ไม่เท่ากันและเปลี่ยนตามตำแหน่งดวงอาทิตย์ → ต้องประมาณ background/dead time แยกช่อง
27. **Chiu et al. (2007)** IEEE GRSL 4(3), 456–460 — background ของ MPL = radiance ฟ้าที่ zenith ใช้หา optical depth ของเมฆหนา
    (คลาด 10–15 % เทียบ AERONET) · pretrigger ของเราเป็น time series ของ radiance ฟ้าได้ฟรี
28. **Jayaweera et al. (2025)** AMT 18, 1461–1469 · doi:10.5194/amt-18-1461-2025 — ใช้อัตราส่วน background ระหว่างช่องติดตาม
    การเปลี่ยนแปลงคาลิเบรต · ใช้กับ gain ∥/⊥ ได้เฉพาะใต้เมฆหนาที่แสงไม่โพลาไรซ์
29. **Sica & Haefele (2015)** Applied Optics 54(8), 1872 · doi:10.1364/AO.54.001872 — optimal estimation หา dead time และ background
    เป็นพารามิเตอร์จากข้อมูลพร้อม uncertainty (ยืนยันผ่าน Jalali et al. 2018 AMT 11, 6043)

### 3.5 กติกาที่เครือข่ายจริงใช้ตรงกัน (นำมาใช้ได้)
1. แก้ dead time ก่อนทุกอย่าง บน counts ดิบ (เราทำอยู่แล้ว)
2. ใช้ photon เฉพาะที่ตัวแก้ dead time ยังเล็ก: SCC 10–30 MHz, PollyXT ≤ 60 Mcps, CATS ตัวคูณ < 1.10 · ทิ้ง bin ที่เกินขีดจำกัดแบบจำลอง
3. วัดความไม่เชิงเส้นของการนับจริงด้วยหลอดไฟ/LED ramp แทนการ extrapolate ด้วย τ เดียว
4. background คงที่ = ค่าเฉลี่ยในช่วงที่ไม่มีสัญญาณและไม่มีการบิดเบือน แล้ว propagate error · ตัดสิ่งที่รั่วเข้ามาก่อน (afterpulse, สัญญาณพับ)
5. ลบ baseline ที่ขึ้นกับระยะด้วย dark run เฉพาะเมื่อนิ่ง และตรวจซ้ำบ่อย
6. ตรวจ background ด้วย Rayleigh fit / ความชันของ molecular · ใช้ค่าเฉลี่ยไกล + วิธีความชันของ Kovalev เป็นขอบบน–ล่าง
7. glue coefficient เป็นค่าคงที่ของเครื่อง หาจากกลางคืนหรือหลอดไฟ ห้าม fit ใหม่กลางวัน
8. ประมาณ error จากข้อมูล (Poisson สำหรับ photon, NSF/sum of squares สำหรับ analog) รวม background error และแก้ผลของ bin ที่ correlate
9. กำหนดเพดาน SNR ต่อโปรไฟล์ (MPLNET: SNR 2) และทำ normalize/หาชั้น/คาลิเบรตเฉพาะใต้เพดานนั้น
10. เฉลี่ยหลายความละเอียดแทนการลด threshold · retrieval ใช้ smoothing ที่ตั้งเป้า error พร้อมเพดาน (500 m / 2 km, หน้าต่างต่างกันไม่เกิน 3 bin)
11. คาลิเบรตกลางคืนแล้วใช้ต่อกลางวัน · แยกค่าคงที่กลางวัน/กลางคืน/ช่วงเปลี่ยน
12. เก็บ background ต่อช่องต่อโปรไฟล์เป็นผลิตภัณฑ์ (จำแนกกลางวัน/เมฆ, radiance ฟ้า, ตรวจ gain ∥/⊥)

### 3.6 ความเสี่ยงใน pipeline ของเราที่เอกสารชี้
1. **dead time ตอนเที่ยงเกินที่เครือข่ายจริงยอมรับ 3–8 เท่า** — สัญญาณเหนือ background ถูกวัดได้เป็น s·(1 − N_b·τ)² [คำนวณ]

   | N_b·τ | สัญญาณที่เหลือ | ตัวคูณที่ต้องแก้ | gain ผิดเมื่อ τ ผิด 5 % |
   |---|---|---|---|
   | 0.1 | 81 % | 1.2 | 1 % |
   | 0.3 | 49 % | 2.0 | 4 % |
   | 0.5 | 25 % | 4 | 10 % |
   | 0.7 | 9 % | 11 | 23 % |

   ความผิดนี้แปรตามดวงอาทิตย์และต่างกันระหว่าง ∥ กับ ⊥ → NRB/β/δ กลางวันมี bias ตามเวลาแม้ลบ background ได้สมบูรณ์ ·
   ข้อเสนอ: ติดธง N_b·τ > 0.3 = ความเชื่อมั่นต่ำ, > 0.5 = ใช้ได้เชิงคุณภาพเท่านั้น · ตรวจด้วย light ramp ถึง ~300 MHz หรือ
   เทียบ MPL แยกตามระดับ background
   - _หมายเหตุ:_ ตัวเลข "100–330 MHz" ในคำถามที่ส่งไปค้นปนกันระหว่างค่าดิบกับค่าที่แก้แล้ว ค่าดิบที่วัดได้คือ 75–144 MHz
     (N·τ ≤ 0.70, 15 ก.ย.) ส่วน ~200–330 MHz ใน QC_calibration เป็นค่าหลังแก้ dead time
2. **pretrigger มองไม่เห็นสิ่งที่เกิดหลังยิง** (หาง signal-induced ของ PMT, ringing, afterpulse ที่ขึ้นกับ background) · error ทางสถิติของ
   pretrigger เล็กมาก (~2×10⁻⁴) → systematic ครอบงำ · ทุกไฟล์ควรเทียบ pretrigger / ค่าเฉลี่ยปลาย / วิธีความชัน แล้วเก็บส่วนต่าง
3. **Rayleigh-fit background ตอนเที่ยงใช้ไม่ได้** เมื่อ SNR ≥ 3 ถึงแค่ 1–3 km ช่วง fit อยู่ใน BL หรือ noise (ตรงกับที่เราเคยเจอ r² ≈ 0)
4. **afterpulse A(R) ที่วัดกลางคืน/ปิดฝาอาจใช้ตอนเที่ยงไม่ได้** (ผ่าน dead time คนละสภาวะ)
5. **ลำดับ glue:** SCC ลบ background ก่อน glue และต้องมีช่วง photon < 10–30 MHz ซึ่งกลางวันไม่มี · ของเราใช้ gain กลางคืนอยู่แล้ว
   ต้องแน่ใจว่าทางกลางวันไม่ fit ใหม่ และ regression ใช้สัญญาณที่ลบ background แล้วหรือมี intercept
6. **SNR gate ประเมินระยะที่เชื่อถือได้สูงเกินจริง** ถ้าตัวหารไม่รวม δB (ทั้งสถิติและ systematic), การขยายของ dead time และ bin analog ที่ correlate
7. **PMT เกินกระแสแม้ในโหมดนับ photon** gain ตก → pulse-height เลื่อนเทียบ discriminator (ยังไม่ได้ยืนยันกับ R9880U) · MPL ใช้ shutter ช่วงเที่ยง
8. **แก้ dead time หลังเฉลี่ย 10 นาที มี bias** ถ้า rate เปลี่ยนในไฟล์ (เมฆ แดด) และ bias โตตาม N·τ [คำนวณ]
9. **โหมด 30 m อาจล้น:** ถ้าหน่วยความจำรวม photon เป็น 16-bit จริง ไฟล์ 30 m (bin 200 ns) ที่ 6000 shots จะล้นเมื่ออัตราเฉลี่ยเกิน ~55 MHz
   ซึ่ง background กลางวันเกินแน่ (bin 3.75 m ล้นที่ ~437 MHz) [คำนวณ จากคู่มือ] → **ต้องตรวจกับไฟล์ 30 m กลางวันจริง**
   (สังเกต: วันที่ 9 ก.ย. โหมด 30 m กลางวันเต็มที่ "ว่าง" มาตลอด)
10. **Mini-MPL กลางวันก็มีเพดาน** (ARM MPL error ~100 % ที่ 6 km ความละเอียด 1 นาที; MPLNET noise altitude ~8–9 km) → เทียบเฉพาะใต้เพดานของทั้งสองเครื่อง

---

## 4. ข้อเสนอสำหรับ TR40 (เรียงตามลำดับ)

0. **ก่อน denoise ต้องแก้ systematic ก่อน** (จากหัวข้อ 3) — smoothing ไม่แก้ bias
   - ติดธงความเชื่อมั่นตาม N_b·τ ต่อช่องต่อโปรไฟล์ (> 0.3 ต่ำ, > 0.5 เชิงคุณภาพ)
   - เทียบ background 3 วิธีต่อไฟล์ (pretrigger / ค่าเฉลี่ยปลาย 25–30 km ของไฟล์ 9024 bin / ความชันของ Kovalev 2009)
     แล้วเก็บส่วนต่างเป็น systematic error ใน SNR
   - วัด dark run (ปิดหน้ากล้อง ยิงเลเซอร์) ต่อ HV → A(R) และ baseline — ใช้ตรวจเรื่องส่วนเกินช่วงใกล้ 240–450 m ได้ด้วย
   - ตรวจการล้นของโหมด 30 m กลางวัน
1. **Smoothing ตามระยะที่ขับด้วย SNR + รายงาน effective resolution** แทน FFT low-pass แบบคงที่ก่อน HWCT
   (Mattis 2016 + Iarlori 2015 + Leblanc 2016)
   - ทำบน counts ที่ลบ background และแก้ dead time แล้ว **ก่อน** คูณ R² ใช้ σ ที่ pipeline propagate อยู่แล้ว
   - เป็น linear filter จึง propagate error ได้ตรง ไม่ต้องฝึก เก็บความละเอียดช่วงใกล้ไว้ได้
   - ตั้ง dilation ของ HWCT ให้ไม่น้อยกว่า effective resolution
   - ถ้าจะเลือกความกว้างอย่างเป็นกลางแบบ Hayman 2020 ให้ Licel เขียน 2 sub-accumulation ต่อไฟล์ (เช่น 2 × 3000 shots)
2. **TV แบบ penalized likelihood (PTV) ที่ใช้ noise model รวม dead time** (Marais 2016; Marais & Hayman 2022; Hayman 2024/2026)
   - ทำ 1D ตามระยะทีละโปรไฟล์ก่อน · รักษาขอบคม (ยอด BL, ฐานเมฆ) ดีสำหรับ ALT · มีโค้ด NCAR/SpiralTorch
   - ระวัง staircase, การเลือก λ, และห้ามใช้ Poisson likelihood ล้วนกับ counts ที่ dead time บิด
     ที่ระดับ counts ของเรา Gaussian likelihood + σ ที่ propagate แล้วพอ (ความเห็นเรา)
3. **U-Net ฝึกด้วยกลางคืนของเราเอง + background กลางวันจำลอง** แล้ว validate กับ Mini-MPL (Gomes 2025, Selmer 2024)
   - ข้อมูลกลางคืนเรามีเยอะ · ต้องใส่ dead time ในตัวจำลอง · ไม่มีโค้ด/weights สาธารณะ · ต้องตรวจ hallucination กับ MPL
- **ไม่แนะนำเป็นวิธีหลัก:** EMD/EEMD/VMD · EnKF + Fernald (มี bias ช่วงใกล้; particle filter แก้ได้แต่แพงกว่า) ·
  wavelet ให้เก็บไว้เป็นตัวเทียบ (สูตร Yorks 2021)

### แผนทดสอบ (ความเห็นเรา)
- เอาโปรไฟล์กลางคืน (ถือเป็น "ค่าจริง") ใส่ background กลางวันจำลอง + dead time ตามค่าที่วัดได้ในหัวข้อ 1
- วัด bias, RMSE, ระยะที่ SNR ≥ 3 และความคลาดของ ALT ของแต่ละวิธี
- ยืนยันกับวันจริงที่มี MPL (เช่น 15 ก.ย., เช้า 23 ก.ย. ที่ 750/750) ด้วย Step 7 Validation

---

## 5. สิ่งที่ยังไม่เจอหรือยืนยันไม่ได้
- ไม่เจอ paper ที่ใช้ diffusion model, non-local means, Anscombe + denoiser, CEEMDAN หรือ Noise2Noise
  กับ elastic lidar บรรยากาศโดยตรง
- ข้อที่ว่า counts ของ PMT ที่มี dead time เป็น sub-Poisson เป็นการอนุมาน (Kirchhoff 2025 ครอบคลุมแค่ SPAD)
- เรื่องที่อ่านแค่ abstract (หัวข้อ 2): 1, 2, 4, 5, 6, 9, 10 (และต่อยอด), 11, 18, 20, 21, 22 และ Lu 2025
- หัวข้อ 3: เนื้อหาบทของ Kovalev & Eichinger (2004) ยังไม่ได้อ่าน · อ่านแค่ abstract: Donovan 1993 (ขีดจำกัดของแบบจำลอง),
  Zhang 2014, Veberič 2012, Walker 2014, Zhao 1999, Iikura 1987, Kovalev 2004, Hassebo 2006 · ค่า τ ของ Newsom 2009
  มาจากสรุปหน้าเว็บ · Campbell 2002 / Welton & Campbell 2002 / Liu 2006 อ่านจาก preprint (ฉบับตีพิมพ์เข้าไม่ได้)
- ยังไม่พบว่า Mini-MPL (SigmaMPL) และ MPLNET ใช้ bin ไหนหา background
- ยังไม่ได้ยืนยันกับเอกสาร: สูตร variance ของ counts ที่มี dead time, พฤติกรรม R9880U เมื่อเกินกระแส, bias จากการแก้ dead time หลังเฉลี่ย
  และขนาดหน่วยความจำรวม photon ของ Licel ในโหมด 30 m (ต้องตรวจกับข้อมูลจริง)
