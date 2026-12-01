# Protokol Pengujian Pengguna (6–8 Partisipan Mahasiswa / Asisten Lab)

## A. Persiapan Singkat (~2 Menit)
1. Peneliti menjelaskan tujuan sistem (mendeteksi cacat produk tanpa contoh cacat saat training) dan meminta partisipan menandatangani [informed_consent.md](informed_consent.md).
2. Jalankan aplikasi lokal: `streamlit run app/app.py`.
3. Jelaskan bahwa di UI tersedia 3 kategori (**Bottle**, **Tile**, **Screw**), 4 model (**PatchCore**, **PaDiM**, **CAE**, **OC-SVM**), tombol konveyor simulasi, dan slider ambang batas ($\tau$).

---

## B. 3 Skenario Tugas Inspeksi (Catat 1 = Selesai Mandiri, 0 = Gagal / Salah)

| Tugas | Instruksi ke Partisipan | Kriteria Keberhasilan (`PASS`) |
| :--- | :--- | :--- |
| **Task 1: Inspeksi Simulasi Konveyor** | Pilih kategori **Bottle** dan model **PatchCore (Proposed)**. Klik **Ambil Sampel CACAT**, baca skor anomali, status **REJECT**, dan tunjukkan area cacat di peta panas (*heatmap*). | Partisipan berhasil membaca skor > $\tau$, menyebut status REJECT, dan menunjuk titik merah pada heatmap. |
| **Task 2: Kalibrasi Ambang Batas ($\tau$) & Komparasi** | Pindah ke kategori **Screw**, bandingkan hasil sampel cacat antara **PaDiM** dan **PatchCore**, lalu geser slider **tau** untuk melihat pengaruhnya terhadap status PASS/REJECT dan kontur merah. | Partisipan mampu menggeser slider $\tau$ dengan benar dan menjelaskan bahwa **PatchCore** lebih akurat melokalisasi cacat pada baut dibanding PaDiM. |
| **Task 3: Unggah Manual & Baseline Global** | Pilih mode **Upload Citra Manual**, unggah satu gambar dari `data/test_samples_tile/crack/`, cek hasil **PatchCore**, lalu ganti ke **One-Class SVM** untuk melihat perbedaan outputnya. | Partisipan berhasil mengunggah file, membaca hasil PASS/REJECT, dan memahami bahwa OC-SVM tidak menampilkan peta panas piksel. |

---

## C. Kuesioner System Usability Scale (SUS — Brooke, 1996)
Minta partisipan menilai tiap pernyataan dari **1 (Sangat Tidak Setuju)** sampai **5 (Sangat Setuju)**:

1. Saya rasa saya ingin sering menggunakan sistem inspeksi ini.
2. Saya merasa sistem ini terlalu rumit padahal seharusnya bisa lebih sederhana.
3. Saya rasa sistem ini mudah digunakan.
4. Saya merasa butuh bantuan teknisi ahli untuk bisa memakai sistem ini.
5. Saya rasa berbagai fitur dalam sistem ini terintegrasi dengan baik.
6. Saya rasa terlalu banyak ketidakkonsistenan dalam sistem ini.
7. Saya membayangkan kebanyakan orang akan cepat belajar menggunakan sistem ini.
8. Saya merasa sistem ini sangat merepotkan/canggung untuk dipakai.
9. Saya merasa sangat percaya diri saat menggunakan sistem ini.
10. Saya perlu mempelajari banyak hal terlebih dahulu sebelum bisa mulai menggunakan sistem ini.

> Setelah terkumpul dari 6–8 partisipan, isi datanya ke `user_testing/sus_results.csv` (salin dari `sus_results_template.csv`) lalu jalankan `python scripts/analyze_sus.py`.
