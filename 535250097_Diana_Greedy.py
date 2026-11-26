import numpy as np
import time

try:
    # Dataset
    c = np.array([5, 4, 5, 4, 6, 11, 9])
    w = np.array([5, 4, 4, 4, 4, 4, 3, 5, 2, 1, 3, 3, 3, 3])
    v = np.array([10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 3])
    n = len(w)
    m = len(c)

    # Data hari saat waktu luang
    nama_hari = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']

    # Nama kegiatan saat waktu luang
    nama_kegiatan = [
        "Mengerjakan Project Mobile Programming", 
        "Latihan Koding",                         
        "Belajar Decision Optimization",          
        "Mengerjakan Tugas",                      
        "Quality Time bersama Keluarga",          
        "Hangout bersama teman",                 
        "Beribadah",                              
        "Istirahat/Tidur Siang",                 
        "Belanja Kebutuhan Kost",                 
        "Olahraga",                               
        "Me-Time",                                
        "Bersih-bersih Kost",                     
        "Memasak",                                
        "Scrolling Sosmed"                        
    ]

    # Mulai hitung running time
    start_time = time.perf_counter()

    # Membuat matriks x (n x m) diisi 0, bertindak seperti Gurobi Variable
    x = np.zeros((n, m))
    
    # 1. Hitung rasio (Value/Weight) dan simpan index aslinya
    ratios = []
    for i in range(n):
        ratios.append((i, v[i] / w[i]))
        
    # 2. Urutkan berdasarkan rasio dari terbesar ke terkecil
    ratios.sort(key=lambda item: item[1], reverse=True)
    
    kapasitas_sisa = c.copy()
    total_value = 0
    
    # 3. Proses alokasi Greedy
    for item in ratios:
        i = item[0] # Mengambil index kegiatan asli
        for j in range(m):
            if kapasitas_sisa[j] >= w[i]:
                x[i, j] = 1 # Set 1 jika kegiatan i dialokasikan ke hari j
                kapasitas_sisa[j] -= w[i]
                total_value += v[i]
                break

    # Selesai hitung running time
    end_time = time.perf_counter()
    running_time = end_time - start_time

    # Menampilkan Hasil Output 
    print("\n" + "="*65)
    print("HASIL JADWAL PERSONAL PLANNER (GREEDY RATIO ALGORITHM)")
    print("="*65)
    
    for j in range(m):
        print(f"\n>> HARI {nama_hari[j].upper()} (Kapasitas: {c[j]} Jam)")
        terpakai = 0
        jam_mulai = 9 # Memulai jadwal dari jam 09:00 pagi setiap hari
        
        for i in range(n):
            if x[i, j] > 0.5:
                # Format penambahan jam 
                jam_selesai = jam_mulai + w[i]
                waktu_format = f"{jam_mulai:02d}:00 - {jam_selesai:02d}:00"
                
                print(f"  [{waktu_format}] {nama_kegiatan[i]} (Durasi: {w[i]} Jam, Value: {v[i]})")
                
                terpakai += w[i]
                jam_mulai = jam_selesai # Waktu mulai selanjutnya digeser
                
        print(f"    [Total Jam Terpakai: {terpakai} Jam | Sisa: {c[j]-terpakai} Jam]")
        
    print("\n" + "="*65)
    print(f"Total Nilai Value Maksimal (Greedy): {total_value}")
    print(f"Running Time: {running_time:.6f} detik ({running_time * 1000:.3f} ms)")
    print("="*65)

except Exception as e: 
    print('Error: ' + str(e))
except AttributeError:
    print('Encountered an attribute error')