import numpy as np
import random
import copy
import time

try:
    # 1. Dataset (Multiple Knapsack Problem - Personal Planner 7 Days)
    c = np.array([5, 4, 5, 4, 6, 11, 9]) # Kapasitas waktu luang per hari (Senin-Minggu)
    w = np.array([5, 4, 4, 4, 4, 4, 3, 5, 2, 1, 3, 3, 3, 3]) # Durasi per kegiatan
    v = np.array([10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 3]) # Prioritas/Value per kegiatan
    
    n = len(w) # Jumlah kegiatan
    m = len(c) # Jumlah hari (Knapsacks)

    nama_hari = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    nama_kegiatan = [
        "Mengerjakan Project Mobile Programming", "Latihan Koding", 
        "Belajar Decision Optimization", "Mengerjakan Tugas",
        "Quality Time bersama Keluarga", "Hangout bersama teman",
        "Beribadah", "Istirahat/Tidur Siang", "Belanja Kebutuhan Kost",
        "Olahraga", "Me-Time", "Bersih-bersih Kost", "Memasak", "Scrolling Sosmed"
    ]

    # 2. Parameter Particle Swarm Optimization (PSO) 
    num_particles = 10     
    max_iterations = 50    
    c1 = 1.5               
    c2 = 1.5               
    w_inertia = 0.5        

    # Mulai hitung running time
    start_time = time.perf_counter()

    # Inisialisasi posisi dan kecepatan partikel (Diskrit untuk MKP)
    # Posisi direpresentasikan sebagai array indeks hari (0-6), atau -1 jika tidak dialokasikan
    positions = []
    velocities = []
    pbest_positions = []
    pbest_scores = []
    gbest_position = None
    gbest_score = -1

    # Fungsi Fitness (Total Value) dengan Penalti
    def calculate_fitness(position):
        total_value = 0
        used_capacity = np.zeros(m)
        is_valid = True
        
        for i in range(n):
            knapsack_idx = int(position[i])
            if 0 <= knapsack_idx < m:
                if used_capacity[knapsack_idx] + w[i] <= c[knapsack_idx]:
                    used_capacity[knapsack_idx] += w[i]
                    total_value += v[i]
                else:
                    is_valid = False # Melanggar constraint kapasitas
        
        # Jika tidak valid, berikan penalti besar (nilai profit menjadi 0)
        return total_value if is_valid else 0

    # Inisialisasi Awal (Langkah 1 & 2 dari Algoritma)
    for _ in range(num_particles):
        # Bangun solusi awal secara Greedy Acak untuk memastikan validitas
        pos = np.full(n, -1, dtype=int)
        cap_sisa = c.copy()
        
        # Acak urutan item
        item_indices = list(range(n))
        random.shuffle(item_indices)
        
        for i in item_indices:
            available_days = [j for j in range(m) if cap_sisa[j] >= w[i]]
            if available_days:
                chosen_day = random.choice(available_days)
                pos[i] = chosen_day
                cap_sisa[chosen_day] -= w[i]
                
        vel = np.random.uniform(-1, 1, n) 
        
        positions.append(pos)
        velocities.append(vel)
        pbest_positions.append(pos.copy())
        
        score = calculate_fitness(pos)
        pbest_scores.append(score)
        
        if score > gbest_score:
            gbest_score = score
            gbest_position = pos.copy()

    # 3. Looping Iterasi PSO 
    for it in range(max_iterations):
        for p in range(num_particles):
            r1 = random.random()
            r2 = random.random()
            
            velocities[p] = (w_inertia * velocities[p] + 
                             c1 * r1 * (pbest_positions[p] - positions[p]) + 
                             c2 * r2 * (gbest_position - positions[p]))
            
            for i in range(n):
                sigmoid = 1 / (1 + np.exp(-velocities[p][i]))
                if random.random() < sigmoid:
                    # Ganti posisi ke Global Best
                    positions[p][i] = gbest_position[i]
                
                if random.random() < 0.1: 
                    positions[p][i] = random.randint(-1, m-1)
            
            # Evaluasi dan Update P-Best
            current_score = calculate_fitness(positions[p])
            if current_score > pbest_scores[p]:
                pbest_scores[p] = current_score
                pbest_positions[p] = positions[p].copy()
                
            # Update G-Best
            if current_score > gbest_score:
                gbest_score = current_score
                gbest_position = positions[p].copy()

    # Selesai hitung running time
    end_time = time.perf_counter()
    running_time = end_time - start_time

    #  4. Tampilkan Hasil Output  
    print("\n" + "="*65)
    print("HASIL JADWAL PERSONAL PLANNER (PARTICLE SWARM OPTIMIZATION)")
    print("="*65)

    # Rekonstruksi solusi G-Best yang valid
    final_cap_sisa = c.copy()
    final_allocation = {j: [] for j in range(m)}
    actual_gbest_score = 0
    
    for i in range(n):
        day = gbest_position[i]
        if 0 <= day < m and final_cap_sisa[day] >= w[i]:
            final_allocation[day].append(i)
            final_cap_sisa[day] -= w[i]
            actual_gbest_score += v[i]

    for j in range(m):
        print(f"\n>> HARI {nama_hari[j].upper()} (Kapasitas: {c[j]} Jam)")
        terpakai = 0
        jam_mulai = 9
        
        for i in final_allocation[j]:
            jam_selesai = jam_mulai + w[i]
            waktu_format = f"{jam_mulai:02d}:00 - {jam_selesai:02d}:00"
            print(f"  [{waktu_format}] {nama_kegiatan[i]} (Durasi: {w[i]} Jam, Value: {v[i]})")
            terpakai += w[i]
            jam_mulai = jam_selesai
            
        print(f"      [Total Jam Terpakai: {terpakai} Jam | Sisa: {c[j]-terpakai} Jam]")

    print("\n" + "="*65)
    print(f"Total Nilai Value Maksimal (PSO): {actual_gbest_score}")
    print(f"Running Time: {running_time:.6f} detik ({running_time * 1000:.3f} ms)")
    print("="*65)

except Exception as e:
    print('Error: ' + str(e))
except AttributeError:
    print('Encountered an attribute error')