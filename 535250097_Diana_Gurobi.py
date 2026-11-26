import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time

try:
    # initialize the model
    model = gp.Model("PersonalPlanner_7Days")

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

    # Define a Gurobi Variable
    x = model.addVars(n, m, vtype=GRB.BINARY, name="x")

    # Capacity constraints
    for j in range(m):
        model.addConstr(gp.quicksum(w[i]*x[i,j] for i in range(n)) <= c[j])

    # one item in exactly one knapsack constraints
    for i in range(n):
        model.addConstr(gp.quicksum(x[i,j] for j in range(m)) <= 1)

    # memaksa suatu kegiatan dihari tertentu
    for j in range(5):
        model.addConstr(x[4, j] == 0, name=f"Forbid_Weekday_QT_{j}")
        model.addConstr(x[12, j] == 0, name=f"Forbid_Weekday_Memasak_{j}")

    # Objective: max total values
    model.setObjective(gp.quicksum(v[i]*x[i,j] for i in range(n) for j in range(m)), GRB.MAXIMIZE)

    # Mulai hitung running time
    start_time = time.perf_counter()

    # optimize model
    model.optimize()

    # Selesai hitung running time
    end_time = time.perf_counter()
    running_time = end_time - start_time

    # Menampilkan Hasil Output 
    if model.status == GRB.OPTIMAL:
        print("\n" + "="*50)
        print("HASIL JADWAL PERSONAL PLANNER (OPTIMAL)")
        print("="*50)

        for j in range(m):
            print(f"\n>> HARI {nama_hari[j].upper()} (Kapasitas: {c[j]} Jam)")
            terpakai = 0
            jam_mulai = 9  # Memulai jadwal dari jam 09:00 pagi setiap hari
            
            for i in range(n):
                if x[i, j].x > 0.5:
                    jam_selesai = jam_mulai + w[i]
                    waktu_format = f"{jam_mulai:02d}:00 - {jam_selesai:02d}:00"
                    print(f"  [{waktu_format}] {nama_kegiatan[i]} (Durasi: {w[i]} Jam, Value: {v[i]})")
                    terpakai += w[i]
                    jam_mulai = jam_selesai  # Geser jam mulai berikutnya
                    
            print(f"      [Total Jam Terpakai: {terpakai} Jam | Sisa: {c[j]-terpakai} Jam]")

        print("\n" + "="*50)
        print(f"Total Nilai Value Maksimal: {model.ObjVal}")
        print(f"Running Time: {running_time:.6f} detik ({running_time * 1000:.3f} ms)")
        print("="*50)

except gp.GurobiError as e:
    print('Error code ' + str(e.errno) + ': ' + str(e))
except AttributeError:
    print('Encountered an attribute error')